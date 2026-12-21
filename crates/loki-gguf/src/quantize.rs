//! End-to-end GGUF re-quantization: read a model, rewrite metadata and copy or
//! re-encode every tensor into a target GGML type.

use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::builder::GgufBuilder;
use crate::quant::{dequantize_row, dequantize_tensor, tensor_byte_len, QuantError};
use crate::quant_convert::encode_f32;
use crate::{GgmlType, GgufError, GgufFile, TensorInfo};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Built-in mixed quantization recipes (Loki heuristic policies).
///
/// These are sane `Q4_K_M`-style policies, not byte-exact llama.cpp recipes:
/// there is no imatrix calibration, and only the explicitly listed tensors
/// are promoted. `_m` recipes promote `output.weight`, `token_embd.weight`,
/// and `blk.<l>.attn_v.weight` / `blk.<l>.ffn_down.weight` for layers in the
/// second half (`l >= n_layer / 2`, where `n_layer` is derived from `blk.<l>.*`
/// tensor names). `_s` recipes use the base type for every matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantRecipe {
    Q4KM,
    Q4KS,
    Q5KM,
    Q5KS,
    Q3KM,
    Q3KS,
}

impl QuantRecipe {
    pub const ALL: [QuantRecipe; 6] = [
        QuantRecipe::Q4KM,
        QuantRecipe::Q4KS,
        QuantRecipe::Q5KM,
        QuantRecipe::Q5KS,
        QuantRecipe::Q3KM,
        QuantRecipe::Q3KS,
    ];

    pub fn name(self) -> &'static str {
        match self {
            QuantRecipe::Q4KM => "q4_k_m",
            QuantRecipe::Q4KS => "q4_k_s",
            QuantRecipe::Q5KM => "q5_k_m",
            QuantRecipe::Q5KS => "q5_k_s",
            QuantRecipe::Q3KM => "q3_k_m",
            QuantRecipe::Q3KS => "q3_k_s",
        }
    }

    /// Parse a recipe name case-insensitively, accepting `_`, `-`, or compact
    /// spellings (e.g. `Q4-K-M`, `q4_k_m`, `q4km`).
    pub fn parse(spec: &str) -> Option<Self> {
        let key: String = spec
            .trim()
            .chars()
            .filter(|c| *c != '_' && *c != '-' && !c.is_whitespace())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match key.as_str() {
            "q4km" => Some(QuantRecipe::Q4KM),
            "q4ks" => Some(QuantRecipe::Q4KS),
            "q5km" => Some(QuantRecipe::Q5KM),
            "q5ks" => Some(QuantRecipe::Q5KS),
            "q3km" => Some(QuantRecipe::Q3KM),
            "q3ks" => Some(QuantRecipe::Q3KS),
            _ => None,
        }
    }

    /// Base type used for ordinary matrices (and everywhere in `_s` recipes).
    pub fn main_type(self) -> GgmlType {
        match self {
            QuantRecipe::Q4KM | QuantRecipe::Q4KS => GgmlType::Q4_K,
            QuantRecipe::Q5KM | QuantRecipe::Q5KS => GgmlType::Q5_K,
            QuantRecipe::Q3KM | QuantRecipe::Q3KS => GgmlType::Q3_K,
        }
    }

    /// Higher-bit type used for `_m` promoted tensors; `None` for `_s`.
    pub fn high_type(self) -> Option<GgmlType> {
        match self {
            QuantRecipe::Q4KM | QuantRecipe::Q5KM => Some(GgmlType::Q6_K),
            QuantRecipe::Q3KM => Some(GgmlType::Q4_K),
            QuantRecipe::Q4KS | QuantRecipe::Q5KS | QuantRecipe::Q3KS => None,
        }
    }

    /// Selected GGML type for a tensor with this recipe.
    pub fn target_for_tensor(self, name: &str, layer_count: usize) -> GgmlType {
        let main = self.main_type();
        let Some(high) = self.high_type() else {
            return main;
        };
        if name == "output.weight" || name == "token_embd.weight" {
            return high;
        }
        if let Some(layer) = blk_layer_index(name) {
            let second_half = layer_count > 0 && layer >= layer_count / 2;
            if second_half
                && (name.ends_with(".attn_v.weight") || name.ends_with(".ffn_down.weight"))
            {
                return high;
            }
        }
        main
    }
}

/// Target policy for [`quantize_gguf`]: one GGML type or a mixed recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantTarget {
    Single(GgmlType),
    Recipe(QuantRecipe),
}

impl QuantTarget {
    pub fn name(self) -> &'static str {
        match self {
            QuantTarget::Single(ty) => ty.name(),
            QuantTarget::Recipe(recipe) => recipe.name(),
        }
    }

    pub fn is_recipe(self) -> bool {
        matches!(self, QuantTarget::Recipe(_))
    }

    pub fn target_for_tensor(self, name: &str, layer_count: usize) -> GgmlType {
        match self {
            QuantTarget::Single(ty) => ty,
            QuantTarget::Recipe(recipe) => recipe.target_for_tensor(name, layer_count),
        }
    }
}

fn blk_layer_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let digits_end = rest.find('.')?;
    let digits = &rest[..digits_end];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

fn detect_layer_count(tensors: &[TensorInfo]) -> usize {
    tensors
        .iter()
        .filter_map(|t| blk_layer_index(&t.name))
        .max()
        .map_or(0, |max| max.saturating_add(1))
}

/// Options controlling [`quantize_gguf`].
#[derive(Debug, Clone)]
pub struct QuantizeOptions {
    /// Target policy: a single GGML type or a mixed recipe.
    pub target: QuantTarget,
    /// Optional fallback type for 2-D+ tensors whose selected target type is
    /// block-incompatible (row length or element count not divisible by the
    /// target block size). Must be a live quantizable type; when it is also
    /// incompatible the tensor is kept unchanged (or errors under
    /// `keep_incompatible = false`).
    pub fallback: Option<GgmlType>,
    /// When a 2-D+ tensor cannot be quantized with the selected target type
    /// (and no compatible fallback applies), copy it unchanged instead of
    /// failing. Defaults to `true`.
    pub keep_incompatible: bool,
    /// Allow replacing an existing output file. Defaults to `false`.
    pub overwrite: bool,
}

impl QuantizeOptions {
    pub fn new(target: GgmlType) -> Self {
        Self {
            target: QuantTarget::Single(target),
            fallback: None,
            keep_incompatible: true,
            overwrite: false,
        }
    }

    pub fn recipe(recipe: QuantRecipe) -> Self {
        Self {
            target: QuantTarget::Recipe(recipe),
            fallback: None,
            keep_incompatible: true,
            overwrite: false,
        }
    }

    pub fn with_target(mut self, target: QuantTarget) -> Self {
        self.target = target;
        self
    }

    pub fn fallback(mut self, fallback: GgmlType) -> Self {
        self.fallback = Some(fallback);
        self
    }

    pub fn with_fallback(mut self, fallback: Option<GgmlType>) -> Self {
        self.fallback = fallback;
        self
    }

    pub fn keep_incompatible(mut self, keep: bool) -> Self {
        self.keep_incompatible = keep;
        self
    }

    pub fn overwrite(mut self, overwrite: bool) -> Self {
        self.overwrite = overwrite;
        self
    }
}

/// What happened to one tensor during quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorStatus {
    /// Re-encoded from `source_type` to the selected target type.
    Quantized,
    /// Re-encoded (or raw-copied when already in that type) to the configured
    /// fallback type because the selected target type was block-incompatible.
    Fallback,
    /// Raw bytes copied because the source type already equals the selected
    /// target type.
    AlreadyTarget,
    /// Raw bytes copied because the tensor has fewer than 2 dimensions.
    NonMatrix,
    /// Raw bytes copied because neither the selected target type nor a
    /// compatible fallback could quantize it.
    Incompatible,
}

/// Per-tensor record in a [`QuantizeReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorReport {
    pub name: String,
    pub source_type: GgmlType,
    pub output_type: GgmlType,
    pub source_bytes: u64,
    pub output_bytes: u64,
    pub status: TensorStatus,
    pub reason: Option<String>,
}

/// A tensor kept in its original type because the target block size does not
/// evenly divide its row length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncompatibleTensor {
    pub name: String,
    pub source_type: GgmlType,
    pub source_bytes: u64,
    pub reason: String,
}

/// Summary of a completed (or attempted) quantization in [`quantize_gguf`].
#[derive(Debug, Clone)]
pub struct QuantizeReport {
    pub target: QuantTarget,
    /// Configured fallback type, if any.
    pub fallback_type: Option<GgmlType>,
    pub tensors: Vec<TensorReport>,
    pub kept_incompatible: Vec<IncompatibleTensor>,
    pub tensor_count: usize,
    /// Number of tensors re-encoded to their selected requested target type.
    pub quantized: usize,
    /// Number of tensors re-encoded to the fallback type because their
    /// selected target type was block-incompatible.
    pub fallback: usize,
    /// Number of tensors copied unchanged for reasons other than block
    /// incompatibility (already target type, or fewer than 2 dimensions).
    pub copied: usize,
    pub source_tensor_bytes: u64,
    pub target_tensor_bytes: u64,
    pub source_file_bytes: u64,
    pub target_file_bytes: u64,
}

impl QuantizeReport {
    pub fn kept_incompatible_count(&self) -> usize {
        self.kept_incompatible.len()
    }

    pub fn fallback_count(&self) -> usize {
        self.fallback
    }

    pub fn already_target_count(&self) -> usize {
        self.count_status(TensorStatus::AlreadyTarget)
    }

    pub fn non_matrix_count(&self) -> usize {
        self.count_status(TensorStatus::NonMatrix)
    }

    pub fn count_status(&self, status: TensorStatus) -> usize {
        self.tensors.iter().filter(|t| t.status == status).count()
    }
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    #[cfg(windows)]
    {
        a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

/// Compare input and output paths, resolving existing files (symlinks,
/// junctions, case-insensitive Windows paths) and the parent directory of a
/// not-yet-created output.
fn same_file(input: &Path, output: &Path) -> Result<bool, io::Error> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let input_meta = fs::metadata(input)?;
        if let Ok(output_meta) = fs::metadata(output) {
            if input_meta.dev() == output_meta.dev() && input_meta.ino() == output_meta.ino() {
                return Ok(true);
            }
        }
    }
    let input_canon = fs::canonicalize(input)?;
    if let Ok(output_canon) = fs::canonicalize(output) {
        return Ok(paths_equal(&input_canon, &output_canon));
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let Some(name) = output.file_name() else {
        return Ok(false);
    };
    if let Ok(parent_canon) = fs::canonicalize(parent) {
        return Ok(paths_equal(&input_canon, &parent_canon.join(name)));
    }
    Ok(false)
}

/// Small tensors avoid Rayon dispatch and per-row scratch allocation.
const SERIAL_QUANTIZE_MAX_VALUES: usize = 64 * 1024; // 256 KiB of f32 row scratch
const SERIAL_QUANTIZE_MAX_SOURCE_BYTES: usize = 128 * 1024;

/// Dequantize + re-encode one tensor, using row-wise parallel processing when
/// both source and target row layouts are block-aligned. Small tensors (and
/// tensors with fewer than 4 rows) use a serial loop with one reused row
/// buffer.
fn quantize_tensor_data(
    info: &TensorInfo,
    src: &[u8],
    target: GgmlType,
) -> Result<Vec<u8>, GgufError> {
    let row_len =
        usize::try_from(info.dims[0]).map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
    let rows =
        usize::try_from(info.rows()).map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
    let numel =
        usize::try_from(info.numel).map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;

    let src_bs = info.ty.block_size();
    let src_ts = info.ty.type_size();
    let tgt_bs = target.block_size();
    let tgt_ts = target.type_size();

    if rows > 0 && row_len > 0 && row_len % src_bs == 0 && row_len % tgt_bs == 0 {
        let src_row_bytes = (row_len / src_bs).checked_mul(src_ts);
        let dst_row_bytes = (row_len / tgt_bs).checked_mul(tgt_ts);
        if let (Some(src_row_bytes), Some(dst_row_bytes)) = (src_row_bytes, dst_row_bytes) {
            if let (Some(expected_src), Some(expected_dst)) = (
                rows.checked_mul(src_row_bytes),
                rows.checked_mul(dst_row_bytes),
            ) {
                if expected_src == src.len() {
                    let mut out = vec![0u8; expected_dst];
                    let small = rows < 4
                        || numel <= SERIAL_QUANTIZE_MAX_VALUES
                        || src.len() <= SERIAL_QUANTIZE_MAX_SOURCE_BYTES;
                    if small {
                        let mut values = vec![0f32; row_len];
                        for (row, dst_chunk) in out.chunks_exact_mut(dst_row_bytes).enumerate() {
                            let start = row * src_row_bytes;
                            let src_chunk = &src[start..start + src_row_bytes];
                            dequantize_row(info.ty, src_chunk, &mut values)?;
                            let encoded = encode_f32(&values, target)?;
                            debug_assert_eq!(encoded.len(), dst_chunk.len());
                            dst_chunk.copy_from_slice(&encoded);
                        }
                    } else {
                        out.par_chunks_mut(dst_row_bytes).enumerate().try_for_each(
                            |(row, dst_chunk)| -> Result<(), QuantError> {
                                let start = row * src_row_bytes;
                                let src_chunk = &src[start..start + src_row_bytes];
                                let mut values = vec![0f32; row_len];
                                dequantize_row(info.ty, src_chunk, &mut values)?;
                                let encoded = encode_f32(&values, target)?;
                                debug_assert_eq!(encoded.len(), dst_chunk.len());
                                dst_chunk.copy_from_slice(&encoded);
                                Ok(())
                            },
                        )?;
                    }
                    return Ok(out);
                }
            }
        }
    }

    // Unusual source layout: fall back to whole-tensor dequantize + encode.
    let values = dequantize_tensor(info.ty, src, numel)?;
    Ok(encode_f32(&values, target)?)
}

fn write_builder(builder: &GgufBuilder, output: &Path, overwrite: bool) -> Result<(), GgufError> {
    if overwrite {
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let name = output
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("output.gguf");
        let (tmp_path, file) = loop {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp = parent.join(format!(".{name}.loki-tmp-{}-{seq}", std::process::id()));
            match OpenOptions::new().write(true).create_new(true).open(&tmp) {
                Ok(f) => break (tmp, f),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(GgufError::Io(e)),
            }
        };
        let mut writer = BufWriter::new(file);
        let result = builder
            .write_to(&mut writer)
            .and_then(|_| writer.flush().map_err(GgufError::from));
        drop(writer);
        if let Err(e) = result {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        if let Err(e) = fs::rename(&tmp_path, output) {
            let _ = fs::remove_file(&tmp_path);
            return Err(GgufError::Io(e));
        }
        Ok(())
    } else {
        let file = match OpenOptions::new().write(true).create_new(true).open(output) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                return Err(GgufError::OutputExists(output.to_path_buf()))
            }
            Err(e) => return Err(GgufError::Io(e)),
        };
        let mut writer = BufWriter::new(file);
        let result = builder
            .write_to(&mut writer)
            .and_then(|_| writer.flush().map_err(GgufError::from));
        drop(writer);
        if let Err(e) = result {
            let _ = fs::remove_file(output);
            return Err(e);
        }
        Ok(())
    }
}

/// Why `info` (a 2-D+ tensor) cannot be block-quantized to `target`, if it
/// cannot be.
fn target_incompat_reason(info: &TensorInfo, target: GgmlType) -> Option<String> {
    let row_len = info.dims[0];
    let block = target.block_size() as u64;
    if row_len % block != 0 {
        Some(format!(
            "row length {} is not divisible by block size {} for {}",
            row_len,
            block,
            target.name()
        ))
    } else if info.numel % block != 0 {
        Some(format!(
            "element count {} is not divisible by block size {} for {}",
            info.numel,
            block,
            target.name()
        ))
    } else {
        None
    }
}

/// Re-quantize a GGUF file from `input` into a new GGUF v3 file at `output`.
///
/// * All metadata entries are copied exactly (values, types, arrays).
/// * `options.target` is either one live GGML type or a [`QuantRecipe`]
///   mixed policy. For a recipe, each 2-D+ tensor gets its selected type from
///   the recipe (see [`QuantRecipe::target_for_tensor`]).
/// * Tensors already in their selected target type and non-matrix (fewer
///   than 2 dims) tensors are copied byte-for-byte (`AlreadyTarget` /
///   `NonMatrix`).
/// * 2-D+ tensors whose row length or element count is not divisible by the
///   selected target block size:
///   - if `options.fallback` is set, differs from the selected target type,
///     and is compatible with the tensor, are encoded with the fallback type
///     (`Fallback`, reported in [`QuantizeReport::fallback`]);
///   - otherwise are copied unchanged when `options.keep_incompatible` is
///     true and listed in [`QuantizeReport::kept_incompatible`];
///   - otherwise an [`GgufError::IncompatibleTensor`] error is returned (even
///     if a configured fallback is also incompatible).
/// * Output alignment follows the input `general.alignment` metadata.
///
/// The input and output paths must differ; an existing output file is rejected
/// unless `options.overwrite` is true.
pub fn quantize_gguf(
    input: &Path,
    output: &Path,
    options: &QuantizeOptions,
) -> Result<QuantizeReport, GgufError> {
    let target = options.target;
    match target {
        QuantTarget::Single(ty) if !ty.is_supported() => {
            return Err(GgufError::UnsupportedQuantTarget(ty));
        }
        QuantTarget::Recipe(recipe) => {
            if !recipe.main_type().is_supported()
                || recipe.high_type().is_some_and(|ty| !ty.is_supported())
            {
                return Err(GgufError::UnsupportedQuantTarget(recipe.main_type()));
            }
        }
        QuantTarget::Single(_) => {}
    }
    if let Some(fallback) = options.fallback {
        if !fallback.is_supported() {
            return Err(GgufError::UnsupportedQuantFallback(fallback));
        }
        if let QuantTarget::Single(ty) = target {
            if fallback == ty {
                return Err(GgufError::InvalidQuantFallback(format!(
                    "fallback type {} is the same as the single target type; omit the fallback",
                    fallback.name()
                )));
            }
        }
    }

    let gguf = GgufFile::open(input)?;
    let source_file_bytes = if gguf.is_sharded() {
        gguf.file_len()
    } else {
        fs::metadata(input)?.len()
    };
    if same_file(input, output)? {
        return Err(GgufError::InputOutputSame(output.to_path_buf()));
    }
    if output.exists() && !options.overwrite {
        return Err(GgufError::OutputExists(output.to_path_buf()));
    }

    let layer_count = detect_layer_count(gguf.tensors());
    let mut builder = GgufBuilder::new().with_alignment(gguf.alignment() as u64);
    let sharded = gguf.is_sharded();
    for (key, value) in gguf.metadata() {
        // A split GGUF's `split.*` keys describe the shard layout, not the
        // merged single-file output.
        if sharded && key.starts_with("split.") {
            continue;
        }
        builder.add_metadata(key.clone(), value.clone());
    }

    let mut tensors = Vec::with_capacity(gguf.tensors().len());
    let mut kept_incompatible = Vec::new();
    let mut quantized = 0usize;
    let mut fallback_count = 0usize;
    let mut copied = 0usize;
    let mut source_tensor_bytes = 0u64;
    let mut target_tensor_bytes = 0u64;

    for info in gguf.tensors() {
        let src_bytes = gguf.tensor_bytes_of(info)?;
        let src_len = src_bytes.len() as u64;
        source_tensor_bytes = source_tensor_bytes.saturating_add(src_len);
        let selected_target = target.target_for_tensor(&info.name, layer_count);

        let (data, output_type, status, reason) = if info.ty == selected_target {
            (
                src_bytes.to_vec(),
                selected_target,
                TensorStatus::AlreadyTarget,
                None,
            )
        } else if info.dims.len() < 2 {
            (
                src_bytes.to_vec(),
                info.ty,
                TensorStatus::NonMatrix,
                Some(format!(
                    "non-matrix tensor ({} dimension{})",
                    info.dims.len(),
                    if info.dims.len() == 1 { "" } else { "s" }
                )),
            )
        } else {
            match target_incompat_reason(info, selected_target) {
                None => {
                    let data = quantize_tensor_data(info, src_bytes, selected_target)?;
                    (data, selected_target, TensorStatus::Quantized, None)
                }
                Some(reason) => {
                    // Prefer a compatible, distinct fallback type over keeping
                    // the tensor unchanged.
                    let mut fallback_result = None;
                    let mut fallback_note = None;
                    if let Some(fallback) = options.fallback {
                        if fallback != selected_target {
                            match target_incompat_reason(info, fallback) {
                                None => {
                                    let (data, note) = if info.ty == fallback {
                                        (
                                            src_bytes.to_vec(),
                                            format!(
                                                "{}; copied unchanged (already fallback type {})",
                                                reason,
                                                fallback.name()
                                            ),
                                        )
                                    } else {
                                        (
                                            quantize_tensor_data(info, src_bytes, fallback)?,
                                            format!(
                                                "{}; re-encoded with fallback {}",
                                                reason,
                                                fallback.name()
                                            ),
                                        )
                                    };
                                    fallback_result =
                                        Some((data, fallback, TensorStatus::Fallback, Some(note)));
                                }
                                Some(fb_reason) => {
                                    fallback_note = Some(format!(
                                        "; fallback {} also incompatible ({})",
                                        fallback.name(),
                                        fb_reason
                                    ));
                                }
                            }
                        }
                    }
                    if let Some(result) = fallback_result {
                        result
                    } else {
                        let full_reason = match fallback_note {
                            Some(note) => format!("{}{}", reason, note),
                            None => reason,
                        };
                        if !options.keep_incompatible {
                            return Err(GgufError::IncompatibleTensor {
                                name: info.name.clone(),
                                reason: full_reason,
                            });
                        }
                        kept_incompatible.push(IncompatibleTensor {
                            name: info.name.clone(),
                            source_type: info.ty,
                            source_bytes: src_len,
                            reason: full_reason.clone(),
                        });
                        (
                            src_bytes.to_vec(),
                            info.ty,
                            TensorStatus::Incompatible,
                            Some(full_reason),
                        )
                    }
                }
            }
        };

        let out_len = data.len() as u64;
        let expected_out = tensor_byte_len(output_type, info.numel)?;
        if out_len != expected_out {
            return Err(GgufError::TensorSize {
                expected: usize::try_from(expected_out).unwrap_or(usize::MAX),
                name: info.name.clone(),
                actual: data.len(),
            });
        }
        target_tensor_bytes = target_tensor_bytes.saturating_add(out_len);
        match status {
            TensorStatus::Quantized => quantized += 1,
            TensorStatus::Fallback => fallback_count += 1,
            TensorStatus::AlreadyTarget | TensorStatus::NonMatrix => copied += 1,
            TensorStatus::Incompatible => {}
        }
        builder.add_tensor(info.name.clone(), &info.dims, output_type, data);
        tensors.push(TensorReport {
            name: info.name.clone(),
            source_type: info.ty,
            output_type,
            source_bytes: src_len,
            output_bytes: out_len,
            status,
            reason,
        });
    }

    write_builder(&builder, output, options.overwrite)?;
    let target_file_bytes = fs::metadata(output)?.len();

    Ok(QuantizeReport {
        target,
        fallback_type: options.fallback,
        tensor_count: gguf.tensors().len(),
        tensors,
        kept_incompatible,
        quantized,
        fallback: fallback_count,
        copied,
        source_tensor_bytes,
        target_tensor_bytes,
        source_file_bytes,
        target_file_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_convert::encode_f32;
    use crate::{GgufBuilder, Value};
    use std::path::PathBuf;

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn sample_values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let u = (lcg(&mut s) >> 40) as f32 / (1u32 << 24) as f32;
            out.push(u * 4.0 - 2.0);
        }
        out
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "loki-gguf-test-{}-{}-{seq}",
                std::process::id(),
                tag
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn add_metadata(b: &mut GgufBuilder) {
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("general.alignment", Value::U32(64));
        b.add_metadata("test.u32", Value::U32(42));
        b.add_metadata("test.i32", Value::I32(-7));
        b.add_metadata("test.f32", Value::F32(0.25));
        b.add_metadata("test.bool", Value::Bool(true));
        b.add_metadata("test.i8", Value::I8(-3));
        b.add_metadata("test.i64", Value::I64(-9_000_000_000));
        b.add_metadata("test.u64", Value::U64(0x1234_5678_9abc_def0));
        b.add_metadata("test.f64", Value::F64(1.5));
        b.add_metadata(
            "tokenizer.ggml.tokens",
            Value::Array {
                ty: 8,
                values: vec![
                    Value::String("hello".into()),
                    Value::String("world".into()),
                    Value::String("▁".into()),
                ],
            },
        );
        b.add_metadata(
            "test.i32_array",
            Value::Array {
                ty: 5,
                values: vec![Value::I32(-1), Value::I32(2), Value::I32(3)],
            },
        );
        b.add_metadata(
            "test.f32_array",
            Value::Array {
                ty: 6,
                values: vec![Value::F32(0.5), Value::F32(-1.25)],
            },
        );
        b.add_metadata(
            "test.bool_array",
            Value::Array {
                ty: 7,
                values: vec![Value::Bool(true), Value::Bool(false)],
            },
        );
    }

    fn build_fixture(already_ty: GgmlType) -> Vec<u8> {
        let mut b = GgufBuilder::new().with_alignment(64);
        add_metadata(&mut b);

        // 1-D F32 norm: copied unchanged for every target.
        let norm = sample_values(64, 0x1111);
        let norm_bytes = encode_f32(&norm, GgmlType::F32).unwrap();
        b.add_tensor("blk.0.attn_norm.weight", &[64], GgmlType::F32, norm_bytes);

        // Compatible with every block size (256 divisible by 32/64/128/256).
        let q = sample_values(256 * 4, 0x2222);
        let q_bytes = encode_f32(&q, GgmlType::F16).unwrap();
        b.add_tensor("blk.0.attn_q.weight", &[256, 4], GgmlType::F16, q_bytes);

        // Row length 128: incompatible with block-256 targets.
        let k = sample_values(128 * 3, 0x3333);
        let k_bytes = encode_f32(&k, GgmlType::F32).unwrap();
        b.add_tensor("blk.0.attn_k.weight", &[128, 3], GgmlType::F32, k_bytes);

        // Row length 96: compatible with 32 only; incompatible with 64/128/256.
        let bad = sample_values(96 * 2, 0x4444);
        let bad_bytes = encode_f32(&bad, GgmlType::F32).unwrap();
        b.add_tensor("blk.0.incompat.weight", &[96, 2], GgmlType::F32, bad_bytes);

        // Already in the target type: raw bytes must be preserved.
        let already = sample_values(256 * 2, 0x5555);
        let already_bytes = encode_f32(&already, already_ty).unwrap();
        b.add_tensor("already.weight", &[256, 2], already_ty, already_bytes);

        b.build().unwrap()
    }

    fn expected_status(info: &TensorInfo, target: GgmlType) -> TensorStatus {
        if info.ty == target {
            TensorStatus::AlreadyTarget
        } else if info.dims.len() < 2 {
            TensorStatus::NonMatrix
        } else if info.dims[0] % target.block_size() as u64 != 0
            || info.numel % target.block_size() as u64 != 0
        {
            TensorStatus::Incompatible
        } else {
            TensorStatus::Quantized
        }
    }

    fn relative_rmse(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().max(1) as f32;
        let mse: f32 = a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x - *y) * (*x - *y))
            .sum::<f32>()
            / n;
        let ms: f32 = a.iter().map(|x| x * x).sum::<f32>() / n;
        (mse / ms.max(1e-30)).sqrt()
    }

    #[test]
    fn quantize_fixture_to_families() {
        let targets = [
            (GgmlType::Q8_0, 0.03f32),
            (GgmlType::Q4_0, 0.15),
            (GgmlType::Q4_K, 0.15),
            (GgmlType::MXFP4, 0.25),
            (GgmlType::NVFP4, 0.25),
            (GgmlType::TQ2_0, 0.90),
            (GgmlType::IQ4_XS, 0.15),
            (GgmlType::Q1_0, 0.85),
            (GgmlType::Q2_0, 0.85),
        ];
        for (ti, &(target, rmse_tol)) in targets.iter().enumerate() {
            let dir = TempDir::new(&format!("fixture-{ti}"));
            let input_bytes = build_fixture(target);
            let input_path = dir.path().join("input.gguf");
            let output_path = dir.path().join("output.gguf");
            fs::write(&input_path, &input_bytes).unwrap();

            let input_gguf = GgufFile::from_bytes(input_bytes).unwrap();
            let source_file_bytes = fs::metadata(&input_path).unwrap().len();
            let opts = QuantizeOptions::new(target);
            assert!(!opts.overwrite && opts.keep_incompatible);
            let report = quantize_gguf(&input_path, &output_path, &opts).unwrap();

            assert_eq!(report.target, QuantTarget::Single(target));
            assert_eq!(report.fallback_type, None);
            assert_eq!(report.fallback, 0);
            assert_eq!(report.tensor_count, input_gguf.tensors().len());
            assert_eq!(report.source_file_bytes, source_file_bytes);
            assert_eq!(
                report.source_tensor_bytes,
                input_gguf.tensors().iter().map(|t| t.byte_len).sum::<u64>()
            );
            assert_eq!(
                report.target_file_bytes,
                fs::metadata(&output_path).unwrap().len()
            );
            assert_eq!(
                report.quantized
                    + report.fallback
                    + report.copied
                    + report.kept_incompatible_count(),
                report.tensor_count
            );

            let output = GgufFile::open(&output_path).unwrap();
            assert_eq!(output.version(), 3);
            assert_eq!(output.alignment(), 64);
            assert_eq!(input_gguf.alignment(), 64);
            assert_eq!(output.metadata(), input_gguf.metadata());
            assert_eq!(output.tensors().len(), input_gguf.tensors().len());

            let mut sum_out_bytes = 0u64;
            for (src_info, out_info) in input_gguf.tensors().iter().zip(output.tensors()) {
                assert_eq!(src_info.name, out_info.name);
                assert_eq!(src_info.dims, out_info.dims);
                assert_eq!(src_info.numel, out_info.numel);
                let exp_status = expected_status(src_info, target);
                let src_bytes = input_gguf.tensor_bytes_of(src_info).unwrap();
                let out_bytes = output.tensor_bytes_of(out_info).unwrap();
                let rep = report
                    .tensors
                    .iter()
                    .find(|r| r.name == src_info.name)
                    .unwrap();
                assert_eq!(rep.status, exp_status, "{target:?} {}", src_info.name);
                assert_eq!(rep.source_type, src_info.ty);
                assert_eq!(rep.source_bytes, src_bytes.len() as u64);
                assert_eq!(rep.output_bytes, out_bytes.len() as u64);
                sum_out_bytes += out_bytes.len() as u64;

                match exp_status {
                    TensorStatus::Quantized => {
                        assert_eq!(out_info.ty, target);
                        assert_eq!(rep.output_type, target);
                        let mut vals = vec![0f32; src_info.numel as usize];
                        dequantize_row(src_info.ty, src_bytes, &mut vals).unwrap();
                        let expected = encode_f32(&vals, target).unwrap();
                        assert_eq!(
                            out_bytes, expected,
                            "{target:?} {} differs from whole-tensor encode",
                            src_info.name
                        );
                        let out_vals =
                            dequantize_tensor(target, out_bytes, src_info.numel as usize).unwrap();
                        assert!(out_vals.iter().all(|v| v.is_finite()));
                        let rel = relative_rmse(&vals, &out_vals);
                        assert!(
                            rel <= rmse_tol,
                            "{target:?} {} rel RMSE {rel} > {rmse_tol}",
                            src_info.name
                        );
                    }
                    TensorStatus::AlreadyTarget
                    | TensorStatus::NonMatrix
                    | TensorStatus::Incompatible => {
                        assert_eq!(out_info.ty, src_info.ty);
                        assert_eq!(rep.output_type, src_info.ty);
                        assert_eq!(out_bytes, src_bytes, "{target:?} {}", src_info.name);
                    }
                    TensorStatus::Fallback => {
                        panic!(
                            "unexpected fallback in single-target test for {}",
                            src_info.name
                        )
                    }
                }
            }
            assert_eq!(report.target_tensor_bytes, sum_out_bytes);
            let expected_kept: Vec<&str> = input_gguf
                .tensors()
                .iter()
                .filter(|t| expected_status(t, target) == TensorStatus::Incompatible)
                .map(|t| t.name.as_str())
                .collect();
            let got_kept: Vec<&str> = report
                .kept_incompatible
                .iter()
                .map(|k| k.name.as_str())
                .collect();
            assert_eq!(got_kept, expected_kept, "target {target:?}");
            assert_eq!(report.kept_incompatible_count(), expected_kept.len());
            for k in &report.kept_incompatible {
                assert!(k.reason.contains("not divisible by block size"));
                assert!(!k.reason.is_empty());
            }
        }
    }

    #[test]
    fn quantize_keeps_incompatible_and_rejects_when_strict() {
        let dir = TempDir::new("incompatible");
        let input_path = dir.path().join("input.gguf");
        let output_path = dir.path().join("output.gguf");
        fs::write(&input_path, build_fixture(GgmlType::Q4_K)).unwrap();

        let strict = QuantizeOptions::new(GgmlType::Q4_K).keep_incompatible(false);
        let err = quantize_gguf(&input_path, &output_path, &strict).unwrap_err();
        match err {
            GgufError::IncompatibleTensor { name, reason } => {
                assert_eq!(name, "blk.0.attn_k.weight");
                assert!(reason.contains("128") && reason.contains("256"));
            }
            other => panic!("unexpected error: {other}"),
        }
        assert!(!output_path.exists());

        // Default keep_incompatible=true preserves the tensor in its original type.
        let report = quantize_gguf(
            &input_path,
            &output_path,
            &QuantizeOptions::new(GgmlType::Q4_K),
        )
        .unwrap();
        let kept: Vec<&str> = report
            .kept_incompatible
            .iter()
            .map(|k| k.name.as_str())
            .collect();
        assert_eq!(kept, vec!["blk.0.attn_k.weight", "blk.0.incompat.weight"]);
        let output = GgufFile::open(&output_path).unwrap();
        let k = output.tensor("blk.0.attn_k.weight").unwrap();
        assert_eq!(k.ty, GgmlType::F32);
    }

    #[test]
    fn overwrite_and_same_path_protection() {
        let dir = TempDir::new("paths");
        let input_path = dir.path().join("input.gguf");
        let output_path = dir.path().join("output.gguf");
        fs::write(&input_path, build_fixture(GgmlType::Q8_0)).unwrap();

        let opts = QuantizeOptions::new(GgmlType::Q8_0);
        let first = quantize_gguf(&input_path, &output_path, &opts).unwrap();
        assert_eq!(first.quantized + first.copied, first.tensor_count);
        assert!(output_path.is_file());
        let bytes_before = fs::read(&output_path).unwrap();

        // Existing output rejected without overwrite; file remains untouched.
        let err = quantize_gguf(&input_path, &output_path, &opts).unwrap_err();
        assert!(matches!(err, GgufError::OutputExists(p) if p == output_path));
        assert_eq!(fs::read(&output_path).unwrap(), bytes_before);

        // --force / overwrite replaces it.
        let forced = QuantizeOptions::new(GgmlType::Q8_0).overwrite(true);
        quantize_gguf(&input_path, &output_path, &forced).unwrap();
        assert!(output_path.is_file());

        // input == output is rejected before anything is written.
        let err = quantize_gguf(&input_path, &input_path, &forced).unwrap_err();
        assert!(matches!(err, GgufError::InputOutputSame(_)));

        // Same file through a normalized path alias.
        let alias = dir.path().join(".").join("input.gguf");
        let err = quantize_gguf(&input_path, &alias, &forced).unwrap_err();
        assert!(matches!(err, GgufError::InputOutputSame(_)));

        #[cfg(windows)]
        {
            let upper = dir.path().join("INPUT.GGUF");
            let err = quantize_gguf(&input_path, &upper, &forced).unwrap_err();
            assert!(matches!(err, GgufError::InputOutputSame(_)));
        }

        // On Unix, a hard link to the input is also rejected as the same file.
        #[cfg(unix)]
        {
            let hard = dir.path().join("hardlink.gguf");
            fs::hard_link(&input_path, &hard).unwrap();
            let err = quantize_gguf(&input_path, &hard, &forced).unwrap_err();
            assert!(matches!(err, GgufError::InputOutputSame(_)));
        }

        // Unsupported legacy target is rejected up front.
        let err = quantize_gguf(
            &input_path,
            &dir.path().join("legacy.gguf"),
            &QuantizeOptions::new(GgmlType::Q4_0_4_4),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            GgufError::UnsupportedQuantTarget(GgmlType::Q4_0_4_4)
        ));
    }

    #[test]
    fn whole_tensor_fallback_when_source_row_is_misaligned() {
        // Valid GGUF: 256 elements in one Q4_K block, but split into rows of
        // 128 so the source row is not a multiple of its own block size.
        let dir = TempDir::new("fallback");
        let input_path = dir.path().join("input.gguf");
        let output_path = dir.path().join("output.gguf");
        let vals = sample_values(256, 0x7777);
        let src_bytes = encode_f32(&vals, GgmlType::Q4_K).unwrap();
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_tensor("weird.weight", &[128, 2], GgmlType::Q4_K, src_bytes.clone());
        fs::write(&input_path, b.build().unwrap()).unwrap();

        let report = quantize_gguf(
            &input_path,
            &output_path,
            &QuantizeOptions::new(GgmlType::Q8_0),
        )
        .unwrap();
        assert_eq!(report.quantized, 1);
        assert_eq!(report.kept_incompatible_count(), 0);
        let out = GgufFile::open(&output_path).unwrap();
        let out_bytes = out.tensor_bytes("weird.weight").unwrap();
        let mut f = vec![0f32; 256];
        dequantize_row(GgmlType::Q4_K, &src_bytes, &mut f).unwrap();
        let expected = encode_f32(&f, GgmlType::Q8_0).unwrap();
        assert_eq!(out_bytes, &expected[..]);
    }

    #[test]
    fn row_parallel_order_matches_source_rows() {
        for target in [GgmlType::Q8_0, GgmlType::Q4_K] {
            let dir = TempDir::new("rows");
            let rows = 8usize;
            let cols = 256usize;
            let mut vals = vec![0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let base = (r as f32 - 3.5) * 0.25;
                    let ripple = (((c * 37) % 101) as f32 - 50.0) / 250.0;
                    vals[r * cols + c] = base + ripple;
                }
            }
            let src_bytes = encode_f32(&vals, GgmlType::F16).unwrap();
            let mut b = GgufBuilder::new();
            b.add_metadata("general.architecture", Value::String("llama".into()));
            b.add_tensor(
                "rows.weight",
                &[cols as u64, rows as u64],
                GgmlType::F16,
                src_bytes.clone(),
            );
            let input_bytes = b.build().unwrap();
            let input_copy = input_bytes.clone();
            let input_path = dir.path().join("input.gguf");
            let output_path = dir.path().join(format!("out-{}.gguf", target.name()));
            fs::write(&input_path, &input_bytes).unwrap();

            let report =
                quantize_gguf(&input_path, &output_path, &QuantizeOptions::new(target)).unwrap();
            assert_eq!(report.quantized, 1);
            assert_eq!(report.copied, 0);
            assert_eq!(report.kept_incompatible_count(), 0);

            let input_gguf = GgufFile::from_bytes(input_copy).unwrap();
            let src_all = input_gguf
                .tensor_bytes_of(input_gguf.tensors().first().unwrap())
                .unwrap();
            let out = GgufFile::open(&output_path).unwrap();
            let out_info = &out.tensors()[0];
            assert_eq!(out_info.ty, target);
            let out_all = out.tensor_bytes_of(out_info).unwrap();
            let src_row_bytes = cols / GgmlType::F16.block_size() * GgmlType::F16.type_size();
            let dst_row_bytes = cols / target.block_size() * target.type_size();
            assert_eq!(out_all.len(), rows * dst_row_bytes);

            for r in 0..rows {
                let src_row = &src_all[r * src_row_bytes..(r + 1) * src_row_bytes];
                let out_row = &out_all[r * dst_row_bytes..(r + 1) * dst_row_bytes];
                let mut src_f = vec![0f32; cols];
                dequantize_row(GgmlType::F16, src_row, &mut src_f).unwrap();
                let expected_row = encode_f32(&src_f, target).unwrap();
                assert_eq!(out_row, &expected_row[..], "{target:?} row {r}");

                let mut out_f = vec![0f32; cols];
                dequantize_row(target, out_row, &mut out_f).unwrap();
                let src_mean = src_f.iter().sum::<f32>() / cols as f32;
                let out_mean = out_f.iter().sum::<f32>() / cols as f32;
                assert!(
                    (src_mean - out_mean).abs() < 0.15,
                    "{target:?} row {r}: src mean {src_mean}, out mean {out_mean}"
                );
                // Wrongly ordered rows would be a poor match for this row.
                let other = (r + 1) % rows;
                let mut other_f = vec![0f32; cols];
                dequantize_row(
                    GgmlType::F16,
                    &src_all[other * src_row_bytes..(other + 1) * src_row_bytes],
                    &mut other_f,
                )
                .unwrap();
                let own_err = relative_rmse(&src_f, &out_f);
                let cross_err = relative_rmse(&other_f, &out_f);
                assert!(
                    own_err < cross_err,
                    "{target:?} row {r}: own rel RMSE {own_err} !< cross {cross_err}"
                );
            }
        }
    }

    #[test]
    fn small_and_large_tensor_paths_match_whole_tensor_encode() {
        // (rows, cols): rows < 4 selects the serial path; the 8 x 8704 case
        // exceeds the 256 KiB value / 128 KiB source thresholds and exercises
        // the Rayon row-parallel path. A small 8-row matrix also uses serial.
        for (case, (rows, cols)) in [(0usize, (2usize, 256usize)), (1, (8, 256)), (2, (8, 8704))] {
            let dir = TempDir::new(&format!("threshold-{case}"));
            let input_path = dir.path().join("input.gguf");
            let output_path = dir.path().join("output.gguf");
            let mut vals = vec![0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let base = (r as f32 - 3.0) * 0.125;
                    let ripple = (((c * 29 + r * 7) % 97) as f32 - 48.0) / 200.0;
                    vals[r * cols + c] = base + ripple;
                }
            }
            let target = GgmlType::Q8_0;
            let src_bytes = encode_f32(&vals, GgmlType::F16).unwrap();
            let mut b = GgufBuilder::new();
            b.add_tensor(
                "t.weight",
                &[cols as u64, rows as u64],
                GgmlType::F16,
                src_bytes,
            );
            fs::write(&input_path, b.build().unwrap()).unwrap();

            let report =
                quantize_gguf(&input_path, &output_path, &QuantizeOptions::new(target)).unwrap();
            assert_eq!(report.quantized, 1);
            assert_eq!(report.copied, 0);
            assert_eq!(report.kept_incompatible_count(), 0);

            let out = GgufFile::open(&output_path).unwrap();
            let out_bytes = out.tensor_bytes("t.weight").unwrap();
            let mut src_f = vec![0f32; rows * cols];
            let input = GgufFile::open(&input_path).unwrap();
            dequantize_row(
                GgmlType::F16,
                input.tensor_bytes("t.weight").unwrap(),
                &mut src_f,
            )
            .unwrap();
            let expected = encode_f32(&src_f, target).unwrap();
            assert_eq!(out_bytes, &expected[..], "case {case}");
        }
    }

    #[test]
    fn malformed_overflowing_gguf_is_rejected_cleanly() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&crate::GGUF_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.push(b't');
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&(1u64 << 61).to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&GgmlType::F32.id().to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }

        let dir = TempDir::new("malformed");
        let input_path = dir.path().join("bad.gguf");
        let output_path = dir.path().join("out.gguf");
        fs::write(&input_path, bytes).unwrap();
        let err = quantize_gguf(
            &input_path,
            &output_path,
            &QuantizeOptions::new(GgmlType::Q8_0),
        )
        .unwrap_err();
        match err {
            GgufError::Quant(crate::quant::QuantError::SizeOverflow { ty, numel }) => {
                assert_eq!(ty, GgmlType::F32);
                assert_eq!(numel, 1 << 62);
            }
            other => panic!("expected clean size-overflow error, got {other:?}"),
        }
        assert!(!output_path.exists());
    }

    fn add_f16_matrix(b: &mut GgufBuilder, name: &str, cols: usize, rows: usize, seed: u64) {
        let vals = sample_values(cols * rows, seed);
        let bytes = encode_f32(&vals, GgmlType::F16).unwrap();
        b.add_tensor(name, &[cols as u64, rows as u64], GgmlType::F16, bytes);
    }

    fn build_recipe_fixture() -> Vec<u8> {
        let mut b = GgufBuilder::new().with_alignment(64);
        add_metadata(&mut b);

        // 1-D norm (copied unchanged, never fallback-quantized).
        let norm = sample_values(64, 0x1001);
        b.add_tensor(
            "blk.0.attn_norm.weight",
            &[64],
            GgmlType::F32,
            encode_f32(&norm, GgmlType::F32).unwrap(),
        );

        // Row length 256 fits every K-quant block.
        add_f16_matrix(&mut b, "token_embd.weight", 256, 2, 0x2001);
        add_f16_matrix(&mut b, "output.weight", 256, 2, 0x2002);

        // Already Q4_K to exercise already-target copying for the Q4 recipes.
        let q_vals = sample_values(256 * 2, 0x3001);
        b.add_tensor(
            "blk.0.attn_q.weight",
            &[256, 2],
            GgmlType::Q4_K,
            encode_f32(&q_vals, GgmlType::Q4_K).unwrap(),
        );

        // 4 layers -> second half is layers 2 and 3.
        for l in 0..4usize {
            add_f16_matrix(
                &mut b,
                &format!("blk.{l}.attn_v.weight"),
                256,
                2,
                0x4000 + l as u64,
            );
            add_f16_matrix(
                &mut b,
                &format!("blk.{l}.ffn_down.weight"),
                256,
                2,
                0x4100 + l as u64,
            );
        }
        add_f16_matrix(&mut b, "blk.0.ffn_gate.weight", 256, 2, 0x4200);
        add_f16_matrix(&mut b, "blk.2.ffn_gate.weight", 256, 2, 0x4202);

        // Row 64 and 96 are incompatible with block-256 K-quants but fit a
        // block-32 fallback such as Q5_0/Q8_0.
        add_f16_matrix(&mut b, "blk.0.attn_k.weight", 64, 2, 0x4300);
        add_f16_matrix(&mut b, "blk.0.incompat.weight", 96, 2, 0x4301);

        b.build().unwrap()
    }

    #[test]
    fn recipe_names_and_layer_selection() {
        assert_eq!(QuantRecipe::parse("q4_k_m"), Some(QuantRecipe::Q4KM));
        assert_eq!(QuantRecipe::parse("Q4-K-M"), Some(QuantRecipe::Q4KM));
        assert_eq!(QuantRecipe::parse("q4km"), Some(QuantRecipe::Q4KM));
        assert_eq!(QuantRecipe::parse(" q4_k_s "), Some(QuantRecipe::Q4KS));
        assert_eq!(QuantRecipe::parse("Q5-K-S"), Some(QuantRecipe::Q5KS));
        assert_eq!(QuantRecipe::parse("Q5KM"), Some(QuantRecipe::Q5KM));
        assert_eq!(QuantRecipe::parse("q3-k-m"), Some(QuantRecipe::Q3KM));
        assert_eq!(QuantRecipe::parse("Q3KS"), Some(QuantRecipe::Q3KS));
        assert_eq!(QuantRecipe::parse("q8_0"), None);
        assert_eq!(QuantRecipe::parse("q4_k_x"), None);
        assert_eq!(QuantRecipe::parse(""), None);

        assert_eq!(QuantRecipe::Q4KM.main_type(), GgmlType::Q4_K);
        assert_eq!(QuantRecipe::Q4KM.high_type(), Some(GgmlType::Q6_K));
        assert_eq!(QuantRecipe::Q4KS.high_type(), None);
        assert_eq!(QuantRecipe::Q5KM.main_type(), GgmlType::Q5_K);
        assert_eq!(QuantRecipe::Q5KM.high_type(), Some(GgmlType::Q6_K));
        assert_eq!(QuantRecipe::Q5KS.high_type(), None);
        assert_eq!(QuantRecipe::Q3KM.main_type(), GgmlType::Q3_K);
        assert_eq!(QuantRecipe::Q3KM.high_type(), Some(GgmlType::Q4_K));
        assert_eq!(QuantRecipe::Q3KS.high_type(), None);

        // 4 layers: layers 2 and 3 are the second half.
        let r = QuantRecipe::Q4KM;
        for name in ["output.weight", "token_embd.weight"] {
            assert_eq!(r.target_for_tensor(name, 4), GgmlType::Q6_K, "{name}");
            assert_eq!(QuantRecipe::Q4KS.target_for_tensor(name, 4), GgmlType::Q4_K);
        }
        for name in [
            "blk.2.attn_v.weight",
            "blk.3.attn_v.weight",
            "blk.2.ffn_down.weight",
            "blk.3.ffn_down.weight",
        ] {
            assert_eq!(r.target_for_tensor(name, 4), GgmlType::Q6_K, "{name}");
        }
        for name in [
            "blk.0.attn_v.weight",
            "blk.1.attn_v.weight",
            "blk.0.ffn_down.weight",
            "blk.1.ffn_down.weight",
            "blk.2.ffn_gate.weight",
            "blk.2.attn_q.weight",
            "foo.attn_v.weight",
        ] {
            assert_eq!(r.target_for_tensor(name, 4), GgmlType::Q4_K, "{name}");
        }
        // 2 layers: layer 1 is in the second half, layer 0 is not.
        assert_eq!(
            r.target_for_tensor("blk.0.attn_v.weight", 2),
            GgmlType::Q4_K
        );
        assert_eq!(
            r.target_for_tensor("blk.1.attn_v.weight", 2),
            GgmlType::Q6_K
        );
        // Unknown layer count never promotes layer-dependent tensors.
        assert_eq!(
            r.target_for_tensor("blk.0.attn_v.weight", 0),
            GgmlType::Q4_K
        );
        assert_eq!(
            QuantRecipe::Q3KM.target_for_tensor("blk.3.ffn_down.weight", 4),
            GgmlType::Q4_K
        );
        assert_eq!(
            QuantRecipe::Q5KM.target_for_tensor("output.weight", 4),
            GgmlType::Q6_K
        );
    }

    #[test]
    fn recipes_apply_documented_more_bits_policy() {
        let dir = TempDir::new("recipes");
        let input_path = dir.path().join("input.gguf");
        fs::write(&input_path, build_recipe_fixture()).unwrap();
        let input_gguf = GgufFile::open(&input_path).unwrap();
        let layer_count = detect_layer_count(input_gguf.tensors());
        assert_eq!(layer_count, 4);

        for recipe in QuantRecipe::ALL {
            let output_path = dir.path().join(format!("out-{}.gguf", recipe.name()));
            let opts = QuantizeOptions::recipe(recipe);
            assert!(opts.fallback.is_none());
            assert!(opts.keep_incompatible);
            assert!(!opts.overwrite);
            assert_eq!(opts.target, QuantTarget::Recipe(recipe));
            let report = quantize_gguf(&input_path, &output_path, &opts).unwrap();
            assert_eq!(report.target, QuantTarget::Recipe(recipe));
            assert_eq!(report.fallback_type, None);
            assert_eq!(report.fallback, 0);
            assert_eq!(report.tensor_count, input_gguf.tensors().len());
            assert_eq!(
                report.quantized
                    + report.fallback
                    + report.copied
                    + report.kept_incompatible_count(),
                report.tensor_count
            );

            let out = GgufFile::open(&output_path).unwrap();
            assert_eq!(out.metadata(), input_gguf.metadata());
            assert_eq!(out.tensors().len(), input_gguf.tensors().len());

            let mut expected_quantized = 0usize;
            let mut expected_already = 0usize;
            let mut expected_nonmatrix = 0usize;
            let mut expected_kept: Vec<&str> = Vec::new();
            for (src_info, out_info) in input_gguf.tensors().iter().zip(out.tensors()) {
                let name = src_info.name.as_str();
                assert_eq!(name, out_info.name);
                assert_eq!(src_info.dims, out_info.dims);
                let selected = recipe.target_for_tensor(name, layer_count);
                let src_bytes = input_gguf.tensor_bytes_of(src_info).unwrap();
                let out_bytes = out.tensor_bytes_of(out_info).unwrap();
                let rep = report.tensors.iter().find(|r| r.name == name).unwrap();
                assert_eq!(rep.source_type, src_info.ty);
                assert_eq!(rep.source_bytes, src_bytes.len() as u64);
                assert_eq!(rep.output_bytes, out_bytes.len() as u64);
                if src_info.ty == selected {
                    expected_already += 1;
                    assert_eq!(rep.status, TensorStatus::AlreadyTarget, "{recipe:?} {name}");
                    assert_eq!(rep.output_type, src_info.ty);
                    assert_eq!(out_info.ty, src_info.ty);
                    assert_eq!(out_bytes, src_bytes, "{recipe:?} {name}");
                } else if src_info.dims.len() < 2 {
                    expected_nonmatrix += 1;
                    assert_eq!(rep.status, TensorStatus::NonMatrix, "{recipe:?} {name}");
                    assert_eq!(rep.output_type, src_info.ty);
                    assert_eq!(out_info.ty, src_info.ty);
                    assert_eq!(out_bytes, src_bytes, "{recipe:?} {name}");
                } else if target_incompat_reason(src_info, selected).is_some() {
                    expected_kept.push(name);
                    assert_eq!(rep.status, TensorStatus::Incompatible, "{recipe:?} {name}");
                    assert_eq!(rep.output_type, src_info.ty);
                    assert_eq!(out_info.ty, src_info.ty);
                    assert_eq!(out_bytes, src_bytes, "{recipe:?} {name}");
                    assert!(rep
                        .reason
                        .as_ref()
                        .unwrap()
                        .contains("not divisible by block size"));
                } else {
                    expected_quantized += 1;
                    assert_eq!(rep.status, TensorStatus::Quantized, "{recipe:?} {name}");
                    assert_eq!(rep.output_type, selected);
                    assert_eq!(
                        out_info.ty,
                        selected,
                        "{recipe:?} {name}: expected {}",
                        selected.name()
                    );
                    let mut vals = vec![0f32; src_info.numel as usize];
                    dequantize_row(src_info.ty, src_bytes, &mut vals).unwrap();
                    let expected = encode_f32(&vals, selected).unwrap();
                    assert_eq!(out_bytes, &expected[..], "{recipe:?} {name}");
                    let out_vals =
                        dequantize_tensor(selected, out_bytes, src_info.numel as usize).unwrap();
                    assert!(out_vals.iter().all(|v| v.is_finite()), "{recipe:?} {name}");
                }
            }
            assert_eq!(report.quantized, expected_quantized);
            assert_eq!(report.already_target_count(), expected_already);
            assert_eq!(report.non_matrix_count(), expected_nonmatrix);
            assert_eq!(report.copied, expected_already + expected_nonmatrix);
            let kept: Vec<&str> = report
                .kept_incompatible
                .iter()
                .map(|k| k.name.as_str())
                .collect();
            assert_eq!(kept, expected_kept);
            assert_eq!(kept, vec!["blk.0.attn_k.weight", "blk.0.incompat.weight"]);

            let ty_of = |name: &str| out.tensor(name).unwrap().ty;
            if recipe.high_type().is_some() {
                let high = recipe.high_type().unwrap();
                assert_eq!(ty_of("output.weight"), high);
                assert_eq!(ty_of("token_embd.weight"), high);
                assert_eq!(ty_of("blk.1.attn_v.weight"), recipe.main_type());
                assert_eq!(ty_of("blk.2.attn_v.weight"), high);
                assert_eq!(ty_of("blk.3.ffn_down.weight"), high);
                assert_eq!(ty_of("blk.1.ffn_down.weight"), recipe.main_type());
                assert_eq!(ty_of("blk.2.ffn_gate.weight"), recipe.main_type());
            } else {
                for name in [
                    "output.weight",
                    "token_embd.weight",
                    "blk.2.attn_v.weight",
                    "blk.3.ffn_down.weight",
                ] {
                    assert_eq!(ty_of(name), recipe.main_type(), "{recipe:?} {name}");
                }
            }
            // Source already Q4_K: copied for Q4 recipes, re-encoded otherwise.
            if matches!(recipe, QuantRecipe::Q4KM | QuantRecipe::Q4KS) {
                assert_eq!(ty_of("blk.0.attn_q.weight"), GgmlType::Q4_K);
                let rep = report
                    .tensors
                    .iter()
                    .find(|r| r.name == "blk.0.attn_q.weight")
                    .unwrap();
                assert_eq!(rep.status, TensorStatus::AlreadyTarget);
            } else {
                assert_eq!(ty_of("blk.0.attn_q.weight"), recipe.main_type());
            }
        }
    }

    #[test]
    fn fallback_encodes_incompatible_tensors_when_compatible() {
        let dir = TempDir::new("fallback-ok");
        let input_path = dir.path().join("input.gguf");
        fs::write(&input_path, build_recipe_fixture()).unwrap();
        let input = GgufFile::open(&input_path).unwrap();

        for (tag, target, fallback_ty) in [
            (
                "recipe",
                QuantTarget::Recipe(QuantRecipe::Q4KM),
                GgmlType::Q5_0,
            ),
            (
                "single",
                QuantTarget::Single(GgmlType::Q4_K),
                GgmlType::Q8_0,
            ),
        ] {
            let output_path = dir.path().join(format!("out-{tag}.gguf"));
            let opts = QuantizeOptions::new(GgmlType::Q4_K)
                .with_target(target)
                .fallback(fallback_ty);
            let report = quantize_gguf(&input_path, &output_path, &opts).unwrap();
            assert_eq!(report.target, target);
            assert_eq!(report.fallback_type, Some(fallback_ty));
            assert_eq!(report.fallback, 2);
            assert_eq!(report.fallback_count(), 2);
            assert_eq!(report.kept_incompatible_count(), 0);
            assert_eq!(
                report.quantized
                    + report.fallback
                    + report.copied
                    + report.kept_incompatible_count(),
                report.tensor_count
            );

            let out = GgufFile::open(&output_path).unwrap();
            assert_eq!(out.metadata(), input.metadata());
            for name in ["blk.0.attn_k.weight", "blk.0.incompat.weight"] {
                let src_info = input.tensor(name).unwrap();
                let src_bytes = input.tensor_bytes_of(src_info).unwrap();
                let out_info = out.tensor(name).unwrap();
                let out_bytes = out.tensor_bytes_of(out_info).unwrap();
                let rep = report.tensors.iter().find(|r| r.name == name).unwrap();
                assert_eq!(rep.status, TensorStatus::Fallback, "{tag} {name}");
                assert_eq!(rep.output_type, fallback_ty);
                assert_eq!(out_info.ty, fallback_ty);
                let reason = rep.reason.as_ref().unwrap();
                assert!(reason.contains("fallback"), "{tag} {name}: {reason}");
                assert!(
                    reason.contains("not divisible by block size"),
                    "{tag} {name}: {reason}"
                );
                let mut vals = vec![0f32; src_info.numel as usize];
                dequantize_row(src_info.ty, src_bytes, &mut vals).unwrap();
                let expected = encode_f32(&vals, fallback_ty).unwrap();
                assert_eq!(out_bytes, &expected[..], "{tag} {name}");
                let out_vals =
                    dequantize_tensor(fallback_ty, out_bytes, out_info.numel as usize).unwrap();
                assert!(out_vals.iter().all(|v| v.is_finite()), "{tag} {name}");
            }
            // Non-matrix and already-target tensors are copied, never fallback-quantized.
            let norm = report
                .tensors
                .iter()
                .find(|r| r.name == "blk.0.attn_norm.weight")
                .unwrap();
            assert_eq!(norm.status, TensorStatus::NonMatrix);
            assert_eq!(norm.output_type, GgmlType::F32);
            let q = report
                .tensors
                .iter()
                .find(|r| r.name == "blk.0.attn_q.weight")
                .unwrap();
            assert_eq!(q.status, TensorStatus::AlreadyTarget);
            assert_eq!(
                out.tensor("blk.0.attn_norm.weight").unwrap().ty,
                GgmlType::F32
            );
            assert_eq!(
                out.tensor("blk.0.attn_q.weight").unwrap().ty,
                GgmlType::Q4_K
            );
        }
    }

    #[test]
    fn fallback_precedence_incompatible_and_validation() {
        let dir = TempDir::new("fallback-edge");
        let input_path = dir.path().join("input.gguf");
        fs::write(&input_path, build_recipe_fixture()).unwrap();

        // A compatible fallback takes precedence even under strict mode.
        let out_strict_fb = dir.path().join("strict-fallback.gguf");
        let opts = QuantizeOptions::recipe(QuantRecipe::Q4KM)
            .fallback(GgmlType::Q5_0)
            .keep_incompatible(false);
        let report = quantize_gguf(&input_path, &out_strict_fb, &opts).unwrap();
        assert_eq!(report.fallback, 2);
        assert_eq!(report.kept_incompatible_count(), 0);

        // A fallback with a block size that also does not fit keeps the tensor
        // incompatible; strict mode then errors on that tensor.
        let out_big_fb = dir.path().join("big-fallback.gguf");
        let opts = QuantizeOptions::new(GgmlType::Q4_K).fallback(GgmlType::Q6_K);
        let report = quantize_gguf(&input_path, &out_big_fb, &opts).unwrap();
        assert_eq!(report.fallback, 0);
        assert_eq!(report.kept_incompatible_count(), 2);
        for kept in &report.kept_incompatible {
            assert!(kept.reason.contains("not divisible by block size"));
            assert!(kept.reason.contains(&format!(
                "fallback {} also incompatible",
                GgmlType::Q6_K.name()
            )));
        }
        let big_out = GgufFile::open(&out_big_fb).unwrap();
        assert_eq!(
            big_out.tensor("blk.0.attn_k.weight").unwrap().ty,
            GgmlType::F16
        );

        let out_strict = dir.path().join("strict-error.gguf");
        let err = quantize_gguf(
            &input_path,
            &out_strict,
            &QuantizeOptions::new(GgmlType::Q4_K)
                .fallback(GgmlType::Q6_K)
                .keep_incompatible(false),
        )
        .unwrap_err();
        match err {
            GgufError::IncompatibleTensor { name, reason } => {
                assert_eq!(name, "blk.0.attn_k.weight");
                assert!(reason.contains(&format!(
                    "fallback {} also incompatible",
                    GgmlType::Q6_K.name()
                )));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert!(!out_strict.exists());

        // Single target == fallback is rejected up front.
        let out_same = dir.path().join("same.gguf");
        let err = quantize_gguf(
            &input_path,
            &out_same,
            &QuantizeOptions::new(GgmlType::Q4_K).fallback(GgmlType::Q4_K),
        )
        .unwrap_err();
        match err {
            GgufError::InvalidQuantFallback(msg) => {
                assert!(msg.contains("same as the single target"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert!(!out_same.exists());

        // Recipe fallback equal to the per-tensor selected type is ignored (no-op).
        let out_same_recipe = dir.path().join("same-recipe.gguf");
        let report = quantize_gguf(
            &input_path,
            &out_same_recipe,
            &QuantizeOptions::recipe(QuantRecipe::Q4KM).fallback(GgmlType::Q4_K),
        )
        .unwrap();
        assert_eq!(report.fallback, 0);
        assert_eq!(report.kept_incompatible_count(), 2);

        // Unsupported legacy target/fallback types are rejected up front.
        let out_legacy_fb = dir.path().join("legacy-fallback.gguf");
        let err = quantize_gguf(
            &input_path,
            &out_legacy_fb,
            &QuantizeOptions::new(GgmlType::Q8_0).fallback(GgmlType::Q4_0_4_4),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            GgufError::UnsupportedQuantFallback(GgmlType::Q4_0_4_4)
        ));
        let err = quantize_gguf(
            &input_path,
            &dir.path().join("legacy-target.gguf"),
            &QuantizeOptions::new(GgmlType::Q4_0_4_4),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            GgufError::UnsupportedQuantTarget(GgmlType::Q4_0_4_4)
        ));
    }
}
