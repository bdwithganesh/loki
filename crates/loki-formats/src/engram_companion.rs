//! DeepSeek-V4.1 Engram companion container discovery and validation.
//!
//! The text container declares an `engram` component (layers, per-layer row
//! counts, total rows, row width, table format and optional table SHA-256) but
//! stores the n-gram table in a separate component-only `.ninfer` container
//! (`DeepseekV41EngramTable` / `deepseek_v41_engram`) holding a single
//! `engram/table` binding plus a `hot_profile` resource. This module owns the
//! shared expectation/matching logic used by `loki inspect`, direct loading
//! and the engine's hot-row cache seeding.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use loki_gguf::GgmlType;
use serde_json::Value as Json;

use crate::error::{io_at, FormatError};
use crate::legacy_v3::{legacy_format_to_ggml, LegacyV3File, Object};

pub const ENGRAM_ARCH: &str = "DeepseekV41EngramTable";
pub const ENGRAM_MODEL_TYPE: &str = "deepseek_v41_engram";
pub const HOT_PROFILE_MAGIC: &[u8; 8] = b"NFNGHOT1";
pub const HOT_PROFILE_HEADER_BYTES: u64 = 40;
pub const ENGRAM_ROW_WIDTH: u64 = 256;
pub const ENGRAM_TABLE_FORMAT: &str = "gguf_iq4_nl";

fn layout(detail: impl Into<String>) -> FormatError {
    FormatError::UnsupportedLayout {
        detail: detail.into(),
    }
}

fn json_u64_array(value: Option<&Json>) -> Option<Vec<u64>> {
    let items = value?.as_array()?;
    items.iter().map(|v| v.as_u64()).collect()
}

fn json_u64(value: Option<&Json>) -> Option<u64> {
    value?.as_u64()
}

/// Engram table contract declared by the main text container.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngramExpectation {
    pub layers: Option<Vec<u64>>,
    pub layer_rows: Option<Vec<u64>>,
    pub rows: Option<u64>,
    pub row_width: Option<u64>,
    pub format: Option<String>,
    pub table_sha256: Option<String>,
}

/// Engram table config declared by the main container: prefer the `engram`
/// component config (`layers`, `layer_rows`, `rows`, `row_width`, `format`,
/// `table_sha256`), falling back to the text config's `engram_layer_ids` /
/// `engram_num_embeddings`.
pub fn main_engram_expectation(file: &LegacyV3File) -> EngramExpectation {
    let engram_cfg = file.component("engram").and_then(|c| c.config.as_ref());
    let text_cfg = file.component("text").and_then(|c| c.config.as_ref());
    let layers = engram_cfg
        .and_then(|c| json_u64_array(c.get("layers")))
        .or_else(|| text_cfg.and_then(|c| json_u64_array(c.get("engram_layer_ids"))));
    let layer_rows = engram_cfg
        .and_then(|c| json_u64_array(c.get("layer_rows")))
        .or_else(|| text_cfg.and_then(|c| json_u64_array(c.get("engram_num_embeddings"))));
    let rows = engram_cfg
        .and_then(|c| json_u64(c.get("rows")))
        .or_else(|| {
            layer_rows
                .as_ref()
                .and_then(|v| v.iter().try_fold(0u64, |acc, &n| acc.checked_add(n)))
        });
    let row_width = engram_cfg.and_then(|c| json_u64(c.get("row_width")));
    let format = engram_cfg
        .and_then(|c| c.get("format"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let table_sha256 = engram_cfg
        .and_then(|c| c.get("table_sha256"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    EngramExpectation {
        layers,
        layer_rows,
        rows,
        row_width,
        format,
        table_sha256,
    }
}

/// Whether `candidate`'s Engram component config matches `expected`.
pub fn engram_config_matches(candidate: &LegacyV3File, expected: &EngramExpectation) -> bool {
    let Some(cfg) = candidate
        .component("engram")
        .and_then(|c| c.config.as_ref())
    else {
        return false;
    };
    if let Some(layers) = &expected.layers {
        if json_u64_array(cfg.get("layers")).as_ref() != Some(layers) {
            return false;
        }
    }
    if let Some(layer_rows) = &expected.layer_rows {
        if json_u64_array(cfg.get("layer_rows")).as_ref() != Some(layer_rows) {
            return false;
        }
    }
    if let Some(rows) = expected.rows {
        if json_u64(cfg.get("rows")) != Some(rows) {
            return false;
        }
    }
    if let Some(row_width) = expected.row_width {
        if json_u64(cfg.get("row_width")) != Some(row_width) {
            return false;
        }
    }
    if let Some(format) = &expected.format {
        if cfg.get("format").and_then(|v| v.as_str()) != Some(format.as_str()) {
            return false;
        }
    }
    if let Some(expected_sha) = &expected.table_sha256 {
        // A companion must declare the same digest as the text model; a
        // candidate with a stripped/omitted digest is not a valid match.
        match cfg.get("table_sha256").and_then(|v| v.as_str()) {
            Some(got) if got.eq_ignore_ascii_case(expected_sha) => {}
            _ => return false,
        }
    }
    true
}

/// Parsed `NFNGHOT1` hot-row profile header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HotProfileInfo {
    pub table_rows: u64,
    pub hash_fingerprint: u64,
    pub corpus_tokens: u64,
    /// Number of frequency-ranked row ids following the 40-byte header.
    pub count: u64,
    /// Absolute file offset of the first row id (header + 40).
    pub ids_abs_offset: u64,
    /// Absolute file offset of the 40-byte header.
    pub header_abs_offset: u64,
    /// Total resource size in bytes (`40 + count * 4`).
    pub bytes: u64,
}

/// Validated Engram companion container.
#[derive(Debug, Clone)]
pub struct EngramCompanionInfo {
    pub path: PathBuf,
    pub layers: Vec<u64>,
    pub layer_rows: Vec<u64>,
    pub rows: u64,
    pub row_width: u64,
    pub table_ty: GgmlType,
    pub table_format: String,
    /// Absolute file offset of the table tensor's first byte.
    pub table_abs_offset: u64,
    pub table_bytes: u64,
    pub table_sha256: Option<String>,
    pub hot_profile: Option<HotProfileInfo>,
}

fn read_at(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
    let mut f = File::open(path).map_err(|e| io_at(path, e))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| io_at(path, e))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).map_err(|e| io_at(path, e))?;
    Ok(buf)
}

fn parse_hot_profile(
    path: &Path,
    object: &crate::legacy_v3::ResourceObject,
    rows: u64,
) -> Result<HotProfileInfo, FormatError> {
    let corrupt = |detail: String| FormatError::CorruptTensor {
        name: object.id.clone(),
        detail,
    };
    if object.bytes < HOT_PROFILE_HEADER_BYTES {
        return Err(corrupt(format!(
            "hot_profile resource is {} bytes, shorter than the {HOT_PROFILE_HEADER_BYTES}-byte header",
            object.bytes
        )));
    }
    let header = read_at(path, object.abs_offset, HOT_PROFILE_HEADER_BYTES as usize)?;
    if &header[0..8] != HOT_PROFILE_MAGIC {
        return Err(corrupt(format!(
            "hot_profile magic {:02x?} is not NFNGHOT1",
            &header[0..8]
        )));
    }
    let table_rows = u64::from_le_bytes(header[8..16].try_into().expect("8 bytes"));
    let hash_fingerprint = u64::from_le_bytes(header[16..24].try_into().expect("8 bytes"));
    let corpus_tokens = u64::from_le_bytes(header[24..32].try_into().expect("8 bytes"));
    let count = u64::from_le_bytes(header[32..40].try_into().expect("8 bytes"));
    if table_rows != rows {
        return Err(corrupt(format!(
            "hot_profile table_rows {table_rows} does not match the table's {rows} rows"
        )));
    }
    let expected_ids = count
        .checked_mul(4)
        .ok_or_else(|| corrupt("hot_profile id count overflows u64".into()))?;
    let expected_bytes = HOT_PROFILE_HEADER_BYTES
        .checked_add(expected_ids)
        .ok_or_else(|| corrupt("hot_profile byte length overflows u64".into()))?;
    if object.bytes != expected_bytes {
        return Err(corrupt(format!(
            "hot_profile resource is {} bytes; header count {count} requires {expected_bytes}",
            object.bytes
        )));
    }
    if count > 0 {
        // Validate every row id is in range without materializing the full list:
        // map the companion file and take the parallel max over the u32 ids.
        let file = File::open(path).map_err(|e| io_at(path, e))?;
        // SAFETY: the companion container is treated as read-only for the
        // lifetime of this mapping; no code mutates or truncates the file.
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file) }.map_err(|e| io_at(path, e))?;
        let start = usize::try_from(object.abs_offset + HOT_PROFILE_HEADER_BYTES)
            .map_err(|_| corrupt("hot_profile offset exceeds usize".into()))?;
        let len = usize::try_from(expected_ids)
            .map_err(|_| corrupt("hot_profile id bytes exceed usize".into()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| corrupt("hot_profile id range overflows".into()))?;
        let ids = mmap
            .get(start..end)
            .ok_or_else(|| corrupt("hot_profile id range is outside the file".into()))?;
        use rayon::prelude::*;
        let max_id = ids
            .par_chunks(4 * 16384)
            .map(|chunk| {
                let mut m = 0u32;
                for c in chunk.chunks_exact(4) {
                    let id = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if id > m {
                        m = id;
                    }
                }
                m
            })
            .max()
            .unwrap_or(0);
        if u64::from(max_id) >= rows {
            return Err(corrupt(format!(
                "hot_profile row id {max_id} is outside the {rows}-row table"
            )));
        }
    }
    Ok(HotProfileInfo {
        table_rows,
        hash_fingerprint,
        corpus_tokens,
        count,
        ids_abs_offset: object.abs_offset + HOT_PROFILE_HEADER_BYTES,
        header_abs_offset: object.abs_offset,
        bytes: object.bytes,
    })
}

/// Read the first `max_rows` frequency-ranked row ids from a validated hot
/// profile (hottest first). Returns at most `min(max_rows, count)` ids.
pub fn read_hot_profile_prefix(
    path: &Path,
    info: &HotProfileInfo,
    max_rows: usize,
) -> Result<Vec<u32>, FormatError> {
    let take = (info.count as usize).min(max_rows);
    if take == 0 {
        return Ok(Vec::new());
    }
    let raw = read_at(path, info.ids_abs_offset, take * 4)?;
    let mut out = Vec::with_capacity(take);
    for chunk in raw.chunks_exact(4) {
        let id = u32::from_le_bytes(chunk.try_into().expect("4 bytes"));
        if u64::from(id) >= info.table_rows {
            return Err(FormatError::CorruptTensor {
                name: "hot_profile".into(),
                detail: format!("row id {id} is outside the {}-row table", info.table_rows),
            });
        }
        out.push(id);
    }
    Ok(out)
}

fn parse_engram_config(
    file: &LegacyV3File,
) -> Result<(Vec<u64>, Vec<u64>, u64, u64, String, Option<String>), FormatError> {
    let comp = file
        .component("engram")
        .ok_or_else(|| layout("engram companion container has no engram component"))?;
    if comp.architecture.as_deref() != Some(ENGRAM_ARCH)
        || comp.model_type.as_deref() != Some(ENGRAM_MODEL_TYPE)
    {
        return Err(layout(format!(
            "engram companion architecture is {:?}/{:?}, expected {ENGRAM_ARCH}/{ENGRAM_MODEL_TYPE}",
            comp.architecture, comp.model_type
        )));
    }
    let cfg = comp
        .config
        .as_ref()
        .ok_or_else(|| layout("engram companion component has no config"))?;
    let layers = json_u64_array(cfg.get("layers"))
        .ok_or_else(|| layout("engram companion config is missing an integer layers array"))?;
    let layer_rows = json_u64_array(cfg.get("layer_rows"))
        .ok_or_else(|| layout("engram companion config is missing an integer layer_rows array"))?;
    if layers.len() != layer_rows.len() || layers.is_empty() {
        return Err(layout(
            "engram companion layers and layer_rows must be non-empty arrays of the same length",
        ));
    }
    let rows = json_u64(cfg.get("rows"))
        .ok_or_else(|| layout("engram companion config is missing rows"))?;
    let row_width = json_u64(cfg.get("row_width"))
        .ok_or_else(|| layout("engram companion config is missing row_width"))?;
    let format = cfg
        .get("format")
        .and_then(|v| v.as_str())
        .ok_or_else(|| layout("engram companion config is missing format"))?
        .to_string();
    let sha = cfg
        .get("table_sha256")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    Ok((layers, layer_rows, rows, row_width, format, sha))
}

/// Validate a parsed companion container against the expected table contract.
pub fn validate_engram_container(
    path: &Path,
    file: &LegacyV3File,
    expected: &EngramExpectation,
) -> Result<EngramCompanionInfo, FormatError> {
    if file.component("text").is_some() {
        return Err(layout(format!(
            "{} is not a component-only Engram companion container (it has a text component)",
            path.display()
        )));
    }
    file.require_self_contained()?;
    let (layers, layer_rows, rows, row_width, format, sha) = parse_engram_config(file)?;
    if let Some(want) = &expected.layers {
        if &layers != want {
            return Err(layout(format!(
                "Engram companion layers {layers:?} do not match the text model's {want:?}"
            )));
        }
    }
    if let Some(want) = &expected.layer_rows {
        if &layer_rows != want {
            return Err(layout(format!(
                "Engram companion layer_rows {layer_rows:?} do not match the text model's {want:?}"
            )));
        }
    }
    if let Some(want) = expected.rows {
        if rows != want {
            return Err(layout(format!(
                "Engram companion rows {rows} do not match the text model's {want}"
            )));
        }
    }
    if let Some(want) = expected.row_width {
        if row_width != want {
            return Err(layout(format!(
                "Engram companion row_width {row_width} does not match the text model's {want}"
            )));
        }
    }
    if let Some(want) = &expected.format {
        if &format != want {
            return Err(layout(format!(
                "Engram companion format '{format}' does not match the text model's '{want}'"
            )));
        }
    }
    if row_width == 0 || rows == 0 || layers.is_empty() {
        return Err(layout(
            "Engram companion table has a zero row count, row width or no layers",
        ));
    }
    let sum: u64 = layer_rows
        .iter()
        .try_fold(0u64, |acc, &v| acc.checked_add(v))
        .ok_or_else(|| layout("Engram companion layer_rows overflow u64"))?;
    if sum != rows {
        return Err(layout(format!(
            "Engram companion layer_rows sum to {sum}, but rows is {rows}"
        )));
    }
    if format != ENGRAM_TABLE_FORMAT || row_width != ENGRAM_ROW_WIDTH {
        return Err(layout(format!(
            "Engram companion table format '{format}' / row_width {row_width} is not supported (expected {ENGRAM_TABLE_FORMAT} x {ENGRAM_ROW_WIDTH})"
        )));
    }
    let table_ty = legacy_format_to_ggml(&format).ok_or_else(|| {
        layout(format!(
            "Engram companion table format '{format}' has no GGML type"
        ))
    })?;
    if let Some(want) = &expected.table_sha256 {
        match &sha {
            Some(got) if got.eq_ignore_ascii_case(want) => {}
            Some(got) => {
                return Err(layout(format!(
                    "Engram companion table_sha256 {got} does not match the text model's {want}"
                )))
            }
            None => {
                return Err(layout(format!(
                    "Engram companion is missing table_sha256; the text model requires {want}"
                )))
            }
        }
    }

    let Some(binding) = file.binding("engram/table") else {
        return Err(layout(
            "Engram companion container is missing the 'engram/table' binding",
        ));
    };
    let resolved = file.resolve(binding)?;
    if !resolved.full_object {
        return Err(layout(
            "Engram companion 'engram/table' binding must reference the whole table object",
        ));
    }
    if resolved.ty != table_ty {
        return Err(layout(format!(
            "Engram companion 'engram/table' stores {}, expected {}",
            resolved.ty.name(),
            table_ty.name()
        )));
    }
    if resolved.shape.as_slice() != [rows, row_width] {
        return Err(layout(format!(
            "Engram companion 'engram/table' has shape {:?}, expected [{rows}, {row_width}]",
            resolved.shape
        )));
    }
    let expected_bytes = rows
        .checked_mul(row_width)
        .and_then(|n| loki_gguf::tensor_byte_len(table_ty, n).ok())
        .ok_or_else(|| layout("Engram companion table byte length overflows"))?;
    if resolved.byte_len != expected_bytes {
        return Err(layout(format!(
            "Engram companion 'engram/table' has {} bytes, expected {expected_bytes}",
            resolved.byte_len
        )));
    }

    // No other tensor bindings may hide in the companion container.
    for name in file.bindings().keys() {
        if name != "engram/table" {
            return Err(layout(format!(
                "Engram companion container has unexpected binding '{name}' (expected only 'engram/table')"
            )));
        }
    }

    let hot_profile = match file
        .component("engram")
        .and_then(|c| c.resources.get("hot_profile"))
    {
        Some(resource_id) => match file.object(resource_id) {
            Some(Object::Resource(obj)) => Some(parse_hot_profile(path, obj, rows)?),
            Some(_) => {
                return Err(layout(format!(
                    "Engram companion hot_profile resource '{resource_id}' is not a resource object"
                )))
            }
            None => {
                return Err(layout(format!(
                    "Engram companion hot_profile references missing object '{resource_id}'"
                )))
            }
        },
        None => None,
    };

    Ok(EngramCompanionInfo {
        path: path.to_path_buf(),
        layers,
        layer_rows,
        rows,
        row_width,
        table_ty,
        table_format: format,
        table_abs_offset: resolved.abs_offset,
        table_bytes: resolved.byte_len,
        table_sha256: sha,
        hot_profile,
    })
}

/// Open and validate a companion container at an explicit path.
pub fn validate_engram_at(
    path: &Path,
    expected: &EngramExpectation,
) -> Result<EngramCompanionInfo, FormatError> {
    let file = LegacyV3File::open(path)?;
    validate_engram_container(path, &file, expected)
}

/// Prefilter sibling names before opening headers: the file name must mention
/// "engram" (case-insensitive) or share the main container's leading name
/// prefix (e.g. `Model-` for `Model-Main.ninfer`).
pub fn is_companion_engram_name(main_name: &str, candidate_name: &str) -> bool {
    if candidate_name.to_ascii_lowercase().contains("engram") {
        return true;
    }
    let main_stem = Path::new(main_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(main_name);
    match main_stem.split_once('-') {
        Some((head, _)) if !head.is_empty() => candidate_name.starts_with(&format!("{head}-")),
        _ => false,
    }
}

/// Find and validate the Engram companion for a parsed text container.
///
/// * `explicit`: when set, the path is validated strictly and errors are
///   returned (never silently ignored).
/// * Otherwise sibling `.ninfer` files whose names look like an Engram table
///   are visited in sorted file-name order; every non-text container whose
///   Engram config matches the expectation and whose table validates is
///   collected, and exactly one valid match must exist. Zero matches returns
///   `Ok(None)`; more than one valid match is ambiguous and returns an error
///   naming the candidates (pass `--engram-table` to choose explicitly).
pub fn find_companion_engram(
    dir: &Path,
    main_path: &Path,
    file: &LegacyV3File,
    explicit: Option<&Path>,
) -> Result<Option<EngramCompanionInfo>, FormatError> {
    let expected = main_engram_expectation(file);
    let declared =
        file.component("engram").is_some() || expected.layers.is_some() || expected.rows.is_some();
    if let Some(path) = explicit {
        if !declared {
            return Err(layout(format!(
                "{} does not declare an Engram table; --engram-table cannot be attached",
                main_path.display()
            )));
        }
        return validate_engram_at(path, &expected).map(Some);
    }
    if !declared {
        return Ok(None);
    }
    let Some(own) = main_path.file_name() else {
        return Ok(None);
    };
    let Some(main_name) = own.to_str() else {
        return Ok(None);
    };
    let mut candidates: Vec<(String, PathBuf)> = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(None);
    };
    for item in entries.flatten() {
        let path = item.path();
        if !path.is_file() || path.file_name() == Some(own) {
            continue;
        }
        let is_ninfer = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ninfer"));
        if !is_ninfer {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !is_companion_engram_name(main_name, name) {
            continue;
        }
        candidates.push((name.to_string(), path));
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0));
    let mut valid: Vec<EngramCompanionInfo> = Vec::new();
    for (_, path) in candidates {
        let Ok(other) = LegacyV3File::open(&path) else {
            continue;
        };
        if other.component("text").is_some() || other.component("engram").is_none() {
            continue;
        }
        if !engram_config_matches(&other, &expected) {
            continue;
        }
        if let Ok(info) = validate_engram_container(&path, &other, &expected) {
            valid.push(info);
        }
    }
    match valid.len() {
        0 => Ok(None),
        1 => Ok(Some(valid.remove(0))),
        _ => {
            let names: Vec<String> = valid
                .iter()
                .map(|info| {
                    info.path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| info.path.display().to_string())
                })
                .collect();
            Err(layout(format!(
                "ambiguous Engram companion for {}: {} sibling containers match and validate ({}); remove the extra copies or pass --engram-table to choose explicitly",
                main_path.display(),
                names.len(),
                names.join(", ")
            )))
        }
    }
}

/// Resolve the companion Engram table for a main container path without
/// needing the already-parsed header (used by the engine to seed the hot-row
/// cache and by `loki info`).
pub fn resolve_engram_for_main(
    main_path: &Path,
    explicit: Option<&Path>,
) -> Result<Option<EngramCompanionInfo>, FormatError> {
    let file = LegacyV3File::open(main_path)?;
    let dir = main_path.parent().unwrap_or_else(|| Path::new("."));
    find_companion_engram(dir, main_path, &file, explicit)
}
