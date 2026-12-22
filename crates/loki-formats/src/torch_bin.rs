//! PyTorch zip checkpoint reader (`.bin` / `.pt` / `.pth`, single file,
//! indexed shards, or Hugging Face directory).
//!
//! Each shard is a ZIP archive containing `{prefix}data.pkl` (a restricted
//! pickle state dict), `{prefix}byteorder`, `{prefix}version` and
//! `{prefix}data/{storage_key}` raw storage payloads. Stored members are
//! referenced zero-copy inside the shard's mmap (payload CRC32 verified before
//! first use); deflated storage members are decompressed once into owned
//! backing buffers; non-contiguous tensor views are gathered into an owned
//! buffer (capped at 256 MiB per tensor). Both decompression and gathers are
//! charged against the remaining materialization budget BEFORE allocating and
//! rejected with `MaterializationRequired` when over budget. A metadata-only
//! open mode parses headers/pickle and computes descriptor metadata and the
//! bytes that loading would require without reading or decompressing storage
//! payloads (used by `loki inspect`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use loki_gguf::Backing;
use serde::Deserialize;

use crate::error::{io_at, FormatError};
use crate::pickle::{parse_state_dict, TorchStorageType};
use crate::safetensors::{validate_shard_name, SafeTensorInfo, MAX_RANK, MAX_TENSORS};
use crate::torch_zip::ZipArchive;
use crate::weights::{HfWeights, WeightShardRef};
use crate::ModelFormat;

/// Maximum bytes materialized for a single non-contiguous tensor view.
pub const MAX_GATHER_BYTES: u64 = 256 << 20;
/// Maximum accepted uncompressed size of `data.pkl` metadata (256 MiB).
pub const MAX_PICKLE_BYTES: u64 = 256 << 20;
/// Maximum accepted size of the tiny `version` / `byteorder` members.
const MAX_META_MEMBER_BYTES: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenMode {
    /// Decode/resolve payloads into real backings under the materialization
    /// budget.
    Materialize,
    /// Parse metadata only: do not decompress or gather payloads (no backing
    /// buffers are populated); required materialization bytes are still
    /// computed for inspection.
    MetadataOnly,
}

/// Cumulative materialization budget shared across all shards of a model.
struct MaterializeBudget {
    limit: u64,
    used: u64,
    enforce: bool,
}

impl MaterializeBudget {
    fn materialize(limit: u64) -> Self {
        Self {
            limit,
            used: 0,
            enforce: true,
        }
    }

    fn metadata_only() -> Self {
        Self {
            limit: u64::MAX,
            used: 0,
            enforce: false,
        }
    }

    /// Charge `bytes` BEFORE the corresponding decompression/gather
    /// allocation. In materialize mode this fails immediately when the
    /// cumulative total would exceed the budget.
    fn charge(&mut self, bytes: u64) -> Result<(), FormatError> {
        let needed = self
            .used
            .checked_add(bytes)
            .ok_or(FormatError::MaterializationRequired {
                needed: u64::MAX,
                budget: self.limit,
            })?;
        if self.enforce && needed > self.limit {
            return Err(FormatError::MaterializationRequired {
                needed,
                budget: self.limit,
            });
        }
        self.used = needed;
        Ok(())
    }
}

fn corrupt(name: &str, detail: impl Into<String>) -> FormatError {
    FormatError::CorruptTensor {
        name: name.to_string(),
        detail: detail.into(),
    }
}

fn prod(shape: &[u64], name: &str) -> Result<u64, FormatError> {
    let mut n: u64 = 1;
    for &d in shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| corrupt(name, format!("shape {shape:?} element count overflows u64")))?;
    }
    Ok(n)
}

fn is_contiguous(shape: &[u64], stride: &[u64], name: &str) -> Result<bool, FormatError> {
    let mut expected: u64 = 1;
    let mut contiguous = true;
    for i in (0..shape.len()).rev() {
        if shape[i] > 1 && stride[i] != expected {
            contiguous = false;
        }
        expected = expected
            .checked_mul(shape[i])
            .ok_or_else(|| corrupt(name, format!("shape {shape:?} element count overflows u64")))?;
    }
    Ok(contiguous)
}

/// One tensor row of a PyTorch shard file.
#[derive(Debug, Clone)]
pub struct TorchBinTensor {
    /// Index into the owning model's backing buffers.
    pub buffer: usize,
    pub info: SafeTensorInfo,
}

/// File-level summary for `loki inspect`.
#[derive(Debug, Clone)]
pub struct TorchShardFile {
    pub path: PathBuf,
    pub file_len: u64,
    pub tensor_count: usize,
    pub tensor_bytes: u64,
}

struct TorchBinFile {
    path: PathBuf,
    file_len: u64,
    buffers: Vec<Backing>,
    entries: Vec<TorchBinTensor>,
    index: HashMap<String, usize>,
    tensor_bytes: u64,
    decompressed_bytes: u64,
    gathered_bytes: u64,
    materialized_bytes: u64,
    warnings: Vec<String>,
}

#[derive(Debug, Clone)]
struct StorageBinding {
    storage_type: TorchStorageType,
    numel: u64,
    /// Local buffer index: 0 = archive mmap backing, k >= 1 = extra owned buffer.
    buffer: usize,
    /// Offset in the buffer.
    offset: u64,
    len: u64,
}

struct ExtraBuffers {
    vecs: Vec<Vec<u8>>,
}

impl ExtraBuffers {
    fn new() -> Self {
        Self { vecs: Vec::new() }
    }
}

fn resolve_storage(
    archive: &ZipArchive,
    prefix: &str,
    storage_ref: &crate::pickle::StorageRef,
    cache: &mut HashMap<String, StorageBinding>,
    extras: &mut ExtraBuffers,
    mode: OpenMode,
    budget: &mut MaterializeBudget,
    next_synthetic_buffer: &mut usize,
    decompressed_bytes: &mut u64,
    tensor_name: &str,
) -> Result<StorageBinding, FormatError> {
    if let Some(b) = cache.get(&storage_ref.key) {
        if b.storage_type != storage_ref.storage_type || b.numel != storage_ref.numel {
            return Err(corrupt(
                tensor_name,
                format!(
                    "storage key '{}' is referenced with inconsistent type or element count ({} x {} vs {} x {})",
                    storage_ref.key,
                    storage_ref.storage_type.class_name(),
                    storage_ref.numel,
                    b.storage_type.class_name(),
                    b.numel
                ),
            ));
        }
        return Ok(b.clone());
    }
    let key = &storage_ref.key;
    if key.is_empty()
        || key.len() > 1024
        || key.contains('/')
        || key.contains('\\')
        || key.contains('\0')
        || key == "."
        || key == ".."
    {
        return Err(corrupt(
            tensor_name,
            format!("invalid persistent storage key '{key}'"),
        ));
    }
    let member_name = format!("{prefix}data/{key}");
    let member_idx = archive.member_index(&member_name).ok_or_else(|| {
        corrupt(
            tensor_name,
            format!("storage member '{member_name}' is missing from the archive"),
        )
    })?;
    let member = archive
        .member(member_idx)
        .expect("member index validated by ZipArchive");
    let expected = storage_ref
        .numel
        .checked_mul(storage_ref.storage_type.elem_size())
        .ok_or_else(|| corrupt(tensor_name, "storage byte size overflows u64"))?;
    if member.uncomp_size != expected {
        return Err(corrupt(
            tensor_name,
            format!(
                "storage member '{}' has {} bytes but {} with {} elements needs {expected} bytes",
                member.name,
                member.uncomp_size,
                storage_ref.storage_type.class_name(),
                storage_ref.numel
            ),
        ));
    }
    let binding = if member.method == 0 {
        if mode == OpenMode::Materialize {
            // Verify the stored storage payload's CRC32 before exposing it as
            // a zero-copy slice (one pass per referenced storage).
            archive.verify_member(member_idx)?;
        }
        StorageBinding {
            storage_type: storage_ref.storage_type,
            numel: storage_ref.numel,
            buffer: 0,
            offset: member.data_start,
            len: expected,
        }
    } else {
        // Charge the decompression BEFORE allocating the owned buffer, so an
        // over-budget archive (e.g. budget 0) is rejected without touching
        // deflated storage bytes.
        budget.charge(expected)?;
        *decompressed_bytes =
            decompressed_bytes
                .checked_add(expected)
                .ok_or(FormatError::Limits {
                    what: "decompressed PyTorch storage bytes".into(),
                    limit: u64::MAX,
                })?;
        let buffer = match mode {
            OpenMode::Materialize => {
                let bytes = archive.read_member(member_idx)?;
                if bytes.len() as u64 != expected {
                    return Err(corrupt(
                        tensor_name,
                        format!(
                            "deflated storage member '{}' decompressed to {} bytes, expected {expected}",
                            member.name,
                            bytes.len()
                        ),
                    ));
                }
                extras.vecs.push(bytes);
                extras.vecs.len()
            }
            OpenMode::MetadataOnly => {
                // Synthetic buffer index matching the materialized numbering,
                // without decompressing or allocating the payload.
                let idx = *next_synthetic_buffer;
                *next_synthetic_buffer =
                    next_synthetic_buffer
                        .checked_add(1)
                        .ok_or(FormatError::Limits {
                            what: "synthetic buffer index".into(),
                            limit: usize::MAX as u64,
                        })?;
                idx
            }
        };
        StorageBinding {
            storage_type: storage_ref.storage_type,
            numel: storage_ref.numel,
            buffer,
            offset: 0,
            len: expected,
        }
    };
    cache.insert(storage_ref.key.clone(), binding.clone());
    Ok(binding)
}

#[derive(Debug, Deserialize)]
struct RawIndex {
    #[serde(default)]
    metadata: Option<RawIndexMetadata>,
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct RawIndexMetadata {
    #[serde(default)]
    total_size: Option<u64>,
}

/// Opened PyTorch zip checkpoint (single file, indexed shards, or HF dir).
pub struct TorchBinModel {
    dir: PathBuf,
    files: Vec<TorchShardFile>,
    buffers: Vec<Backing>,
    entries: Vec<TorchBinTensor>,
    locations: HashMap<String, usize>,
    index_path: Option<PathBuf>,
    single_file: bool,
    /// True for a metadata-only view (`open_metadata` / `inspect`): payload
    /// buffers are not populated and `extra_materialized_bytes` reports the
    /// bytes that loading would need to materialize.
    metadata_only: bool,
    total_tensor_bytes: u64,
    decompressed_bytes: u64,
    gathered_bytes: u64,
    materialized_bytes: u64,
    warnings: Vec<String>,
}

impl std::fmt::Debug for TorchBinModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TorchBinModel")
            .field("dir", &self.dir)
            .field("files", &self.files.len())
            .field("buffers", &self.buffers.len())
            .field("tensors", &self.entries.len())
            .field("single_file", &self.single_file)
            .finish()
    }
}

impl TorchBinModel {
    /// Open a standalone `.bin`/`.pt`/`.pth` file or a Hugging Face model
    /// directory containing PyTorch weights with the RAM-aware default
    /// materialization budget (`min(2 GiB, RAM/4)`).
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        Self::open_with_budget(path, crate::memory::default_materialize_bytes(false))
    }

    /// Open a PyTorch checkpoint under an explicit materialization budget.
    /// Deflated storage decompression and non-contiguous tensor gathers are
    /// charged against `max_materialize_bytes` before each allocation and
    /// fail with `MaterializationRequired` as soon as the cumulative total
    /// would exceed the budget (leaving no partially allocated extras).
    pub fn open_with_budget(path: &Path, max_materialize_bytes: u64) -> Result<Self, FormatError> {
        Self::open_with_mode(path, OpenMode::Materialize, max_materialize_bytes)
    }

    /// Open a metadata-only view for header-only inspection: parses ZIP
    /// headers and the state-dict pickle, resolves tensor metadata and
    /// computes required decompression/gather bytes, but never decompresses or
    /// gathers storage payloads and allocates no payload buffers.
    pub fn open_metadata(path: &Path) -> Result<Self, FormatError> {
        Self::open_with_mode(path, OpenMode::MetadataOnly, u64::MAX)
    }

    fn open_with_mode(
        path: &Path,
        mode: OpenMode,
        max_materialize_bytes: u64,
    ) -> Result<Self, FormatError> {
        let metadata = std::fs::metadata(path).map_err(|e| io_at(path, e))?;
        let mut budget = match mode {
            OpenMode::Materialize => MaterializeBudget::materialize(max_materialize_bytes),
            OpenMode::MetadataOnly => MaterializeBudget::metadata_only(),
        };
        let mut model = if metadata.is_dir() {
            Self::open_dir(path, mode, &mut budget)?
        } else {
            Self::open_single(path, true, mode, &mut budget)?
        };
        model.metadata_only = mode == OpenMode::MetadataOnly;
        if model.metadata_only {
            if model.decompressed_bytes > 0 {
                model.warnings.push(format!(
                    "metadata-only inspection: {} bytes of deflated PyTorch storage require decompression to load",
                    model.decompressed_bytes
                ));
            }
            if model.gathered_bytes > 0 {
                model.warnings.push(format!(
                    "metadata-only inspection: {} bytes of non-contiguous PyTorch tensor views require gathering to load",
                    model.gathered_bytes
                ));
            }
        }
        Ok(model)
    }

    fn empty(dir: PathBuf) -> Self {
        Self {
            dir,
            files: Vec::new(),
            buffers: Vec::new(),
            entries: Vec::new(),
            locations: HashMap::new(),
            index_path: None,
            single_file: false,
            metadata_only: false,
            total_tensor_bytes: 0,
            decompressed_bytes: 0,
            gathered_bytes: 0,
            materialized_bytes: 0,
            warnings: Vec::new(),
        }
    }

    fn append_file(&mut self, file: TorchBinFile) -> Result<(), FormatError> {
        let base = self.buffers.len();
        let tensor_count = file.entries.len();
        for mut e in file.entries {
            e.buffer = e
                .buffer
                .checked_add(base)
                .ok_or_else(|| FormatError::Limits {
                    what: "backing buffer index".into(),
                    limit: u32::MAX as u64,
                })?;
            let name = e.info.name.clone();
            let idx = self.entries.len();
            if self.locations.insert(name.clone(), idx).is_some() {
                return Err(FormatError::CorruptTensor {
                    name,
                    detail: "duplicate tensor name across shards".into(),
                });
            }
            self.entries.push(e);
        }
        self.buffers.extend(file.buffers);
        self.files.push(TorchShardFile {
            path: file.path,
            file_len: file.file_len,
            tensor_count,
            tensor_bytes: file.tensor_bytes,
        });
        self.total_tensor_bytes = self
            .total_tensor_bytes
            .checked_add(file.tensor_bytes)
            .ok_or_else(|| FormatError::Limits {
                what: "total tensor bytes".into(),
                limit: u64::MAX,
            })?;
        self.materialized_bytes = self
            .materialized_bytes
            .checked_add(file.materialized_bytes)
            .ok_or_else(|| FormatError::Limits {
                what: "materialized byte count".into(),
                limit: u64::MAX,
            })?;
        self.decompressed_bytes = self
            .decompressed_bytes
            .checked_add(file.decompressed_bytes)
            .ok_or_else(|| FormatError::Limits {
                what: "decompressed byte count".into(),
                limit: u64::MAX,
            })?;
        self.gathered_bytes = self
            .gathered_bytes
            .checked_add(file.gathered_bytes)
            .ok_or_else(|| FormatError::Limits {
                what: "gathered byte count".into(),
                limit: u64::MAX,
            })?;
        self.warnings.extend(file.warnings);
        Ok(())
    }

    fn open_single(
        path: &Path,
        single_file: bool,
        mode: OpenMode,
        budget: &mut MaterializeBudget,
    ) -> Result<Self, FormatError> {
        let file = open_torch_file(path, mode, budget)?;
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let mut model = Self::empty(dir);
        model.single_file = single_file;
        model.append_file(file)?;
        Ok(model)
    }

    fn open_dir(
        dir: &Path,
        mode: OpenMode,
        budget: &mut MaterializeBudget,
    ) -> Result<Self, FormatError> {
        let index = dir.join("pytorch_model.bin.index.json");
        if index.is_file() {
            return Self::open_indexed(dir, index, mode, budget);
        }
        let model_file = dir.join("pytorch_model.bin");
        if model_file.is_file() {
            return Self::open_single(&model_file, false, mode, budget);
        }
        let mut candidates = Vec::new();
        for entry in std::fs::read_dir(dir).map_err(|e| io_at(dir, e))? {
            let entry = entry.map_err(|e| io_at(dir, e))?;
            let path = entry.path();
            if path.is_file()
                && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("bin")
                        || e.eq_ignore_ascii_case("pt")
                        || e.eq_ignore_ascii_case("pth")
                })
            {
                candidates.push(path);
            }
        }
        candidates.sort();
        match candidates.len() {
            0 => Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "no PyTorch weights in {} (expected pytorch_model.bin, a single *.bin/*.pt/*.pth file, or pytorch_model.bin.index.json)",
                    dir.display()
                ),
                hint: Some(
                    "SafeTensors weights (model.safetensors) are preferred when present".into(),
                ),
            }),
            1 => Self::open_single(&candidates[0], false, mode, budget),
            _ => Err(FormatError::InvalidIndex {
                path: dir.to_path_buf(),
                detail: format!(
                    "multiple PyTorch weight files without pytorch_model.bin or pytorch_model.bin.index.json: {}",
                    candidates
                        .iter()
                        .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }),
        }
    }

    fn open_indexed(
        dir: &Path,
        index_path: PathBuf,
        mode: OpenMode,
        budget: &mut MaterializeBudget,
    ) -> Result<Self, FormatError> {
        let index_err = |detail: String| FormatError::InvalidIndex {
            path: index_path.clone(),
            detail,
        };
        let bytes = std::fs::read(&index_path).map_err(|e| io_at(&index_path, e))?;
        let raw: RawIndex = serde_json::from_slice(&bytes)
            .map_err(|e| index_err(format!("malformed JSON index: {e}")))?;
        if raw.weight_map.is_empty() {
            return Err(index_err("weight_map is empty".into()));
        }
        if raw.weight_map.len() > MAX_TENSORS {
            return Err(FormatError::Limits {
                what: format!("weight_map entries in {}", index_path.display()),
                limit: MAX_TENSORS as u64,
            });
        }
        let mut per_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (tensor, shard) in &raw.weight_map {
            if shard.is_empty() {
                return Err(index_err(format!(
                    "tensor '{tensor}' maps to an empty shard name"
                )));
            }
            per_shard
                .entry(shard.clone())
                .or_default()
                .push(tensor.clone());
        }
        let canon_dir = std::fs::canonicalize(dir).map_err(|e| io_at(dir, e))?;
        let mut model = Self::empty(dir.to_path_buf());
        let mut total_tensor_bytes: u64 = 0;
        for (shard_name, expected_names) in &per_shard {
            let rel = validate_shard_name(shard_name).map_err(|detail| FormatError::Shard {
                file: dir.join(shard_name),
                detail,
            })?;
            let resolved = dir.join(&rel);
            let canon = std::fs::canonicalize(&resolved).map_err(|e| FormatError::Shard {
                file: resolved.clone(),
                detail: format!("failed to open shard: {e}"),
            })?;
            if !canon.starts_with(&canon_dir) {
                return Err(FormatError::Shard {
                    file: resolved,
                    detail: "resolved shard path escapes the model directory".into(),
                });
            }
            let file = match open_torch_file(&resolved, mode, budget) {
                Ok(f) => f,
                Err(FormatError::Io(e)) => {
                    return Err(FormatError::Shard {
                        file: resolved,
                        detail: format!("failed to read shard: {e}"),
                    })
                }
                Err(other) => return Err(other),
            };
            let expected_set: BTreeSet<&str> = expected_names.iter().map(String::as_str).collect();
            for name in &expected_set {
                if !file.index.contains_key(*name) {
                    return Err(FormatError::Shard {
                        file: resolved,
                        detail: format!(
                            "tensor '{name}' is listed in the index but missing from the shard"
                        ),
                    });
                }
            }
            for e in &file.entries {
                if !expected_set.contains(e.info.name.as_str()) {
                    return Err(FormatError::Shard {
                        file: resolved,
                        detail: format!(
                            "tensor '{}' is present in the shard but not listed in the index",
                            e.info.name
                        ),
                    });
                }
            }
            total_tensor_bytes = total_tensor_bytes
                .checked_add(file.tensor_bytes)
                .ok_or_else(|| index_err("total tensor bytes overflow u64".into()))?;
            model.append_file(file)?;
        }
        if let Some(total) = raw.metadata.as_ref().and_then(|m| m.total_size) {
            if total != total_tensor_bytes {
                return Err(index_err(format!(
                    "metadata.total_size {total} does not match the sum of shard tensor bytes {total_tensor_bytes}"
                )));
            }
        }
        model.index_path = Some(index_path);
        model.single_file = false;
        Ok(model)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn index_path(&self) -> Option<&Path> {
        self.index_path.as_deref()
    }

    pub fn is_single_file(&self) -> bool {
        self.single_file
    }

    pub fn files(&self) -> &[TorchShardFile] {
        &self.files
    }

    pub fn entries(&self) -> &[TorchBinTensor] {
        &self.entries
    }

    pub fn tensor_count(&self) -> usize {
        self.entries.len()
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.total_tensor_bytes
    }

    pub fn total_file_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.file_len).sum()
    }

    pub fn materialized_bytes(&self) -> u64 {
        self.materialized_bytes
    }

    pub fn decompressed_bytes(&self) -> u64 {
        self.decompressed_bytes
    }

    pub fn gathered_bytes(&self) -> u64 {
        self.gathered_bytes
    }

    pub fn is_metadata_only(&self) -> bool {
        self.metadata_only
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub fn tensor(&self, name: &str) -> Option<(usize, &SafeTensorInfo)> {
        let &idx = self.locations.get(name)?;
        let e = &self.entries[idx];
        Some((e.buffer, &e.info))
    }

    /// Zero-copy bytes of a contiguous tensor (for tests/diagnostics).
    pub fn bytes_of(&self, name: &str) -> Result<&[u8], FormatError> {
        if self.metadata_only {
            return Err(corrupt(
                name,
                "metadata-only view has no payload buffers; open the model to read tensor bytes",
            ));
        }
        let &idx = self
            .locations
            .get(name)
            .ok_or_else(|| FormatError::MissingTensor(name.to_string()))?;
        let e = &self.entries[idx];
        let backing = self
            .buffers
            .get(e.buffer)
            .ok_or_else(|| corrupt(name, "internal buffer index out of range"))?;
        let start = usize::try_from(e.info.data_offsets.0)
            .map_err(|_| corrupt(name, "tensor offset does not fit in memory"))?;
        let end = usize::try_from(e.info.data_offsets.1)
            .map_err(|_| corrupt(name, "tensor end offset does not fit in memory"))?;
        backing
            .as_slice()
            .get(start..end)
            .ok_or_else(|| corrupt(name, "tensor range is outside its backing buffer"))
    }
}

impl HfWeights for TorchBinModel {
    fn format(&self) -> ModelFormat {
        ModelFormat::TorchBin
    }

    fn dir(&self) -> &Path {
        &self.dir
    }

    fn tensor_count(&self) -> usize {
        self.entries.len()
    }

    fn tensors(&self) -> Vec<(usize, &SafeTensorInfo)> {
        self.entries.iter().map(|e| (e.buffer, &e.info)).collect()
    }

    fn abs_range(&self, buffer: usize, info: &SafeTensorInfo) -> Result<(u64, u64), FormatError> {
        let (start, end) = info.data_offsets;
        if self.metadata_only {
            // Metadata-only descriptors use synthetic buffer ids for deflated
            // and gathered tensors; validate the declared range shape only.
            if start > end || end.saturating_sub(start) != info.byte_len {
                return Err(corrupt(
                    &info.name,
                    format!(
                        "metadata tensor range [{start}, {end}) does not match byte length {}",
                        info.byte_len
                    ),
                ));
            }
            return Ok((start, end));
        }
        let len = self
            .buffers
            .get(buffer)
            .ok_or_else(|| corrupt(&info.name, "internal buffer index out of range"))?
            .len() as u64;
        if start > end || end > len {
            return Err(corrupt(
                &info.name,
                format!(
                    "tensor range [{start}, {end}) is outside its backing buffer ({len} bytes)"
                ),
            ));
        }
        Ok((start, end))
    }

    fn shards(&self) -> Vec<WeightShardRef<'_>> {
        self.files
            .iter()
            .map(|f| WeightShardRef {
                path: &f.path,
                file_len: f.file_len,
                tensor_bytes: f.tensor_bytes,
                tensors: f.tensor_count,
            })
            .collect()
    }

    fn index_path(&self) -> Option<&Path> {
        self.index_path.as_deref()
    }

    fn warnings(&self) -> &[String] {
        &self.warnings
    }

    fn extra_materialized_bytes(&self) -> u64 {
        self.materialized_bytes
    }

    fn is_metadata_only(&self) -> bool {
        self.metadata_only
    }

    fn into_backings(self: Box<Self>) -> (Vec<Backing>, u64, Vec<String>, u64) {
        let source_bytes = self.files.iter().map(|f| f.file_len).sum();
        (
            self.buffers,
            source_bytes,
            self.warnings,
            self.materialized_bytes,
        )
    }
}

// ---------------------------------------------------------------------------
// Shard opening
// ---------------------------------------------------------------------------

fn open_torch_file(
    path: &Path,
    mode: OpenMode,
    budget: &mut MaterializeBudget,
) -> Result<TorchBinFile, FormatError> {
    // Give non-zip (legacy pickle) checkpoints an actionable message before
    // the ZIP parser reports a generic EOCD error.
    let mut magic = [0u8; 4];
    let n = File::open(path)
        .and_then(|mut f| f.read(&mut magic))
        .map_err(|e| io_at(path, e))?;
    if n < 4 || (&magic[..4] != b"PK\x03\x04" && &magic[..4] != b"PK\x05\x06") {
        return Err(FormatError::Zip {
            member: "<archive>".into(),
            detail: format!(
                "{} is not a ZIP archive (legacy non-zip PyTorch pickle checkpoint?); re-save with torch>=1.6 zip serialization",
                path.display()
            ),
        });
    }
    let archive = match mode {
        OpenMode::Materialize => ZipArchive::open(path)?,
        OpenMode::MetadataOnly => ZipArchive::open_metadata(path)?,
    };
    let file_len = archive.file_len();

    let mut pkl_matches: Vec<(usize, String)> = Vec::new();
    for (idx, m) in archive.members().iter().enumerate() {
        if m.name == "data.pkl" || m.name.ends_with("/data.pkl") {
            let prefix = m.name[..m.name.len() - "data.pkl".len()].to_string();
            pkl_matches.push((idx, prefix));
        }
    }
    if pkl_matches.is_empty() {
        return Err(FormatError::Zip {
            member: "<archive>".into(),
            detail: format!(
                "no data.pkl member found in {} (not a torch>=1.6 zip checkpoint; legacy pickle checkpoints must be re-saved with torch>=1.6 zip serialization)",
                path.display()
            ),
        });
    }
    if pkl_matches.len() > 1 {
        return Err(FormatError::Zip {
            member: "<archive>".into(),
            detail: "multiple data.pkl members found in archive".into(),
        });
    }
    let (pkl_idx, prefix) = pkl_matches.pop().unwrap();

    for m in archive.members() {
        let rest = m.name.strip_prefix(&prefix).unwrap_or(&m.name);
        if rest == "code" || rest.starts_with("code/") || m.name.contains("/code/") {
            return Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "scripted/traced PyTorch archive member '{}' (code/) cannot be loaded",
                    m.name
                ),
                hint: Some(
                    "save the model state_dict (OrderedDict of tensors) with torch.save instead of a TorchScript archive"
                        .into(),
                ),
            });
        }
    }

    let version_member = format!("{prefix}version");
    let Some(version_idx) = archive.member_index(&version_member) else {
        return Err(FormatError::Zip {
            member: "<archive>".into(),
            detail: format!(
                "missing '{version_member}' member (legacy non-zip PyTorch checkpoint?); re-save with torch>=1.6 zip serialization"
            ),
        });
    };
    if let Some(m) = archive.member(version_idx) {
        if m.uncomp_size > MAX_META_MEMBER_BYTES {
            return Err(FormatError::Limits {
                what: format!("'{version_member}' member size"),
                limit: MAX_META_MEMBER_BYTES,
            });
        }
    }
    let version_bytes = archive.read_member(version_idx)?;
    let version_str = std::str::from_utf8(&version_bytes)
        .map_err(|_| FormatError::Zip {
            member: version_member.clone(),
            detail: "version member is not valid UTF-8".into(),
        })?
        .trim();
    let version: u32 = version_str.parse().map_err(|_| FormatError::Zip {
        member: version_member.clone(),
        detail: format!("unrecognized version member '{version_str}'"),
    })?;
    if !(1..=3).contains(&version) {
        return Err(FormatError::Zip {
            member: version_member,
            detail: format!(
                "unsupported PyTorch zip serialization version {version} (expected 1-3)"
            ),
        });
    }

    let byteorder_member = format!("{prefix}byteorder");
    if let Some(bo_idx) = archive.member_index(&byteorder_member) {
        if let Some(m) = archive.member(bo_idx) {
            if m.uncomp_size > MAX_META_MEMBER_BYTES {
                return Err(FormatError::Limits {
                    what: format!("'{byteorder_member}' member size"),
                    limit: MAX_META_MEMBER_BYTES,
                });
            }
        }
        let bytes = archive.read_member(bo_idx)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| FormatError::Zip {
                member: byteorder_member.clone(),
                detail: "byteorder member is not valid UTF-8".into(),
            })?
            .trim();
        if text == "big" {
            return Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "big-endian PyTorch checkpoint {} is not supported",
                    path.display()
                ),
                hint: Some(
                    "re-save the checkpoint from tensors stored in little-endian byte order".into(),
                ),
            });
        }
        if !text.is_empty() && text != "little" {
            return Err(FormatError::Zip {
                member: byteorder_member,
                detail: format!("unrecognized byteorder '{text}'"),
            });
        }
    }

    let pkl_size = archive.member(pkl_idx).map(|m| m.uncomp_size).unwrap_or(0);
    if pkl_size > MAX_PICKLE_BYTES {
        return Err(FormatError::Limits {
            what: format!("data.pkl size in {}", path.display()),
            limit: MAX_PICKLE_BYTES,
        });
    }
    let pkl_bytes = archive.read_member(pkl_idx)?;
    let parsed = parse_state_dict(&pkl_bytes)?;
    if parsed.entries.len() > MAX_TENSORS {
        return Err(FormatError::Limits {
            what: format!("tensor count in {}", path.display()),
            limit: MAX_TENSORS as u64,
        });
    }

    let mut extras = ExtraBuffers::new();
    let mut storage_cache: HashMap<String, StorageBinding> = HashMap::new();
    let mut entries: Vec<TorchBinTensor> = Vec::with_capacity(parsed.entries.len());
    let mut index: HashMap<String, usize> = HashMap::with_capacity(parsed.entries.len());
    let mut tensor_bytes: u64 = 0;
    let mut decompressed_bytes: u64 = 0;
    let mut gathered_bytes: u64 = 0;
    let mut next_synthetic_buffer: usize = 1;

    for (name, t) in &parsed.entries {
        if index.contains_key(name) {
            return Err(FormatError::Pickle {
                offset: 0,
                detail: format!("duplicate state dict tensor name '{name}'"),
            });
        }
        let binding = resolve_storage(
            &archive,
            &prefix,
            &t.storage,
            &mut storage_cache,
            &mut extras,
            mode,
            budget,
            &mut next_synthetic_buffer,
            &mut decompressed_bytes,
            name,
        )?;
        let dtype = t.dtype;
        if dtype.size() != binding.storage_type.elem_size() {
            return Err(FormatError::Pickle {
                offset: 0,
                detail: format!(
                    "tensor '{name}' dtype {} ({}) is inconsistent with {} storage",
                    dtype.name(),
                    dtype.size(),
                    binding.storage_type.class_name()
                ),
            });
        }
        let esize = dtype.size();
        let mut shape: Vec<u64> = Vec::with_capacity(t.shape.len());
        for &d in &t.shape {
            if d < 0 {
                return Err(corrupt(
                    name,
                    format!("negative dimension {d} in {:?}", t.shape),
                ));
            }
            if d == 0 {
                return Err(corrupt(
                    name,
                    format!(
                        "zero-sized shape {:?} cannot be represented in a GGUF view",
                        t.shape
                    ),
                ));
            }
            shape.push(d as u64);
        }
        if shape.len() > MAX_RANK {
            return Err(FormatError::Limits {
                what: format!("rank of tensor '{name}' (max {MAX_RANK})"),
                limit: MAX_RANK as u64,
            });
        }
        if shape.len() != t.stride.len() {
            return Err(corrupt(
                name,
                format!(
                    "size rank {} differs from stride rank {}",
                    shape.len(),
                    t.stride.len()
                ),
            ));
        }
        let mut stride: Vec<u64> = Vec::with_capacity(t.stride.len());
        for &s in &t.stride {
            if s < 0 {
                return Err(FormatError::UnsupportedLayout {
                    detail: format!("tensor '{name}' has a negative stride {s}"),
                });
            }
            stride.push(s as u64);
        }
        let numel = prod(&shape, name)?;
        let byte_len = numel.checked_mul(esize).ok_or_else(|| {
            corrupt(
                name,
                format!("shape {shape:?} of {} overflows byte size", dtype.name()),
            )
        })?;
        if t.storage_offset < 0 {
            return Err(corrupt(name, "negative storage offset"));
        }
        let storage_offset = t.storage_offset as u64;
        let contiguous = is_contiguous(&shape, &stride, name)?;
        let (buffer, data_offsets) = if contiguous {
            let end_elem = storage_offset
                .checked_add(numel)
                .ok_or_else(|| corrupt(name, "tensor element range overflows u64"))?;
            if end_elem > binding.numel {
                return Err(corrupt(
                    name,
                    format!(
                        "tensor needs elements [{storage_offset}, {end_elem}) but storage '{}' has {} elements",
                        t.storage.key, binding.numel
                    ),
                ));
            }
            let rel = storage_offset
                .checked_mul(esize)
                .ok_or_else(|| corrupt(name, "tensor byte offset overflows u64"))?;
            let start = binding
                .offset
                .checked_add(rel)
                .ok_or_else(|| corrupt(name, "tensor absolute offset overflows u64"))?;
            let end = start
                .checked_add(byte_len)
                .ok_or_else(|| corrupt(name, "tensor absolute end overflows u64"))?;
            // Bounds check against the resolved backing buffer (or the
            // synthetic storage length in metadata-only mode).
            let buf_len = if binding.buffer == 0 {
                archive.file_len()
            } else if mode == OpenMode::MetadataOnly {
                binding.len
            } else {
                extras
                    .vecs
                    .get(binding.buffer - 1)
                    .map(|v| v.len() as u64)
                    .unwrap_or(0)
            };
            if start > end || end > buf_len {
                return Err(corrupt(
                    name,
                    format!("tensor range [{start}, {end}) is outside its backing buffer ({buf_len} bytes)"),
                ));
            }
            (binding.buffer, (start, end))
        } else {
            // Compute the storage span touched by this strided view.
            let mut span: u64 = storage_offset;
            for (&d, &s) in shape.iter().zip(stride.iter()) {
                let reach = (d - 1)
                    .checked_mul(s)
                    .ok_or_else(|| corrupt(name, "strided tensor span overflows u64"))?;
                span = span
                    .checked_add(reach)
                    .ok_or_else(|| corrupt(name, "strided tensor span overflows u64"))?;
            }
            if span >= binding.numel {
                return Err(corrupt(
                    name,
                    format!(
                        "strided tensor reaches element {span} but storage '{}' has {} elements",
                        t.storage.key, binding.numel
                    ),
                ));
            }
            if byte_len > MAX_GATHER_BYTES {
                return Err(FormatError::UnsupportedLayout {
                    detail: format!(
                        "non-contiguous tensor '{name}' would require gathering {byte_len} bytes (limit {MAX_GATHER_BYTES} bytes)"
                    ),
                });
            }
            // Charge BEFORE gathering/allocating. Metadata-only mode computes
            // the required bytes and a synthetic buffer id without gathering.
            budget.charge(byte_len)?;
            gathered_bytes =
                gathered_bytes
                    .checked_add(byte_len)
                    .ok_or_else(|| FormatError::Limits {
                        what: "gathered PyTorch tensor bytes".into(),
                        limit: u64::MAX,
                    })?;
            if mode == OpenMode::MetadataOnly {
                let idx = next_synthetic_buffer;
                next_synthetic_buffer =
                    next_synthetic_buffer
                        .checked_add(1)
                        .ok_or(FormatError::Limits {
                            what: "synthetic buffer index".into(),
                            limit: usize::MAX as u64,
                        })?;
                (idx, (0, byte_len))
            } else {
                let src = {
                    // Resolve the storage slice inside either the archive mmap
                    // or an extra owned buffer.
                    let start = usize::try_from(binding.offset)
                        .map_err(|_| corrupt(name, "storage offset too large"))?;
                    let len = usize::try_from(binding.len)
                        .map_err(|_| corrupt(name, "storage size too large"))?;
                    let end = start
                        .checked_add(len)
                        .ok_or_else(|| corrupt(name, "storage range overflow"))?;
                    let buf: &[u8] = if binding.buffer == 0 {
                        archive
                            .backing_range(binding.offset, binding.offset + binding.len)
                            .ok_or_else(|| {
                                corrupt(name, "storage range is outside the archive backing")
                            })?
                    } else {
                        extras
                            .vecs
                            .get(binding.buffer - 1)
                            .and_then(|v| v.get(start..end))
                            .ok_or_else(|| {
                                corrupt(name, "storage range is outside its backing buffer")
                            })?
                    };
                    buf
                };
                let esize_usize = esize as usize;
                let byte_len_usize = usize::try_from(byte_len)
                    .map_err(|_| corrupt(name, "gather size does not fit in memory"))?;
                let mut gathered = Vec::with_capacity(byte_len_usize.min(64 << 20));
                for linear in 0..numel {
                    let mut rem = linear;
                    let mut elem_idx = storage_offset;
                    for i in (0..shape.len()).rev() {
                        let coord = rem % shape[i];
                        rem /= shape[i];
                        elem_idx += coord * stride[i];
                    }
                    let start = usize::try_from(elem_idx)
                        .ok()
                        .and_then(|v| v.checked_mul(esize_usize))
                        .ok_or_else(|| corrupt(name, "gathered element offset overflow"))?;
                    let end = start
                        .checked_add(esize_usize)
                        .ok_or_else(|| corrupt(name, "gathered element end overflow"))?;
                    let elem = src.get(start..end).ok_or_else(|| {
                        corrupt(name, "gathered element lies outside the storage member")
                    })?;
                    gathered.extend_from_slice(elem);
                }
                if gathered.len() as u64 != byte_len {
                    return Err(corrupt(name, "gathered byte length mismatch"));
                }
                extras.vecs.push(gathered);
                (extras.vecs.len(), (0, byte_len))
            }
        };
        let idx = entries.len();
        index.insert(name.clone(), idx);
        tensor_bytes = tensor_bytes
            .checked_add(byte_len)
            .ok_or_else(|| FormatError::Limits {
                what: "total tensor bytes".into(),
                limit: u64::MAX,
            })?;
        entries.push(TorchBinTensor {
            buffer,
            info: SafeTensorInfo {
                name: name.clone(),
                dtype,
                shape,
                data_offsets,
                numel,
                byte_len,
                ggml_ty: dtype.to_ggml(),
            },
        });
    }

    let archive_backing = archive.into_backing();
    let mut buffers = if mode == OpenMode::Materialize {
        Vec::with_capacity(1 + extras.vecs.len())
    } else {
        Vec::new()
    };
    if mode == OpenMode::Materialize {
        buffers.push(archive_backing);
        for v in extras.vecs {
            buffers.push(Backing::from_vec(v));
        }
    }
    let materialized_bytes = decompressed_bytes
        .checked_add(gathered_bytes)
        .ok_or_else(|| FormatError::Limits {
            what: "materialized byte count".into(),
            limit: u64::MAX,
        })?;
    Ok(TorchBinFile {
        path: path.to_path_buf(),
        file_len,
        buffers,
        entries,
        index,
        tensor_bytes,
        decompressed_bytes,
        gathered_bytes,
        materialized_bytes,
        warnings: parsed.warnings,
    })
}
