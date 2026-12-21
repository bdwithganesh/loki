//! SafeTensors reader (single file, indexed shards, Hugging Face directories).
//!
//! Validation is strict: header bounds and JSON structure, dtype/rank/shape
//! overflow, per-tensor byte sizes, 64-bit offsets, duplicate tensor names,
//! and full tiling of the data section with no overlaps or gaps. The file is
//! mmap-backed and tensor bytes are borrowed zero-copy.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::path::{Component, Path, PathBuf};

use loki_gguf::{Backing, GgmlType, GgufError};
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::error::{io_at, FormatError};

/// Maximum accepted SafeTensors JSON header size (100 MiB).
pub const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;
/// Maximum tensor count accepted in a single SafeTensors file.
pub const MAX_TENSORS: usize = 1_000_000;
/// Maximum tensor rank representable in a GGUF view.
pub const MAX_RANK: usize = 8;

/// Dtypes appearing in SafeTensors headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SafeDType {
    Bool,
    U8,
    I8,
    F8E5M2,
    F8E4M3,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    F64,
    I64,
    U64,
    C64,
}

impl SafeDType {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "BOOL" => SafeDType::Bool,
            "U8" => SafeDType::U8,
            "I8" => SafeDType::I8,
            "F8_E5M2" => SafeDType::F8E5M2,
            "F8_E4M3" => SafeDType::F8E4M3,
            "I16" => SafeDType::I16,
            "U16" => SafeDType::U16,
            "F16" => SafeDType::F16,
            "BF16" => SafeDType::BF16,
            "I32" => SafeDType::I32,
            "U32" => SafeDType::U32,
            "F32" => SafeDType::F32,
            "F64" => SafeDType::F64,
            "I64" => SafeDType::I64,
            "U64" => SafeDType::U64,
            "C64" => SafeDType::C64,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            SafeDType::Bool => "BOOL",
            SafeDType::U8 => "U8",
            SafeDType::I8 => "I8",
            SafeDType::F8E5M2 => "F8_E5M2",
            SafeDType::F8E4M3 => "F8_E4M3",
            SafeDType::I16 => "I16",
            SafeDType::U16 => "U16",
            SafeDType::F16 => "F16",
            SafeDType::BF16 => "BF16",
            SafeDType::I32 => "I32",
            SafeDType::U32 => "U32",
            SafeDType::F32 => "F32",
            SafeDType::F64 => "F64",
            SafeDType::I64 => "I64",
            SafeDType::U64 => "U64",
            SafeDType::C64 => "C64",
        }
    }

    pub fn size(self) -> u64 {
        match self {
            SafeDType::Bool
            | SafeDType::U8
            | SafeDType::I8
            | SafeDType::F8E5M2
            | SafeDType::F8E4M3 => 1,
            SafeDType::I16 | SafeDType::U16 | SafeDType::F16 | SafeDType::BF16 => 2,
            SafeDType::I32 | SafeDType::U32 | SafeDType::F32 => 4,
            SafeDType::F64 | SafeDType::I64 | SafeDType::U64 | SafeDType::C64 => 8,
        }
    }

    /// GGML element type used for zero-copy virtual GGUF views. Integer/float
    /// types map 1:1; packed float8/unsigned/bool/complex dtypes are rejected.
    pub fn to_ggml(self) -> Option<GgmlType> {
        Some(match self {
            SafeDType::F64 => GgmlType::F64,
            SafeDType::F32 => GgmlType::F32,
            SafeDType::F16 => GgmlType::F16,
            SafeDType::BF16 => GgmlType::BF16,
            SafeDType::I64 => GgmlType::I64,
            SafeDType::I32 => GgmlType::I32,
            SafeDType::I16 => GgmlType::I16,
            SafeDType::I8 => GgmlType::I8,
            SafeDType::Bool
            | SafeDType::U8
            | SafeDType::F8E5M2
            | SafeDType::F8E4M3
            | SafeDType::U16
            | SafeDType::U32
            | SafeDType::U64
            | SafeDType::C64 => return None,
        })
    }
}

impl fmt::Display for SafeDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Convert a SafeTensors dtype to a GGML type, rejecting unsupported dtypes
/// with the tensor name.
pub fn ggml_type_for(dtype: SafeDType, tensor: &str) -> Result<GgmlType, FormatError> {
    dtype
        .to_ggml()
        .ok_or_else(|| FormatError::UnsupportedDType {
            tensor: tensor.to_string(),
            dtype: dtype.name().to_string(),
        })
}

/// True when the tensor name indicates a GPTQ/AWQ/bitsandbytes/FP8-style
/// pre-quantized checkpoint that cannot be loaded as dense weights.
pub fn is_prequantized_tensor_name(name: &str) -> bool {
    const SUFFIXES: &[&str] = &[
        ".qweight",
        ".qzeros",
        ".scales",
        ".g_idx",
        ".weight_packed",
        ".input_scale",
        ".absmax",
        ".quant_map",
        "weight_scale",
        "weight_scale_inv",
    ];
    SUFFIXES.iter().any(|s| name.ends_with(s))
}

/// Metadata for one SafeTensors tensor.
#[derive(Debug, Clone)]
pub struct SafeTensorInfo {
    pub name: String,
    pub dtype: SafeDType,
    /// Tensor shape in PyTorch order (outermost dimension first).
    pub shape: Vec<u64>,
    /// Byte offsets `[begin, end)` relative to the start of the data section.
    pub data_offsets: (u64, u64),
    pub numel: u64,
    pub byte_len: u64,
    /// Mapped GGML element type, or `None` for rejected dtypes.
    pub ggml_ty: Option<GgmlType>,
}

impl SafeTensorInfo {
    /// Dimensions in GGML order (reversed PyTorch shape; scalar `[]` becomes
    /// `[1]` at the adapter layer, not here).
    pub fn reversed_dims(&self) -> Vec<u64> {
        self.shape.iter().rev().copied().collect()
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: Vec<u64>,
}

struct RawHeader {
    metadata: Option<BTreeMap<String, String>>,
    tensors: Vec<(String, RawTensor)>,
}

impl<'de> Deserialize<'de> for RawHeader {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = RawHeader;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a SafeTensors header object")
            }
            fn visit_map<A>(self, mut map: A) -> Result<RawHeader, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut metadata = None;
                let mut tensors = Vec::new();
                let mut seen = HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if key == "__metadata__" {
                        if metadata.is_some() {
                            return Err(serde::de::Error::custom("duplicate __metadata__ entry"));
                        }
                        let value: BTreeMap<String, String> = map.next_value()?;
                        metadata = Some(value);
                    } else {
                        if !seen.insert(key.clone()) {
                            return Err(serde::de::Error::custom(format!(
                                "duplicate tensor name '{key}'"
                            )));
                        }
                        let value: RawTensor = map.next_value()?;
                        tensors.push((key, value));
                    }
                }
                Ok(RawHeader { metadata, tensors })
            }
        }
        deserializer.deserialize_map(HeaderVisitor)
    }
}

/// One mmap-backed SafeTensors file with a validated header.
pub struct SafeTensorsFile {
    path: PathBuf,
    backing: Backing,
    data_start: u64,
    data_len: u64,
    tensors: Vec<SafeTensorInfo>,
    index: HashMap<String, usize>,
    metadata: Option<BTreeMap<String, String>>,
}

impl fmt::Debug for SafeTensorsFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SafeTensorsFile")
            .field("path", &self.path)
            .field("file_len", &self.backing.len())
            .field("data_len", &self.data_len)
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

impl SafeTensorsFile {
    /// Open and strictly validate a single `.safetensors` file.
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let path = path.to_path_buf();
        let header_err = |detail: String| FormatError::InvalidHeader {
            path: path.clone(),
            detail,
        };
        let backing = match Backing::open(&path) {
            Ok(b) => b,
            Err(GgufError::Io(e)) => return Err(io_at(&path, e)),
            Err(GgufError::UnexpectedEof(_)) => {
                return Err(header_err("file is empty or truncated".into()))
            }
            Err(e) => return Err(header_err(e.to_string())),
        };
        let file_len = backing.len() as u64;
        if file_len < 10 {
            return Err(header_err(format!(
                "file is too short ({file_len} bytes) for an 8-byte header length and JSON header"
            )));
        }
        let bytes = backing.as_slice();
        let header_len = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        if header_len < 2 {
            return Err(header_err(format!(
                "header length {header_len} is below the minimum of 2 bytes"
            )));
        }
        if header_len > MAX_HEADER_BYTES {
            return Err(FormatError::Limits {
                what: format!("SafeTensors JSON header of {} bytes", path.display()),
                limit: MAX_HEADER_BYTES,
            });
        }
        let header_end = 8u64
            .checked_add(header_len)
            .ok_or_else(|| header_err("header length overflow".into()))?;
        if header_end > file_len {
            return Err(header_err(format!(
                "declared header length {header_len} exceeds file size {file_len}"
            )));
        }
        let header_len_usize = usize::try_from(header_len).map_err(|_| FormatError::Limits {
            what: "header length on this platform".into(),
            limit: usize::MAX as u64,
        })?;
        let json = &bytes[8..8 + header_len_usize];
        let raw: RawHeader = serde_json::from_slice(json)
            .map_err(|e| header_err(format!("malformed JSON header: {e}")))?;
        if raw.tensors.len() > MAX_TENSORS {
            return Err(FormatError::Limits {
                what: format!("tensor count in {}", path.display()),
                limit: MAX_TENSORS as u64,
            });
        }
        let data_start = header_end;
        let data_len = file_len - data_start;

        let mut tensors = Vec::with_capacity(raw.tensors.len());
        let mut index = HashMap::with_capacity(raw.tensors.len());
        for (name, t) in raw.tensors {
            let dtype = SafeDType::parse(&t.dtype).ok_or_else(|| {
                header_err(format!("tensor '{name}' has unknown dtype '{}'", t.dtype))
            })?;
            if t.shape.len() > MAX_RANK {
                return Err(FormatError::Limits {
                    what: format!("rank of tensor '{name}' (max {MAX_RANK})"),
                    limit: MAX_RANK as u64,
                });
            }
            if t.shape.iter().any(|&d| d == 0) {
                return Err(FormatError::CorruptTensor {
                    name: name.clone(),
                    detail: format!(
                        "zero-sized shape {:?} cannot be represented in a GGUF view",
                        t.shape
                    ),
                });
            }
            let mut numel: u64 = 1;
            for &d in &t.shape {
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| FormatError::CorruptTensor {
                        name: name.clone(),
                        detail: format!("shape {:?} element count overflows u64", t.shape),
                    })?;
            }
            let byte_len =
                numel
                    .checked_mul(dtype.size())
                    .ok_or_else(|| FormatError::CorruptTensor {
                        name: name.clone(),
                        detail: format!(
                            "shape {:?} of {} overflows byte size",
                            t.shape,
                            dtype.name()
                        ),
                    })?;
            if t.data_offsets.len() != 2 {
                return Err(header_err(format!(
                    "tensor '{name}' data_offsets must be a 2-element array, got {:?}",
                    t.data_offsets
                )));
            }
            let (begin, end) = (t.data_offsets[0], t.data_offsets[1]);
            if begin > end {
                return Err(header_err(format!(
                    "tensor '{name}' data_offsets [{begin}, {end}] have begin > end"
                )));
            }
            if end > data_len {
                return Err(header_err(format!(
                    "tensor '{name}' data_offsets [{begin}, {end}] exceed data section size {data_len}"
                )));
            }
            let span = end - begin;
            if span != byte_len {
                return Err(FormatError::CorruptTensor {
                    name: name.clone(),
                    detail: format!(
                        "data_offsets span {span} bytes but shape {:?} of {} needs {byte_len} bytes",
                        t.shape,
                        dtype.name()
                    ),
                });
            }
            let idx = tensors.len();
            index.insert(name.clone(), idx);
            tensors.push(SafeTensorInfo {
                name,
                dtype,
                shape: t.shape,
                data_offsets: (begin, end),
                numel,
                byte_len,
                ggml_ty: dtype.to_ggml(),
            });
        }

        // Validate exact tiling of the data section: no overlaps, no gaps.
        if tensors.is_empty() {
            if data_len != 0 {
                return Err(header_err(format!(
                    "data section has {data_len} bytes not referenced by any tensor"
                )));
            }
        } else {
            let mut order: Vec<usize> = (0..tensors.len()).collect();
            order.sort_by_key(|&i| (tensors[i].data_offsets.0, tensors[i].data_offsets.1));
            if tensors[order[0]].data_offsets.0 != 0 {
                return Err(header_err(format!(
                    "gap before first tensor '{}' at byte {}",
                    tensors[order[0]].name, tensors[order[0]].data_offsets.0
                )));
            }
            let mut prev_end = 0u64;
            let mut prev_name: Option<&str> = None;
            for &i in &order {
                let (b, e) = tensors[i].data_offsets;
                if b < prev_end {
                    return Err(header_err(format!(
                        "tensor '{}' range [{b}, {e}) overlaps tensor '{}' ending at {prev_end}",
                        tensors[i].name,
                        prev_name.unwrap_or("")
                    )));
                }
                if b > prev_end {
                    return Err(header_err(format!(
                        "gap of {} bytes before tensor '{}' at offset {b}",
                        b - prev_end,
                        tensors[i].name
                    )));
                }
                prev_end = e;
                prev_name = Some(&tensors[i].name);
            }
            if prev_end != data_len {
                return Err(header_err(format!(
                    "{} trailing bytes after the last tensor",
                    data_len - prev_end
                )));
            }
        }

        Ok(Self {
            path,
            backing,
            data_start,
            data_len,
            tensors,
            index,
            metadata: raw.metadata,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_len(&self) -> u64 {
        self.backing.len() as u64
    }

    pub fn data_len(&self) -> u64 {
        self.data_len
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn metadata(&self) -> Option<&BTreeMap<String, String>> {
        self.metadata.as_ref()
    }

    pub fn tensors(&self) -> &[SafeTensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&SafeTensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn backing(&self) -> &Backing {
        &self.backing
    }

    pub fn into_backing(self) -> Backing {
        self.backing
    }

    /// Absolute byte range `[start, end)` in the backing buffer.
    pub fn abs_range(&self, info: &SafeTensorInfo) -> Result<(u64, u64), FormatError> {
        let start = self
            .data_start
            .checked_add(info.data_offsets.0)
            .ok_or_else(|| FormatError::CorruptTensor {
                name: info.name.clone(),
                detail: "absolute offset overflow".into(),
            })?;
        let end = self
            .data_start
            .checked_add(info.data_offsets.1)
            .ok_or_else(|| FormatError::CorruptTensor {
                name: info.name.clone(),
                detail: "absolute offset overflow".into(),
            })?;
        Ok((start, end))
    }

    /// Zero-copy bytes of one tensor (relative slice inside the mmap).
    pub fn bytes_of(&self, info: &SafeTensorInfo) -> Result<&[u8], FormatError> {
        let (start, end) = self.abs_range(info)?;
        let start = usize::try_from(start).map_err(|_| FormatError::Limits {
            what: format!("offset of tensor '{}'", info.name),
            limit: usize::MAX as u64,
        })?;
        let end = usize::try_from(end).map_err(|_| FormatError::Limits {
            what: format!("end offset of tensor '{}'", info.name),
            limit: usize::MAX as u64,
        })?;
        self.backing
            .as_slice()
            .get(start..end)
            .ok_or_else(|| FormatError::CorruptTensor {
                name: info.name.clone(),
                detail: "tensor range is outside the backing file".into(),
            })
    }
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

#[derive(Debug, Clone, Copy)]
struct TensorLoc {
    shard: usize,
    idx: usize,
}

/// Single-file or sharded SafeTensors weights plus Hugging Face directory
/// discovery (`model.safetensors.index.json`, `model.safetensors`, or a
/// single `*.safetensors` file).
pub struct SafeTensorsModel {
    dir: PathBuf,
    shards: Vec<SafeTensorsFile>,
    index_path: Option<PathBuf>,
    single_file: bool,
    locations: HashMap<String, TensorLoc>,
    total_tensor_bytes: u64,
    warnings: Vec<String>,
}

impl fmt::Debug for SafeTensorsModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SafeTensorsModel")
            .field("dir", &self.dir)
            .field("shards", &self.shards.len())
            .field("tensors", &self.locations.len())
            .field("single_file", &self.single_file)
            .finish()
    }
}

impl SafeTensorsModel {
    /// Open a standalone `.safetensors` file or a Hugging Face model directory.
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let metadata = std::fs::metadata(path).map_err(|e| io_at(path, e))?;
        if metadata.is_dir() {
            Self::open_dir(path)
        } else {
            Self::open_single(path, true)
        }
    }

    fn open_single(path: &Path, single_file: bool) -> Result<Self, FormatError> {
        let file = SafeTensorsFile::open(path)?;
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let total_tensor_bytes = file.data_len();
        let mut locations = HashMap::with_capacity(file.tensors().len());
        for (idx, info) in file.tensors().iter().enumerate() {
            locations.insert(info.name.clone(), TensorLoc { shard: 0, idx });
        }
        Ok(Self {
            dir,
            shards: vec![file],
            index_path: None,
            single_file,
            locations,
            total_tensor_bytes,
            warnings: Vec::new(),
        })
    }

    fn open_dir(dir: &Path) -> Result<Self, FormatError> {
        let index = dir.join("model.safetensors.index.json");
        if index.is_file() {
            return Self::open_indexed(dir, index);
        }
        let model_file = dir.join("model.safetensors");
        if model_file.is_file() {
            return Self::open_single(&model_file, false);
        }
        let mut candidates = Vec::new();
        for entry in std::fs::read_dir(dir).map_err(|e| io_at(dir, e))? {
            let entry = entry.map_err(|e| io_at(dir, e))?;
            let path = entry.path();
            if path.is_file()
                && path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            {
                candidates.push(path);
            }
        }
        candidates.sort();
        match candidates.len() {
            0 => Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "no SafeTensors weights in {} (expected model.safetensors, a single *.safetensors file, or model.safetensors.index.json)",
                    dir.display()
                ),
                hint: Some(
                    "use model.safetensors, model.safetensors.index.json, pytorch_model.bin(.index.json), a single Qwen4 legacy v3 .ninfer container, or a supported Hugging Face model directory"
                        .into(),
                ),
            }),
            1 => Self::open_single(&candidates[0], false),
            _ => Err(FormatError::InvalidIndex {
                path: dir.to_path_buf(),
                detail: format!(
                    "multiple .safetensors files without model.safetensors or model.safetensors.index.json: {}",
                    candidates
                        .iter()
                        .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }),
        }
    }

    fn open_indexed(dir: &Path, index_path: PathBuf) -> Result<Self, FormatError> {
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
        // Group expected tensor names per shard file name (deterministic shard order).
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
        let mut shards = Vec::with_capacity(per_shard.len());
        let mut locations = HashMap::with_capacity(raw.weight_map.len());
        let mut total_tensor_bytes = 0u64;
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
            let file = match SafeTensorsFile::open(&resolved) {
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
                if file.tensor(name).is_none() {
                    return Err(FormatError::Shard {
                        file: resolved,
                        detail: format!(
                            "tensor '{name}' is listed in the index but missing from the shard header"
                        ),
                    });
                }
            }
            for info in file.tensors() {
                if !expected_set.contains(info.name.as_str()) {
                    return Err(FormatError::Shard {
                        file: resolved,
                        detail: format!(
                            "tensor '{}' is present in the shard header but not listed in the index",
                            info.name
                        ),
                    });
                }
            }
            let shard_idx = shards.len();
            for name in expected_names {
                let idx = *file.index.get(name).expect("validated tensor presence");
                locations.insert(
                    name.clone(),
                    TensorLoc {
                        shard: shard_idx,
                        idx,
                    },
                );
            }
            total_tensor_bytes = total_tensor_bytes
                .checked_add(file.data_len())
                .ok_or_else(|| index_err("total tensor bytes overflow u64".into()))?;
            shards.push(file);
        }
        if let Some(total) = raw.metadata.as_ref().and_then(|m| m.total_size) {
            if total != total_tensor_bytes {
                return Err(index_err(format!(
                    "metadata.total_size {total} does not match the sum of shard tensor bytes {total_tensor_bytes}"
                )));
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            shards,
            index_path: Some(index_path),
            single_file: false,
            locations,
            total_tensor_bytes,
            warnings: Vec::new(),
        })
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

    pub fn shards(&self) -> &[SafeTensorsFile] {
        &self.shards
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub fn tensor_count(&self) -> usize {
        self.locations.len()
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.total_tensor_bytes
    }

    pub fn total_file_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.file_len()).sum()
    }

    pub fn tensor(&self, name: &str) -> Option<(usize, &SafeTensorInfo)> {
        let loc = self.locations.get(name)?;
        let shard = &self.shards[loc.shard];
        Some((loc.shard, &shard.tensors()[loc.idx]))
    }

    /// Iterate all tensors as `(shard_index, info)` grouped by shard.
    pub fn tensors(&self) -> impl Iterator<Item = (usize, &SafeTensorInfo)> {
        self.shards
            .iter()
            .enumerate()
            .flat_map(|(i, s)| s.tensors().iter().map(move |t| (i, t)))
    }

    pub fn bytes_of(&self, shard: usize, info: &SafeTensorInfo) -> Result<&[u8], FormatError> {
        self.shards
            .get(shard)
            .ok_or_else(|| FormatError::Shard {
                file: self.dir.clone(),
                detail: format!("internal shard index {shard} out of range"),
            })?
            .bytes_of(info)
    }

    /// Consume the model and return its mmap backings (one per shard, in
    /// shard order), total source file bytes, and accumulated warnings.
    pub fn into_backings(self) -> (Vec<Backing>, u64, Vec<String>) {
        let source_bytes = self.shards.iter().map(|s| s.file_len()).sum();
        (
            self.shards.into_iter().map(|s| s.into_backing()).collect(),
            source_bytes,
            self.warnings,
        )
    }
}

pub(crate) fn validate_shard_name(name: &str) -> Result<PathBuf, String> {
    if name.is_empty() {
        return Err("empty shard name".into());
    }
    let path = Path::new(name);
    if path.is_absolute() {
        return Err(format!("shard name '{name}' is absolute"));
    }
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(part) => out.push(part),
            Component::CurDir
            | Component::ParentDir
            | Component::RootDir
            | Component::Prefix(_) => {
                return Err(format!(
                    "shard name '{name}' contains a forbidden path component"
                ))
            }
        }
    }
    if out.as_os_str().is_empty() {
        return Err(format!("shard name '{name}' is empty"));
    }
    Ok(out)
}
