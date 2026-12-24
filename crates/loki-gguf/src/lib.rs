//! Reader, writer and quantization kernels for the GGUF file format (v1–v3).

pub mod builder;
pub mod quant;
pub mod quant_batch;
pub mod quant_convert;
#[cfg(target_arch = "aarch64")]
mod quant_neon;
mod quant_simd;
#[cfg(target_arch = "x86_64")]
mod quant_simd_avx512;
pub mod quant_tables;
pub mod quantize;
pub mod split;
pub mod stream;

pub use builder::GgufBuilder;
pub use quant::{
    dequantize_block, dequantize_row, dequantize_tensor, dot_row, f16_to_f32, f32_to_f16,
    simd_backend, simd_backend_for, tensor_byte_len, GgmlType, QuantError, SimdBackend,
};
pub use quantize::{
    quantize_gguf, IncompatibleTensor, QuantRecipe, QuantTarget, QuantizeOptions, QuantizeReport,
    TensorReport, TensorStatus,
};
pub use split::{
    dir_has_split_shards, discover_split_shards_in_dir, is_split_file_name, parse_split_file_name,
    split_shard_path, split_shard_sets_in_dir, SplitShardName, SplitShardSetInfo,
};
pub use stream::GgufStreamBuilder;

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use memmap2::Mmap;
use thiserror::Error;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
pub(crate) const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
pub(crate) const GGUF_MAX_ALIGNMENT: u64 = 1 << 20;

pub(crate) fn valid_gguf_alignment(alignment: u64) -> bool {
    alignment > 0 && alignment.is_power_of_two() && alignment <= GGUF_MAX_ALIGNMENT
}

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a GGUF file (bad magic {0:#010x})")]
    InvalidMagic(u32),
    #[error("unsupported GGUF version {0}")]
    UnsupportedVersion(u32),
    #[error("unexpected end of file while reading {0}")]
    UnexpectedEof(&'static str),
    #[error("invalid metadata value type {0}")]
    InvalidValueType(u32),
    #[error("invalid utf-8 in {0}")]
    InvalidUtf8(&'static str),
    #[error("metadata key count {0} exceeds limit")]
    TooManyEntries(u64),
    #[error("unsupported tensor count {0}")]
    BadTensorCount(u32),
    #[error("invalid ggml type id {0}")]
    InvalidTypeId(u32),
    #[error("tensor '{0}' has zero dimensions or dimension overflow")]
    BadTensorShape(String),
    #[error("tensor '{name}' size mismatch: expected {expected} bytes, data has {actual}")]
    TensorSize {
        expected: usize,
        name: String,
        actual: usize,
    },
    #[error("quantization error: {0}")]
    Quant(#[from] QuantError),
    #[error("tensor '{0}' not found")]
    TensorNotFound(String),
    #[error("tensor '{0}' is not kept in memory by this detached GGUF view")]
    TensorReleased(String),
    #[error("cannot allocate {len} bytes for tensor '{name}'")]
    TensorAllocation { name: String, len: usize },
    #[error("tensor '{0}' is not a 2-D matrix")]
    NotMatrix(String),
    #[error("ggml type {0:?} cannot be used as a quantization target")]
    UnsupportedQuantTarget(crate::GgmlType),
    #[error("ggml type {0:?} cannot be used as a quantization fallback")]
    UnsupportedQuantFallback(crate::GgmlType),
    #[error("invalid quantization fallback: {0}")]
    InvalidQuantFallback(String),
    #[error("input and output paths refer to the same file: {0}")]
    InputOutputSame(PathBuf),
    #[error("output file already exists: {0} (pass --force / overwrite to replace it)")]
    OutputExists(PathBuf),
    #[error("tensor '{name}' cannot be quantized: {reason}")]
    IncompatibleTensor { name: String, reason: String },
    #[error("invalid alignment: {0}")]
    InvalidAlignment(String),
    #[error("tensor '{0}' is duplicated")]
    DuplicateTensor(String),
    #[error("tensor '{name}' size mismatch: expected {expected} bytes, got {actual}")]
    VirtualSizeMismatch {
        name: String,
        expected: u64,
        actual: u64,
    },
    #[error("tensor '{name}' range is outside its backing buffer")]
    BackingRange { name: String },
    #[error("virtual GGUF metadata is missing general.architecture")]
    MissingArchitecture,
    #[error("invalid split GGUF metadata: {0}")]
    SplitMetadata(String),
    #[error("cannot resolve split GGUF shards for {}: {detail}", path.display())]
    SplitDiscovery { path: PathBuf, detail: String },
    #[error(
        "incomplete split GGUF '{model}': missing shard(s) {missing} (expected {count} shards)"
    )]
    SplitMissingShard {
        model: String,
        count: u32,
        missing: String,
    },
    #[error("split GGUF shard {}: {detail}", path.display())]
    SplitShard { path: PathBuf, detail: String },
    #[error(
        "split GGUF tensor count mismatch: split.tensors.count={expected} but shards contain {actual} tensors"
    )]
    SplitTensorCount { expected: u64, actual: u64 },
}

/// A typed GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array { ty: u32, values: Vec<Value> },
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn type_id(&self) -> u32 {
        match self {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::String(_) => 8,
            Value::Array { .. } => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            Value::U8(v) => *v as u64,
            Value::U16(v) => *v as u64,
            Value::U32(v) => *v as u64,
            Value::U64(v) => *v,
            Value::I8(v) if *v >= 0 => *v as u64,
            Value::I16(v) if *v >= 0 => *v as u64,
            Value::I32(v) if *v >= 0 => *v as u64,
            Value::I64(v) if *v >= 0 => *v as u64,
            _ => return None,
        })
    }

    pub fn as_i64(&self) -> Option<i64> {
        Some(match self {
            Value::I8(v) => *v as i64,
            Value::I16(v) => *v as i64,
            Value::I32(v) => *v as i64,
            Value::I64(v) => *v,
            Value::U8(v) => *v as i64,
            Value::U16(v) => *v as i64,
            Value::U32(v) => *v as i64,
            Value::U64(v) => i64::try_from(*v).ok()?,
            _ => return None,
        })
    }

    pub fn as_f64(&self) -> Option<f64> {
        Some(match self {
            Value::F32(v) => *v as f64,
            Value::F64(v) => *v,
            other => other.as_i64()? as f64,
        })
    }

    pub fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|v| v as f32)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(v) => Some(*v),
            other => other.as_u64().map(|v| v != 0),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array { values, .. } => Some(values),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<Vec<&str>> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_str()?);
        }
        Some(out)
    }

    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        self.as_array()?.iter().map(|v| v.as_f32()).collect()
    }

    pub fn as_i32_array(&self) -> Option<Vec<i32>> {
        self.as_array()?
            .iter()
            .map(|v| v.as_i64().and_then(|x| i32::try_from(x).ok()))
            .collect()
    }

    /// Human-readable summary used by `loki info`.
    pub fn display_short(&self) -> String {
        match self {
            Value::U8(v) => v.to_string(),
            Value::I8(v) => v.to_string(),
            Value::U16(v) => v.to_string(),
            Value::I16(v) => v.to_string(),
            Value::U32(v) => v.to_string(),
            Value::I32(v) => v.to_string(),
            Value::U64(v) => v.to_string(),
            Value::I64(v) => v.to_string(),
            Value::F32(v) => format!("{v}"),
            Value::F64(v) => format!("{v}"),
            Value::Bool(v) => v.to_string(),
            Value::String(s) => {
                if s.chars().count() > 80 {
                    let cut: String = s.chars().take(77).collect();
                    format!("{cut:?}... ({} chars)", s.chars().count())
                } else {
                    format!("{s:?}")
                }
            }
            Value::Array { values, .. } => {
                let head: Vec<String> = values.iter().take(6).map(|v| v.display_short()).collect();
                if values.len() > 6 {
                    format!("[{} ... {} items]", head.join(", "), values.len())
                } else {
                    format!("[{}]", head.join(", "))
                }
            }
        }
    }
}

impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::String(v.to_string())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::String(v)
    }
}
impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}
impl From<u32> for Value {
    fn from(v: u32) -> Self {
        Value::U32(v)
    }
}
impl From<u64> for Value {
    fn from(v: u64) -> Self {
        Value::U64(v)
    }
}
impl From<i32> for Value {
    fn from(v: i32) -> Self {
        Value::I32(v)
    }
}
impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Value::F32(v)
    }
}

/// Metadata for one tensor stored in a GGUF file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in ggml order: `dims[0]` is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Byte offset relative to the start of the tensor data section.
    pub offset: u64,
    /// Total number of scalar elements.
    pub numel: u64,
    /// Stored size in bytes.
    pub byte_len: u64,
}

impl TensorInfo {
    pub fn ne(&self, i: usize) -> u64 {
        self.dims.get(i).copied().unwrap_or(1)
    }

    /// Number of matrix rows when the tensor is interpreted as `[ne0, ne1, ...]`:
    /// the product of all dimensions above the first.
    pub fn rows(&self) -> u64 {
        self.dims.iter().skip(1).product::<u64>().max(1)
    }

    pub fn cols(&self) -> u64 {
        self.ne(0)
    }
}

enum Storage {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Deref for Storage {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Storage::Mmap(m) => m,
            Storage::Owned(v) => v,
        }
    }
}

/// Read-only byte backing for a GGUF file or for a virtual tensor source
/// (memory-mapped file or owned buffer). Shared by any number of virtual views.
pub struct Backing {
    storage: Storage,
    /// File behind a memory mapping (`None` for owned buffers).
    path: Option<PathBuf>,
}

impl Backing {
    /// Memory-map a non-empty file read-only.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let file = File::open(path.as_ref())?;
        let len = file.metadata()?.len();
        if len == 0 {
            return Err(GgufError::UnexpectedEof("backing"));
        }
        // SAFETY: the mapping is read-only; concurrent external truncation is
        // undefined behaviour, as with any mmap-based reader.
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self::from_mmap(mmap, path.as_ref()))
    }

    /// Wrap an owned byte buffer.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self {
            storage: Storage::Owned(bytes),
            path: None,
        }
    }

    fn from_mmap(mmap: Mmap, path: &Path) -> Self {
        Self {
            storage: Storage::Mmap(mmap),
            path: Some(path.to_path_buf()),
        }
    }

    /// Path of the memory-mapped file; `None` for owned buffers.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.storage
    }

    pub fn len(&self) -> usize {
        self.storage.len()
    }

    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }
}

impl std::fmt::Debug for Backing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Backing")
            .field("len", &self.storage.len())
            .finish()
    }
}

#[derive(Debug, Clone, Copy)]
struct Segment {
    buffer: u32,
    offset: u64,
    len: u64,
}

struct ShardBacking {
    backing: Arc<Backing>,
    /// Start of this shard's tensor data section within `backing`.
    data_offset: usize,
}

/// Per-shard summary of a split (multi-shard) GGUF file.
#[derive(Debug, Clone)]
pub struct GgufShardInfo {
    pub path: PathBuf,
    /// Shard file size in bytes.
    pub file_len: u64,
    /// Start of this shard's tensor data section.
    pub data_offset: usize,
    /// Number of tensors stored in this shard.
    pub tensor_count: usize,
    /// Sum of tensor payload sizes stored in this shard.
    pub tensor_bytes: u64,
    /// Zero-based `split.no` from the shard's metadata.
    pub split_no: u32,
}

enum FileStorage {
    /// A regular GGUF file: tensor offsets are relative to `data_offset`.
    Contiguous(Arc<Backing>),
    /// A synthesized read-only view: every tensor maps to one segment of one
    /// caller-owned backing buffer (offsets are absolute in that buffer).
    Virtual {
        buffers: Vec<Arc<Backing>>,
        segments: Vec<Segment>,
    },
    /// A split GGUF file: every tensor lives in one shard, with its offset
    /// relative to that shard's own `data_offset`.
    Sharded {
        shards: Vec<ShardBacking>,
        tensor_shards: Vec<u32>,
    },
    /// A view that gave up some memory mappings: tensors of those files are
    /// private copies or only known by their location.
    Detached {
        files: Vec<DetachedFile>,
        /// `(file index, absolute offset, length)` per tensor.
        ranges: Vec<(usize, u64, u64)>,
        /// Private copies of tensors in files without a backing.
        copies: Vec<Option<Vec<u8>>>,
    },
}

#[derive(Clone)]
struct DetachedFile {
    path: Option<PathBuf>,
    len: u64,
    backing: Option<Arc<Backing>>,
}

impl FileStorage {
    fn backing_bytes(&self) -> u64 {
        match self {
            FileStorage::Contiguous(b) => b.len() as u64,
            FileStorage::Virtual { buffers, .. } => buffers.iter().map(|b| b.len() as u64).sum(),
            FileStorage::Sharded { shards, .. } => {
                shards.iter().map(|s| s.backing.len() as u64).sum()
            }
            FileStorage::Detached { files, .. } => files.iter().map(|file| file.len).sum(),
        }
    }

    /// Every file or buffer in index order.
    fn files(&self) -> Vec<DetachedFile> {
        let attached = |backing: &Arc<Backing>| DetachedFile {
            path: backing.path().map(Path::to_path_buf),
            len: backing.len() as u64,
            backing: Some(Arc::clone(backing)),
        };
        match self {
            FileStorage::Contiguous(backing) => vec![attached(backing)],
            FileStorage::Virtual { buffers, .. } => buffers.iter().map(attached).collect(),
            FileStorage::Sharded { shards, .. } => {
                shards.iter().map(|s| attached(&s.backing)).collect()
            }
            FileStorage::Detached { files, .. } => files.clone(),
        }
    }
}

/// One tensor of a virtual GGUF view.
#[derive(Debug, Clone)]
pub struct VirtualTensorSpec {
    pub name: String,
    /// Dimensions in ggml order: `dims[0]` is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub data: VirtualTensorData,
}

/// Where a virtual tensor's bytes live.
#[derive(Debug, Clone)]
pub enum VirtualTensorData {
    /// Slice `[offset, offset + len)` of `buffers[buffer]`.
    Range { buffer: u32, offset: u64, len: u64 },
    /// Materialized bytes (moved into the virtual view's backing list).
    Owned(Vec<u8>),
}

/// A parsed GGUF file: memory-mapped from disk, owned in memory, or a virtual
/// read-only view synthesized from another model format.
pub struct GgufFile {
    storage: FileStorage,
    version: u32,
    metadata: BTreeMap<String, Value>,
    tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    data_offset: usize,
    alignment: usize,
    /// Ordered shards for a split GGUF; empty for single-file and virtual views.
    shards: Vec<GgufShardInfo>,
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("version", &self.version)
            .field("metadata_entries", &self.metadata.len())
            .field("tensors", &self.tensors.len())
            .field("data_offset", &self.data_offset)
            .field("virtual", &self.is_virtual())
            .field("sharded", &self.is_sharded())
            .field("shards", &self.shards.len())
            .finish()
    }
}

/// Private copies of the named byte ranges, made by several threads: most of the
/// time goes into page faults of a mapped source, which one thread cannot overlap.
fn copy_parallel(sources: &[Option<(&str, &[u8])>]) -> Result<Vec<Option<Vec<u8>>>, GgufError> {
    const CHUNK: usize = 4 << 20;
    const THREADS: usize = 16;
    let mut copies = Vec::with_capacity(sources.len());
    for source in sources {
        copies.push(match source {
            Some((name, bytes)) => {
                let mut copy: Vec<u8> = Vec::new();
                copy.try_reserve_exact(bytes.len())
                    .map_err(|_| GgufError::TensorAllocation {
                        name: name.to_string(),
                        len: bytes.len(),
                    })?;
                Some(copy)
            }
            None => None,
        });
    }
    let pairs = || sources.iter().flatten().map(|(_, bytes)| *bytes);
    let jobs = Mutex::new(
        copies
            .iter_mut()
            .flatten()
            .zip(pairs())
            .flat_map(|(copy, bytes)| {
                copy.spare_capacity_mut()[..bytes.len()]
                    .chunks_mut(CHUNK)
                    .zip(bytes.chunks(CHUNK))
            }),
    );
    let work = || loop {
        let job = jobs.lock().unwrap_or_else(|p| p.into_inner()).next();
        let Some((dst, src)) = job else { return };
        // SAFETY: both slices are `src.len()` bytes long and cannot overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast(), src.len());
        }
    };
    let chunks: usize = pairs().map(|bytes| bytes.len().div_ceil(CHUNK)).sum();
    std::thread::scope(|scope| {
        for _ in 1..chunks.min(THREADS) {
            scope.spawn(work);
        }
        work();
    });
    for (copy, bytes) in copies.iter_mut().flatten().zip(pairs()) {
        // SAFETY: the chunks cover the first `bytes.len()` bytes and were all
        // written: a panicking thread would have left the scope with a panic.
        unsafe { copy.set_len(bytes.len()) };
    }
    Ok(copies)
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    version: u32,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(GgufError::UnexpectedEof(what))?;
        if end > self.data.len() {
            return Err(GgufError::UnexpectedEof(what));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self, what: &'static str) -> Result<u8, GgufError> {
        Ok(self.take(1, what)?[0])
    }
    fn u16(&mut self, what: &'static str) -> Result<u16, GgufError> {
        let b = self.take(2, what)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self, what: &'static str) -> Result<u32, GgufError> {
        let b = self.take(4, what)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self, what: &'static str) -> Result<u64, GgufError> {
        let b = self.take(8, what)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn count(&mut self, what: &'static str) -> Result<u64, GgufError> {
        if self.version == 1 {
            Ok(self.u32(what)? as u64)
        } else {
            self.u64(what)
        }
    }
    fn string(&mut self, what: &'static str) -> Result<String, GgufError> {
        let len = self.count("string length")?;
        let remaining = (self.data.len() - self.pos) as u64;
        if len > remaining {
            return Err(GgufError::UnexpectedEof(what));
        }
        let bytes = self.take(len as usize, what)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|_| GgufError::InvalidUtf8(what))
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<Value, GgufError> {
        if depth > 4 {
            return Err(GgufError::InvalidValueType(ty));
        }
        Ok(match ty {
            0 => Value::U8(self.u8("u8")?),
            1 => Value::I8(self.u8("i8")? as i8),
            2 => Value::U16(self.u16("u16")?),
            3 => Value::I16(self.u16("i16")? as i16),
            4 => Value::U32(self.u32("u32")?),
            5 => Value::I32(self.u32("i32")? as i32),
            6 => Value::F32(f32::from_bits(self.u32("f32")?)),
            7 => Value::Bool(self.u8("bool")? != 0),
            8 => Value::String(self.string("string")?),
            9 => {
                let elem_ty = self.u32("array element type")?;
                if elem_ty == 9 {
                    return Err(GgufError::InvalidValueType(9));
                }
                // Validate element type early so garbage counts don't allocate.
                if elem_ty > 12 {
                    return Err(GgufError::InvalidValueType(elem_ty));
                }
                let n = self.count("array length")?;
                let remaining = (self.data.len() - self.pos) as u64;
                if n > remaining {
                    return Err(GgufError::UnexpectedEof("array"));
                }
                let mut values = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    values.push(self.value(elem_ty, depth + 1)?);
                }
                Value::Array {
                    ty: elem_ty,
                    values,
                }
            }
            10 => Value::U64(self.u64("u64")?),
            11 => Value::I64(self.u64("i64")? as i64),
            12 => Value::F64(f64::from_bits(self.u64("f64")?)),
            other => return Err(GgufError::InvalidValueType(other)),
        })
    }
}

fn split_meta_u64(metadata: &BTreeMap<String, Value>, key: &str) -> Result<Option<u64>, GgufError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| {
            GgufError::SplitMetadata(format!(
                "metadata '{key}' must be a non-negative integer, got {v:?}"
            ))
        }),
    }
}

/// Decide whether a parsed file starts a split GGUF open. `Ok(None)` keeps the
/// existing single-file contiguous path byte-identical.
fn split_count_for_open(
    metadata: &BTreeMap<String, Value>,
    path: &Path,
) -> Result<Option<u32>, GgufError> {
    let count = split_meta_u64(metadata, "split.count")?;
    let no = split_meta_u64(metadata, "split.no")?;
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let file_split = parse_split_file_name(file_name);
    match count {
        None => {
            if let Some(p) = file_split {
                if p.total > 1 {
                    return Err(GgufError::SplitMetadata(format!(
                        "shard file name '{file_name}' declares {} shards but split.count metadata is missing",
                        p.total
                    )));
                }
            }
            if let Some(no) = no {
                if no != 0 {
                    return Err(GgufError::SplitMetadata(format!(
                        "split.no={no} without split.count metadata"
                    )));
                }
            }
            Ok(None)
        }
        Some(1) => {
            if let Some(no) = no {
                if no != 0 {
                    return Err(GgufError::SplitMetadata(format!(
                        "split.no={no} is out of range for split.count=1"
                    )));
                }
            }
            if let Some(p) = file_split {
                if p.total > 1 {
                    return Err(GgufError::SplitMetadata(format!(
                        "shard file name '{file_name}' declares {} shards but split.count=1",
                        p.total
                    )));
                }
            }
            Ok(None)
        }
        Some(raw) => {
            let count = u32::try_from(raw)
                .map_err(|_| GgufError::SplitMetadata(format!("split.count={raw} is too large")))?;
            if count == 0 {
                return Err(GgufError::SplitMetadata(
                    "split.count must be at least 1".into(),
                ));
            }
            let no = no.ok_or_else(|| {
                GgufError::SplitMetadata(format!(
                    "split.count={count} but split.no metadata is missing"
                ))
            })?;
            if no >= count as u64 {
                return Err(GgufError::SplitMetadata(format!(
                    "split.no={no} is out of range for split.count={count}"
                )));
            }
            if let Some(p) = file_split {
                if p.total != count {
                    return Err(GgufError::SplitMetadata(format!(
                        "shard file name '{file_name}' declares {} shards but split.count={count}",
                        p.total
                    )));
                }
                if p.index as u64 != no {
                    return Err(GgufError::SplitMetadata(format!(
                        "shard file name '{file_name}' is shard {} but metadata split.no={no}",
                        p.index + 1
                    )));
                }
            }
            Ok(Some(count))
        }
    }
}

impl GgufFile {
    /// Memory-map and parse a GGUF file from disk.
    ///
    /// Split GGUF models are opened transparently from any standard-named
    /// shard (`<prefix>-NNNNN-of-MMMMM.gguf`), or from a directory containing
    /// the split shard set. A single-file GGUF follows the unchanged
    /// contiguous path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref();
        if path.is_dir() {
            let paths = split::discover_split_shards_in_dir(path)?.ok_or_else(|| {
                GgufError::SplitDiscovery {
                    path: path.to_path_buf(),
                    detail: "directory contains no split GGUF shards named '<prefix>-NNNNN-of-MMMMM.gguf'"
                        .into(),
                }
            })?;
            return Self::open_split_paths(&paths, None);
        }
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len == 0 {
            return Err(GgufError::UnexpectedEof("header"));
        }
        // SAFETY: the mapping is read-only; concurrent external truncation is
        // undefined behaviour, as with any mmap-based reader.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut gguf = Self::parse(&mmap)?;
        if let Some(count) = split_count_for_open(&gguf.metadata, path)? {
            let paths = split::resolve_split_shard_paths(path, count)?;
            if !paths.iter().any(|p| p == path) {
                return Err(GgufError::SplitDiscovery {
                    path: path.to_path_buf(),
                    detail: format!(
                        "shard is not part of the resolved split set ({})",
                        paths
                            .iter()
                            .filter_map(|p| p.file_name())
                            .filter_map(|n| n.to_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                });
            }
            return Self::open_split_paths(&paths, Some((path.to_path_buf(), mmap, gguf)));
        }
        // Keep the mapping alive by re-wrapping it as the storage.
        gguf.storage = FileStorage::Contiguous(Arc::new(Backing::from_mmap(mmap, path)));
        Ok(gguf)
    }

    /// Memory-map and parse only the GGUF header (metadata and tensor
    /// directory) of a single-file checkpoint without requiring the tensor
    /// payload bytes to be present.
    ///
    /// This is intended for header-complete files that are still being
    /// written or downloaded: [`metadata`](Self::metadata) and
    /// [`tensors`](Self::tensors) are parsed and validated the same way as
    /// [`open`](Self::open) (including per-tensor `numel`/`byte_len`
    /// derivation from dimensions and type), but tensor payload byte ranges
    /// are not required to lie inside the mapped file prefix. Normal loads
    /// must use [`open`](Self::open), which keeps the full range validation.
    pub fn open_header_only(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref();
        if path.is_dir() {
            return Err(GgufError::SplitDiscovery {
                path: path.to_path_buf(),
                detail: "header-only parsing requires a single GGUF file path".into(),
            });
        }
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len == 0 {
            return Err(GgufError::UnexpectedEof("header"));
        }
        // SAFETY: the mapping is read-only; concurrent external truncation is
        // undefined behaviour, as with any mmap-based reader.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut gguf = Self::parse_impl(&mmap, false)?;
        gguf.storage = FileStorage::Contiguous(Arc::new(Backing::from_mmap(mmap, path)));
        Ok(gguf)
    }

    /// Open and validate a complete ordered set of split GGUF shards. When
    /// `preopened` holds the already parsed shard that triggered discovery its
    /// mmap and header parse are reused instead of parsed a second time.
    fn open_split_paths(
        paths: &[PathBuf],
        mut preopened: Option<(PathBuf, Mmap, GgufFile)>,
    ) -> Result<Self, GgufError> {
        let count = u32::try_from(paths.len())
            .map_err(|_| GgufError::SplitMetadata("too many shards".into()))?;
        if count < 2 {
            return Err(GgufError::SplitMetadata(format!(
                "split GGUF needs at least 2 shards, got {count}"
            )));
        }
        let mut shard_backings: Vec<ShardBacking> = Vec::with_capacity(paths.len());
        let mut tensor_shards: Vec<u32> = Vec::new();
        let mut shard_infos: Vec<GgufShardInfo> = Vec::with_capacity(paths.len());
        let mut tensors: Vec<TensorInfo> = Vec::new();
        let mut seen: HashMap<String, u32> = HashMap::new();
        let mut expected_tensors: Option<u64> = None;
        let mut global_metadata: Option<BTreeMap<String, Value>> = None;
        let mut version = 0u32;
        let mut alignment = 0usize;
        let mut data_offset = 0usize;
        for (i, shard_path) in paths.iter().enumerate() {
            let i_u32 = i as u32;
            let file_name = shard_path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| GgufError::SplitDiscovery {
                    path: shard_path.clone(),
                    detail: "shard path has no UTF-8 file name".into(),
                })?;
            let parsed_name = parse_split_file_name(file_name).ok_or_else(|| {
                GgufError::SplitMetadata(format!(
                    "shard file name '{file_name}' does not follow the '-NNNNN-of-MMMMM.gguf' convention"
                ))
            })?;
            if parsed_name.total != count || parsed_name.index != i_u32 {
                return Err(GgufError::SplitMetadata(format!(
                    "shard file name '{file_name}' is shard {} of {} but expected shard {} of {count}",
                    parsed_name.index + 1,
                    parsed_name.total,
                    i + 1
                )));
            }
            let (len, mmap, parsed) = if preopened.as_ref().is_some_and(|(p, _, _)| p == shard_path)
            {
                let (_, mmap, parsed) = preopened.take().expect("checked above");
                (mmap.len() as u64, mmap, parsed)
            } else {
                let file = File::open(shard_path).map_err(|e| GgufError::SplitShard {
                    path: shard_path.clone(),
                    detail: e.to_string(),
                })?;
                let len = file
                    .metadata()
                    .map_err(|e| GgufError::SplitShard {
                        path: shard_path.clone(),
                        detail: e.to_string(),
                    })?
                    .len();
                if len == 0 {
                    return Err(GgufError::SplitShard {
                        path: shard_path.clone(),
                        detail: "empty shard file".into(),
                    });
                }
                // SAFETY: read-only mapping; same caveat as the contiguous path.
                let mmap = unsafe { Mmap::map(&file) }.map_err(|e| GgufError::SplitShard {
                    path: shard_path.clone(),
                    detail: e.to_string(),
                })?;
                let parsed = Self::parse(&mmap).map_err(|e| GgufError::SplitShard {
                    path: shard_path.clone(),
                    detail: e.to_string(),
                })?;
                (len, mmap, parsed)
            };
            let shard_count =
                split_meta_u64(&parsed.metadata, "split.count")?.ok_or_else(|| {
                    GgufError::SplitMetadata(format!(
                        "shard '{}' is missing split.count metadata",
                        shard_path.display()
                    ))
                })?;
            if shard_count != count as u64 {
                return Err(GgufError::SplitMetadata(format!(
                    "shard '{}' declares split.count={shard_count}, expected {count}",
                    shard_path.display()
                )));
            }
            let shard_no = split_meta_u64(&parsed.metadata, "split.no")?.ok_or_else(|| {
                GgufError::SplitMetadata(format!(
                    "shard '{}' is missing split.no metadata",
                    shard_path.display()
                ))
            })?;
            if shard_no != i as u64 {
                return Err(GgufError::SplitMetadata(format!(
                    "shard '{}' has split.no={shard_no}, expected split.no={i}",
                    shard_path.display()
                )));
            }
            if let Some(tc) = split_meta_u64(&parsed.metadata, "split.tensors.count")? {
                match expected_tensors {
                    Some(prev) if prev != tc => {
                        return Err(GgufError::SplitMetadata(format!(
                            "inconsistent split.tensors.count: earlier shard declares {prev} but shard '{}' declares {tc}",
                            shard_path.display()
                        )));
                    }
                    _ => expected_tensors = Some(tc),
                }
            }
            if i == 0 {
                version = parsed.version;
                alignment = parsed.alignment;
                data_offset = parsed.data_offset;
                global_metadata = Some(parsed.metadata);
            } else if parsed.version != version {
                return Err(GgufError::SplitMetadata(format!(
                    "shard '{}' uses GGUF version {} but shard 0 uses version {version}",
                    shard_path.display(),
                    parsed.version
                )));
            }
            let shard_data_offset = parsed.data_offset;
            let shard_tensor_count = parsed.tensors.len();
            let mut shard_tensor_bytes = 0u64;
            for t in parsed.tensors {
                if let Some(prev) = seen.insert(t.name.clone(), i_u32) {
                    return Err(GgufError::SplitMetadata(format!(
                        "duplicate tensor '{}' across shards {prev} and {i_u32}",
                        t.name
                    )));
                }
                shard_tensor_bytes = shard_tensor_bytes.saturating_add(t.byte_len);
                tensor_shards.push(i_u32);
                tensors.push(t);
            }
            shard_backings.push(ShardBacking {
                backing: Arc::new(Backing::from_mmap(mmap, shard_path)),
                data_offset: shard_data_offset,
            });
            shard_infos.push(GgufShardInfo {
                path: shard_path.clone(),
                file_len: len,
                data_offset: shard_data_offset,
                tensor_count: shard_tensor_count,
                tensor_bytes: shard_tensor_bytes,
                split_no: i_u32,
            });
        }
        let actual = tensors.len() as u64;
        if let Some(expected) = expected_tensors {
            if expected != actual {
                return Err(GgufError::SplitTensorCount { expected, actual });
            }
        }
        let mut index = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Ok(Self {
            storage: FileStorage::Sharded {
                shards: shard_backings,
                tensor_shards,
            },
            version,
            metadata: global_metadata.unwrap_or_default(),
            tensors,
            index,
            data_offset,
            alignment,
            shards: shard_infos,
        })
    }

    /// Parse a GGUF file held in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, GgufError> {
        Self::parse(&bytes).map(|mut g| {
            // Parse borrowed from `bytes`, then move ownership in.
            g.storage = FileStorage::Contiguous(Arc::new(Backing::from_vec(bytes)));
            g
        })
    }

    /// Synthesize a read-only GGUF view from arbitrary backing buffers and
    /// tensor segments. Existing GGUF parsing and its validation are
    /// unchanged; this constructor validates its own invariants up front.
    pub fn from_virtual(
        buffers: Vec<Backing>,
        metadata: BTreeMap<String, Value>,
        tensors: Vec<VirtualTensorSpec>,
    ) -> Result<Self, GgufError> {
        if metadata.len() > 1_000_000 {
            return Err(GgufError::TooManyEntries(metadata.len() as u64));
        }
        if tensors.len() > 10_000_000 {
            return Err(GgufError::TooManyEntries(tensors.len() as u64));
        }
        if !metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
        {
            return Err(GgufError::MissingArchitecture);
        }
        let mut buffers = buffers;
        let mut infos = Vec::with_capacity(tensors.len());
        let mut segments: Vec<Segment> = Vec::with_capacity(tensors.len());
        let mut index: HashMap<String, usize> = HashMap::with_capacity(tensors.len());
        for spec in tensors {
            if index.contains_key(&spec.name) {
                return Err(GgufError::DuplicateTensor(spec.name));
            }
            if spec.dims.is_empty() || spec.dims.len() > 8 || spec.dims.iter().any(|&d| d == 0) {
                return Err(GgufError::BadTensorShape(spec.name));
            }
            let mut numel: u64 = 1;
            for &d in &spec.dims {
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| GgufError::BadTensorShape(spec.name.clone()))?;
            }
            let expected = tensor_byte_len(spec.ty, numel)?;
            let (segment, actual) = match spec.data {
                VirtualTensorData::Range {
                    buffer,
                    offset,
                    len,
                } => {
                    let Some(buf) = buffers.get(buffer as usize) else {
                        return Err(GgufError::BackingRange { name: spec.name });
                    };
                    let end = offset
                        .checked_add(len)
                        .ok_or_else(|| GgufError::BackingRange {
                            name: spec.name.clone(),
                        })?;
                    if end > buf.len() as u64 {
                        return Err(GgufError::BackingRange { name: spec.name });
                    }
                    (
                        Segment {
                            buffer,
                            offset,
                            len,
                        },
                        len,
                    )
                }
                VirtualTensorData::Owned(bytes) => {
                    let len = bytes.len() as u64;
                    let buffer = u32::try_from(buffers.len())
                        .map_err(|_| GgufError::TooManyEntries(buffers.len() as u64))?;
                    buffers.push(Backing::from_vec(bytes));
                    (
                        Segment {
                            buffer,
                            offset: 0,
                            len,
                        },
                        len,
                    )
                }
            };
            if actual != expected {
                return Err(GgufError::VirtualSizeMismatch {
                    name: spec.name,
                    expected,
                    actual,
                });
            }
            let idx = infos.len();
            index.insert(spec.name.clone(), idx);
            segments.push(segment);
            infos.push(TensorInfo {
                name: spec.name,
                dims: spec.dims,
                ty: spec.ty,
                offset: idx as u64,
                numel,
                byte_len: expected,
            });
        }
        Ok(Self {
            storage: FileStorage::Virtual {
                buffers: buffers.into_iter().map(Arc::new).collect(),
                segments,
            },
            version: 3,
            metadata,
            tensors: infos,
            index,
            data_offset: 0,
            alignment: 1,
            shards: Vec::new(),
        })
    }

    /// True when this view was synthesized by [`GgufFile::from_virtual`].
    pub fn is_virtual(&self) -> bool {
        matches!(self.storage, FileStorage::Virtual { .. })
    }

    /// True when this file was opened as a split (multi-shard) GGUF.
    pub fn is_sharded(&self) -> bool {
        matches!(self.storage, FileStorage::Sharded { .. })
    }

    /// Ordered shard summaries for a split GGUF (empty for single-file and
    /// virtual views).
    pub fn shards(&self) -> &[GgufShardInfo] {
        &self.shards
    }

    fn parse(bytes: &[u8]) -> Result<Self, GgufError> {
        Self::parse_impl(bytes, true)
    }

    fn parse_impl(bytes: &[u8], check_tensor_ranges: bool) -> Result<Self, GgufError> {
        // Parse against an empty owned buffer; caller swaps in the real storage.
        // Because `parse` only inspects `bytes`, this is sound and avoids self-referential structs.
        let mut cur = Cursor {
            data: bytes,
            pos: 0,
            version: 0,
        };
        let magic = cur.u32("magic")?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }
        let version = cur.u32("version")?;
        if !(1..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        cur.version = version;
        let tensor_count = cur.count("tensor count")?;
        let kv_count = cur.count("metadata count")?;
        if kv_count > 1_000_000 {
            return Err(GgufError::TooManyEntries(kv_count));
        }
        if tensor_count > 10_000_000 {
            return Err(GgufError::TooManyEntries(tensor_count));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cur.string("metadata key")?;
            let ty = cur.u32("metadata type")?;
            let value = cur.value(ty, 0)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        let mut index = HashMap::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = cur.string("tensor name")?;
            let n_dims = cur.u32("tensor n_dims")?;
            if n_dims == 0 || n_dims > 8 {
                return Err(GgufError::BadTensorCount(n_dims));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(cur.count("tensor dimension")?);
            }
            let ty_id = cur.u32("tensor type")?;
            let ty = GgmlType::from_u32(ty_id).map_err(|_| GgufError::InvalidTypeId(ty_id))?;
            let offset = cur.u64("tensor offset")?;
            let mut numel: u64 = 1;
            for &d in &dims {
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| GgufError::BadTensorShape(name.clone()))?;
            }
            let byte_len = tensor_byte_len(ty, numel)?;
            let idx = tensors.len();
            if index.insert(name.clone(), idx).is_some() {
                // Duplicate tensor names: keep the first, matching llama.cpp's tolerance.
                index.remove(&name);
                index.insert(name.clone(), idx);
            }
            tensors.push(TensorInfo {
                name,
                dims,
                ty,
                offset,
                numel,
                byte_len,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .filter(|a| valid_gguf_alignment(*a))
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT) as usize;
        let mut data_offset = cur
            .pos
            .checked_next_multiple_of(alignment)
            .ok_or(GgufError::UnexpectedEof("tensor data"))?;
        if data_offset > bytes.len() {
            if tensors.is_empty() {
                // Tolerate a header-only file without trailing alignment padding.
                data_offset = bytes.len();
            } else {
                return Err(GgufError::UnexpectedEof("tensor data"));
            }
        }
        let data_len = (bytes.len() - data_offset) as u64;
        if check_tensor_ranges {
            for t in &tensors {
                let end = t
                    .offset
                    .checked_add(t.byte_len)
                    .ok_or_else(|| GgufError::BadTensorShape(t.name.clone()))?;
                if end > data_len {
                    return Err(GgufError::UnexpectedEof("tensor data"));
                }
            }
        }

        Ok(Self {
            storage: FileStorage::Contiguous(Arc::new(Backing::from_vec(Vec::new()))),
            version,
            metadata,
            tensors,
            index,
            data_offset,
            alignment,
            shards: Vec::new(),
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Total size in bytes of the mapped/owned file storage backing this GGUF,
    /// the sum of all shard file lengths for a split GGUF, or the sum of
    /// backing buffer bytes for a virtual view.
    pub fn file_len(&self) -> u64 {
        self.storage.backing_bytes()
    }

    /// Resolve a tensor to `(backing_index, absolute_offset, byte_len)` within
    /// this file's backing buffers. For a split GGUF the backing index is the
    /// shard index; for a single file it is 0; for a virtual view it is the
    /// caller backing index.
    pub fn tensor_backing_range(&self, name: &str) -> Option<(usize, u64, u64)> {
        let &idx = self.index.get(name)?;
        let info = &self.tensors[idx];
        match &self.storage {
            FileStorage::Contiguous(_) => {
                let offset = (self.data_offset as u64).checked_add(info.offset)?;
                Some((0, offset, info.byte_len))
            }
            FileStorage::Virtual { segments, .. } => {
                let seg = segments.get(usize::try_from(info.offset).ok()?)?;
                Some((seg.buffer as usize, seg.offset, seg.len))
            }
            FileStorage::Sharded {
                shards,
                tensor_shards,
            } => {
                let shard_idx = *tensor_shards.get(idx)? as usize;
                let shard = shards.get(shard_idx)?;
                let offset = (shard.data_offset as u64).checked_add(info.offset)?;
                Some((shard_idx, offset, info.byte_len))
            }
            FileStorage::Detached { ranges, .. } => ranges.get(idx).copied(),
        }
    }

    /// The same file without the memory mappings of the files that hold tensors
    /// for which `keep` returns false. Those tensors are only available through
    /// [`GgufFile::tensor_backing_range`] and [`GgufFile::backing_path`], and
    /// [`GgufFile::tensor_bytes`] fails for them; the other tensors of such a
    /// file are copied into private memory. Files whose tensors are all kept stay
    /// mapped, and owned buffers are shared.
    ///
    /// While a file is mapped, Windows serialises unbuffered reads of it, which
    /// halves the throughput of a fast drive. Programs that keep reading tensors
    /// from the file should therefore use a detached view and drop the original.
    pub fn detached(&self, keep: impl Fn(&TensorInfo) -> bool) -> Result<Self, GgufError> {
        let mut files = self.storage.files();
        let mut ranges = Vec::with_capacity(self.tensors.len());
        for info in &self.tensors {
            ranges.push(
                self.tensor_backing_range(&info.name)
                    .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))?,
            );
        }
        for (info, range) in self.tensors.iter().zip(&ranges) {
            let file = files
                .get_mut(range.0)
                .ok_or_else(|| GgufError::BackingRange {
                    name: info.name.clone(),
                })?;
            if file.path.is_some() && !keep(info) {
                file.backing = None;
            }
        }
        let sources = self
            .tensors
            .iter()
            .zip(&ranges)
            .map(|(info, range)| {
                (files[range.0].backing.is_none() && keep(info))
                    .then(|| Ok((info.name.as_str(), self.tensor_bytes_of(info)?)))
                    .transpose()
            })
            .collect::<Result<Vec<_>, GgufError>>()?;
        let copies = copy_parallel(&sources)?;
        Ok(Self {
            storage: FileStorage::Detached {
                files,
                ranges,
                copies,
            },
            version: self.version,
            metadata: self.metadata.clone(),
            tensors: self.tensors.clone(),
            index: self.index.clone(),
            data_offset: self.data_offset,
            alignment: self.alignment,
            shards: self.shards.clone(),
        })
    }

    /// Path of backing `index` (see [`GgufFile::tensor_backing_range`]), or
    /// `None` when that backing is an owned buffer or does not exist.
    pub fn backing_path(&self, index: usize) -> Option<&Path> {
        let backing = match &self.storage {
            FileStorage::Contiguous(backing) => (index == 0).then_some(backing),
            FileStorage::Virtual { buffers, .. } => buffers.get(index),
            FileStorage::Sharded { shards, .. } => shards.get(index).map(|s| &s.backing),
            FileStorage::Detached { files, .. } => return files.get(index)?.path.as_deref(),
        };
        backing?.path()
    }

    /// Start of the tensor data section. For a split GGUF this is shard 0's
    /// data offset; each tensor's bytes live in its own shard (see
    /// [`GgufFile::shards`] and [`GgufFile::tensor_backing_range`]).
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    pub fn metadata(&self) -> &BTreeMap<String, Value> {
        &self.metadata
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| v.as_str())
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.get(key)
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(|v| v.as_u64())
    }

    pub fn get_i32(&self, key: &str) -> Option<i32> {
        self.get(key)
            .and_then(|v| v.as_i64())
            .and_then(|v| i32::try_from(v).ok())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(|v| v.as_f32())
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(|v| v.as_bool())
    }

    pub fn get_array(&self, key: &str) -> Option<&[Value]> {
        self.get(key).and_then(|v| v.as_array())
    }

    /// `general.architecture`, e.g. `"qwen3"` or `"llama"`.
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// Look up `<architecture>.<suffix>` in the metadata.
    pub fn arch_get(&self, suffix: &str) -> Option<&Value> {
        let arch = self.architecture()?;
        let key = format!("{arch}.{suffix}");
        self.get(&key)
    }

    pub fn arch_u32(&self, suffix: &str) -> Option<u32> {
        self.arch_get(suffix)
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())
    }

    pub fn arch_u64(&self, suffix: &str) -> Option<u64> {
        self.arch_get(suffix).and_then(|v| v.as_u64())
    }

    pub fn arch_f32(&self, suffix: &str) -> Option<f32> {
        self.arch_get(suffix).and_then(|v| v.as_f32())
    }

    pub fn arch_bool(&self, suffix: &str) -> Option<bool> {
        self.arch_get(suffix).and_then(|v| v.as_bool())
    }

    pub fn arch_str(&self, suffix: &str) -> Option<&str> {
        self.arch_get(suffix).and_then(|v| v.as_str())
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }

    /// Raw bytes for one tensor.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
        let info = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        self.tensor_bytes_of(info)
    }

    pub fn tensor_bytes_of(&self, info: &TensorInfo) -> Result<&[u8], GgufError> {
        match &self.storage {
            FileStorage::Contiguous(backing) => {
                let offset = usize::try_from(info.offset)
                    .map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
                let len = usize::try_from(info.byte_len)
                    .map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
                let start = self
                    .data_offset
                    .checked_add(offset)
                    .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))?;
                backing
                    .as_slice()
                    .get(start..end)
                    .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))
            }
            FileStorage::Virtual { buffers, segments } => {
                let idx = usize::try_from(info.offset)
                    .map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
                let seg = segments.get(idx).ok_or_else(|| GgufError::BackingRange {
                    name: info.name.clone(),
                })?;
                if seg.len != info.byte_len {
                    return Err(GgufError::BackingRange {
                        name: info.name.clone(),
                    });
                }
                let backing =
                    buffers
                        .get(seg.buffer as usize)
                        .ok_or_else(|| GgufError::BackingRange {
                            name: info.name.clone(),
                        })?;
                let start = usize::try_from(seg.offset).map_err(|_| GgufError::BackingRange {
                    name: info.name.clone(),
                })?;
                let len = usize::try_from(seg.len).map_err(|_| GgufError::BackingRange {
                    name: info.name.clone(),
                })?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| GgufError::BackingRange {
                        name: info.name.clone(),
                    })?;
                backing
                    .as_slice()
                    .get(start..end)
                    .ok_or_else(|| GgufError::BackingRange {
                        name: info.name.clone(),
                    })
            }
            FileStorage::Sharded {
                shards,
                tensor_shards,
            } => {
                let idx = *self
                    .index
                    .get(&info.name)
                    .ok_or_else(|| GgufError::TensorNotFound(info.name.clone()))?;
                let shard_idx = *tensor_shards
                    .get(idx)
                    .ok_or_else(|| GgufError::BackingRange {
                        name: info.name.clone(),
                    })? as usize;
                let shard = shards
                    .get(shard_idx)
                    .ok_or_else(|| GgufError::BackingRange {
                        name: info.name.clone(),
                    })?;
                let offset = usize::try_from(info.offset)
                    .map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
                let len = usize::try_from(info.byte_len)
                    .map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
                let start = shard
                    .data_offset
                    .checked_add(offset)
                    .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))?;
                shard
                    .backing
                    .as_slice()
                    .get(start..end)
                    .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))
            }
            FileStorage::Detached {
                files,
                ranges,
                copies,
            } => {
                let idx = *self
                    .index
                    .get(&info.name)
                    .ok_or_else(|| GgufError::TensorNotFound(info.name.clone()))?;
                if let Some(copy) = copies.get(idx).and_then(Option::as_deref) {
                    return Ok(copy);
                }
                let &(file, offset, len) =
                    ranges.get(idx).ok_or_else(|| GgufError::BackingRange {
                        name: info.name.clone(),
                    })?;
                let backing = files
                    .get(file)
                    .and_then(|file| file.backing.as_deref())
                    .ok_or_else(|| GgufError::TensorReleased(info.name.clone()))?;
                usize::try_from(offset)
                    .ok()
                    .zip(usize::try_from(len).ok())
                    .and_then(|(start, len)| backing.as_slice().get(start..start.checked_add(len)?))
                    .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))
            }
        }
    }

    /// Dequantize a full tensor to f32.
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, GgufError> {
        let info = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let bytes = self.tensor_bytes_of(info)?;
        let numel = usize::try_from(info.numel)
            .map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
        Ok(dequantize_tensor(info.ty, bytes, numel)?)
    }

    /// Dequantize one row (0-based, along `ne1..` dimensions) of a matrix tensor.
    pub fn tensor_row_f32(&self, name: &str, row: usize) -> Result<Vec<f32>, GgufError> {
        let info = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let cols = usize::try_from(info.cols())
            .map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
        let bs = info.ty.block_size();
        let ts = info.ty.type_size();
        if cols % bs != 0 {
            return Err(QuantError::MisalignedRow {
                ty: info.ty,
                len: cols,
                block: bs,
            }
            .into());
        }
        let row_bytes = (cols / bs)
            .checked_mul(ts)
            .ok_or_else(|| QuantError::SizeOverflow {
                ty: info.ty,
                numel: cols as u64,
            })?;
        let bytes = self.tensor_bytes_of(info)?;
        let start = row
            .checked_mul(row_bytes)
            .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))?;
        let row_bytes = bytes
            .get(start..end)
            .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))?;
        let mut out = vec![0f32; cols];
        dequantize_row(info.ty, row_bytes, &mut out)?;
        Ok(out)
    }

    /// Look up a matrix tensor and return `(info, raw_bytes, rows, cols)`.
    pub fn matrix(&self, name: &str) -> Result<(&TensorInfo, &[u8], usize, usize), GgufError> {
        let info = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        if info.dims.len() < 2 {
            return Err(GgufError::NotMatrix(name.to_string()));
        }
        let bytes = self.tensor_bytes_of(info)?;
        let rows = usize::try_from(info.rows())
            .map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
        let cols = usize::try_from(info.cols())
            .map_err(|_| GgufError::BadTensorShape(info.name.clone()))?;
        Ok((info, bytes, rows, cols))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::GgufBuilder;

    #[test]
    fn roundtrip_metadata_and_tensors() {
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("llama.block_count", Value::U32(2));
        b.add_metadata("llama.rope.freq_base", Value::F32(10000.0));
        b.add_metadata("test.flag", Value::Bool(true));
        b.add_metadata(
            "tokenizer.ggml.tokens",
            Value::Array {
                ty: 8,
                values: vec![
                    Value::String("a".into()),
                    Value::String("b".into()),
                    Value::String("c".into()),
                ],
            },
        );
        // 2x3 f32 matrix: [2, 3] in ggml order (ne0 = 2, ne1 = 3)
        let data: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
        b.add_tensor("weight", &[2, 3], GgmlType::F32, data.clone());
        let bytes = b.build().unwrap();
        let f = GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(f.version(), 3);
        assert_eq!(f.architecture(), Some("llama"));
        assert_eq!(f.arch_u32("block_count"), Some(2));
        assert!((f.arch_f32("rope.freq_base").unwrap() - 10000.0).abs() < 1e-6);
        assert_eq!(f.get_bool("test.flag"), Some(true));
        let tokens = f
            .get("tokenizer.ggml.tokens")
            .unwrap()
            .as_string_array()
            .unwrap();
        assert_eq!(tokens, vec!["a", "b", "c"]);
        let info = f.tensor("weight").unwrap();
        assert_eq!(info.dims, vec![2, 3]);
        assert_eq!(info.rows(), 3);
        assert_eq!(info.cols(), 2);
        assert_eq!(f.tensor_bytes("weight").unwrap(), &data[..]);
        let vals = f.tensor_f32("weight").unwrap();
        assert_eq!(vals, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let row = f.tensor_row_f32("weight", 2).unwrap();
        assert_eq!(row, vec![4.0, 5.0]);
    }

    #[test]
    fn open_header_only_reads_header_of_truncated_file_without_payload_validation() {
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("general.name", Value::String("header-only".into()));
        let data: Vec<u8> = (0..32u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        b.add_tensor("weight", &[32], GgmlType::F32, data);
        let mut bytes = b.build().unwrap();
        // Keep the header/tensor directory plus only 16 bytes of the 128-byte payload.
        bytes.truncate(bytes.len() - 128 + 16);
        let path =
            std::env::temp_dir().join(format!("loki-gguf-header-only-{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let open_result = GgufFile::open(&path);
        let header = GgufFile::open_header_only(&path);
        let _ = std::fs::remove_file(&path);
        assert!(
            open_result.is_err(),
            "full open must reject truncated payload"
        );
        let header = header.expect("header-only parse");
        assert_eq!(header.architecture(), Some("llama"));
        assert_eq!(header.get_str("general.name"), Some("header-only"));
        let info = header.tensor("weight").expect("tensor descriptor");
        assert_eq!(info.dims, vec![32]);
        assert_eq!(info.ty, GgmlType::F32);
        assert_eq!(info.byte_len, 128);
        assert_eq!(header.file_len(), bytes.len() as u64);
        assert!(header.tensor_bytes("weight").is_err());
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let truncated = bytes[..6].to_vec();
        assert!(matches!(
            GgufFile::from_bytes(truncated),
            Err(GgufError::UnexpectedEof(_))
        ));
        let f = GgufFile::from_bytes(bytes).unwrap();
        assert!(f.tensors().is_empty());
        let mut bad = b"XXXX".to_vec();
        bad.extend_from_slice(&[0u8; 20]);
        assert!(matches!(
            GgufFile::from_bytes(bad),
            Err(GgufError::InvalidMagic(_))
        ));
    }

    #[test]
    fn rejects_tensor_overflow() {
        let mut b = GgufBuilder::new();
        b.add_tensor("t", &[32], GgmlType::Q4_0, vec![0u8; 18]);
        let mut bytes = b.build().unwrap();
        // Corrupt the tensor offset to point past the end.
        // Header: 4 magic + 4 version + 8 tcount + 8 kvcount = 24; tensor name len 8 + "t" (1) + n_dims 4 + dims 8 + type 4 = 25 -> offset at 24 + 25 = 49
        bytes[49..57].copy_from_slice(&1_000_000u64.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(bytes),
            Err(GgufError::UnexpectedEof("tensor data"))
        ));
    }

    fn synthetic_tensor_header(dims: &[u64], ty: GgmlType) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes()); // tensor count
        bytes.extend_from_slice(&0u64.to_le_bytes()); // metadata count
        bytes.extend_from_slice(&1u64.to_le_bytes()); // name length
        bytes.push(b't');
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            bytes.extend_from_slice(&d.to_le_bytes());
        }
        bytes.extend_from_slice(&ty.id().to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor offset
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        bytes
    }

    #[test]
    fn rejects_overflowing_tensor_sizes() {
        // 2^61 * 2 f32 values = 2^64 bytes, which wraps to 0 without checked math.
        let bytes = synthetic_tensor_header(&[1 << 61, 2], GgmlType::F32);
        match GgufFile::from_bytes(bytes) {
            Err(GgufError::Quant(QuantError::SizeOverflow { ty, numel })) => {
                assert_eq!(ty, GgmlType::F32);
                assert_eq!(numel, 1 << 62);
            }
            other => panic!("expected size overflow, got {other:?}"),
        }

        // Element-count overflow in dims is rejected before byte sizing.
        let bytes = synthetic_tensor_header(&[u64::MAX, 2], GgmlType::F16);
        assert!(matches!(
            GgufFile::from_bytes(bytes),
            Err(GgufError::BadTensorShape(_))
        ));

        // Block formats with >1 byte/value also overflow u64 byte sizes.
        let q8_numel = u64::MAX - (u64::MAX % GgmlType::Q8_0.block_size() as u64);
        let bytes = synthetic_tensor_header(&[q8_numel], GgmlType::Q8_0);
        assert!(matches!(
            GgufFile::from_bytes(bytes),
            Err(GgufError::Quant(QuantError::SizeOverflow {
                ty: GgmlType::Q8_0,
                ..
            }))
        ));

        // F64 with overflowing byte size.
        let bytes = synthetic_tensor_header(&[1 << 61], GgmlType::F64);
        assert!(matches!(
            GgufFile::from_bytes(bytes),
            Err(GgufError::Quant(QuantError::SizeOverflow {
                ty: GgmlType::F64,
                ..
            }))
        ));
    }

    #[test]
    fn builder_refuses_overflowing_tensor_shapes() {
        let mut b = GgufBuilder::new();
        b.add_tensor("huge", &[1 << 61, 2], GgmlType::F32, Vec::new());
        assert!(matches!(
            b.build(),
            Err(GgufError::Quant(QuantError::SizeOverflow {
                ty: GgmlType::F32,
                ..
            }))
        ));

        let mut b = GgufBuilder::new();
        b.add_tensor("huge", &[u64::MAX, 2], GgmlType::F16, Vec::new());
        assert!(matches!(b.build(), Err(GgufError::BadTensorShape(_))));
    }

    fn virtual_metadata(arch: &str) -> BTreeMap<String, Value> {
        let mut md = BTreeMap::new();
        md.insert(
            "general.architecture".to_string(),
            Value::String(arch.to_string()),
        );
        md.insert("general.name".to_string(), Value::String("virtual".into()));
        md.insert(format!("{arch}.block_count"), Value::U32(1));
        md
    }

    #[test]
    fn virtual_view_matches_contiguous_gguf_semantics() {
        // Build an equivalent contiguous GGUF with the builder, then a virtual
        // view over separate backing buffers and compare every accessor.
        let f32_a: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        let f32_a_bytes: Vec<u8> = f32_a.iter().flat_map(|v| v.to_le_bytes()).collect();
        // 2x3 f32 matrix in ggml order [ne0=2, ne1=3] (3 rows of 2 f32).
        let f32_b: Vec<f32> = (0..6).map(|i| (i as f32) - 2.0).collect();
        let f32_b_bytes: Vec<u8> = f32_b.iter().flat_map(|v| v.to_le_bytes()).collect();
        // 64 f32 values -> Q8_0 (2 blocks, 68 bytes).
        let q8_src: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.125).collect();
        let q8_bytes = crate::quant_convert::encode_f32(&q8_src, GgmlType::Q8_0).unwrap();

        let mut b = GgufBuilder::new();
        for (k, v) in virtual_metadata("llama") {
            b.add_metadata(k, v);
        }
        b.add_metadata(
            "custom.array",
            Value::Array {
                ty: 6,
                values: vec![Value::F32(1.0), Value::F32(2.0)],
            },
        );
        b.add_tensor("a", &[12], GgmlType::F32, f32_a_bytes.clone());
        b.add_tensor("b", &[2, 3], GgmlType::F32, f32_b_bytes.clone());
        b.add_tensor("q", &[64], GgmlType::Q8_0, q8_bytes.clone());
        let contiguous = GgufFile::from_bytes(b.build().unwrap()).unwrap();

        // Virtual view: buffer 0 holds tensor `a` plus an unrelated prefix; buffer 1
        // is a memory-mapped temp file holding `b` and `q` back to back.
        let prefix = [0xAAu8; 5];
        let mut buf0 = prefix.to_vec();
        buf0.extend_from_slice(&f32_a_bytes);
        let tmp = std::env::temp_dir().join(format!("loki-virtual-{}.bin", std::process::id()));
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&f32_b_bytes);
        file_bytes.extend_from_slice(&q8_bytes);
        std::fs::write(&tmp, &file_bytes).unwrap();
        let mapped = Backing::open(&tmp).unwrap();
        std::fs::remove_file(&tmp).unwrap();

        let mut md = virtual_metadata("llama");
        md.insert(
            "custom.array".to_string(),
            Value::Array {
                ty: 6,
                values: vec![Value::F32(1.0), Value::F32(2.0)],
            },
        );
        let virtual_view = GgufFile::from_virtual(
            vec![Backing::from_vec(buf0), mapped],
            md,
            vec![
                VirtualTensorSpec {
                    name: "a".into(),
                    dims: vec![12],
                    ty: GgmlType::F32,
                    data: VirtualTensorData::Range {
                        buffer: 0,
                        offset: prefix.len() as u64,
                        len: f32_a_bytes.len() as u64,
                    },
                },
                VirtualTensorSpec {
                    name: "b".into(),
                    dims: vec![2, 3],
                    ty: GgmlType::F32,
                    data: VirtualTensorData::Range {
                        buffer: 1,
                        offset: 0,
                        len: f32_b_bytes.len() as u64,
                    },
                },
                VirtualTensorSpec {
                    name: "q".into(),
                    dims: vec![64],
                    ty: GgmlType::Q8_0,
                    data: VirtualTensorData::Range {
                        buffer: 1,
                        offset: f32_b_bytes.len() as u64,
                        len: q8_bytes.len() as u64,
                    },
                },
            ],
        )
        .unwrap();

        assert!(virtual_view.is_virtual());
        assert!(!contiguous.is_virtual());
        assert_eq!(virtual_view.version(), 3);
        assert_eq!(virtual_view.alignment(), 1);
        assert_eq!(virtual_view.data_offset(), 0);
        assert_eq!(
            virtual_view.file_len(),
            (prefix.len() + f32_a_bytes.len() + f32_b_bytes.len() + q8_bytes.len()) as u64
        );
        assert_eq!(virtual_view.metadata(), contiguous.metadata());
        assert_eq!(virtual_view.architecture(), Some("llama"));
        assert_eq!(virtual_view.arch_u32("block_count"), Some(1));
        assert_eq!(
            virtual_view.tensor_names().collect::<Vec<_>>(),
            contiguous.tensor_names().collect::<Vec<_>>()
        );

        for name in ["a", "b", "q"] {
            let v = virtual_view.tensor(name).unwrap();
            let c = contiguous.tensor(name).unwrap();
            assert_eq!(v.dims, c.dims);
            assert_eq!(v.ty, c.ty);
            assert_eq!(v.numel, c.numel);
            assert_eq!(v.byte_len, c.byte_len);
            assert_eq!(v.rows(), c.rows());
            assert_eq!(v.cols(), c.cols());
            assert_eq!(
                virtual_view.tensor_bytes(name).unwrap(),
                contiguous.tensor_bytes(name).unwrap()
            );
            assert_eq!(
                virtual_view.tensor_bytes_of(v).unwrap(),
                contiguous.tensor_bytes_of(c).unwrap()
            );
            assert_eq!(
                virtual_view.tensor_f32(name).unwrap(),
                contiguous.tensor_f32(name).unwrap()
            );
        }
        for row in 0..3 {
            assert_eq!(
                virtual_view.tensor_row_f32("b", row).unwrap(),
                contiguous.tensor_row_f32("b", row).unwrap()
            );
        }
        let (vi, vb, vr, vc) = virtual_view.matrix("b").unwrap();
        let (ci, cb, cr, cc) = contiguous.matrix("b").unwrap();
        assert_eq!((vi.dims.clone(), vr, vc), (ci.dims.clone(), cr, cc));
        assert_eq!(vb, cb);
        // Q8_0 matrix/row through the virtual path.
        assert_eq!(virtual_view.tensor_row_f32("q", 0).unwrap().len(), 64);
        assert!(matches!(
            virtual_view.matrix("a"),
            Err(GgufError::NotMatrix(_))
        ));
        assert!(matches!(
            virtual_view.tensor_bytes("missing"),
            Err(GgufError::TensorNotFound(_))
        ));
    }

    #[test]
    fn virtual_view_accepts_owned_payloads_and_quant_rows() {
        // Owned tensor data lives in implicit backing buffers; rows/matrix on a
        // Q4_0 2-D matrix still dequantize through the shared path.
        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 20.0) * 0.25).collect();
        let q4 = crate::quant_convert::encode_f32(&src, GgmlType::Q4_0).unwrap();
        let mut md = BTreeMap::new();
        md.insert(
            "general.architecture".to_string(),
            Value::String("qwen2".into()),
        );
        let f = GgufFile::from_virtual(
            Vec::new(),
            md,
            vec![
                VirtualTensorSpec {
                    name: "m".into(),
                    dims: vec![32, 2],
                    ty: GgmlType::Q4_0,
                    data: VirtualTensorData::Owned(q4.clone()),
                },
                VirtualTensorSpec {
                    name: "v".into(),
                    dims: vec![2],
                    ty: GgmlType::F32,
                    data: VirtualTensorData::Owned(8u64.to_le_bytes().to_vec()),
                },
            ],
        )
        .unwrap();
        assert_eq!(f.file_len(), (q4.len() + 8) as u64);
        assert_eq!(f.tensor_bytes("m").unwrap(), &q4[..]);
        let row0 = f.tensor_row_f32("m", 0).unwrap();
        let row1 = f.tensor_row_f32("m", 1).unwrap();
        assert_eq!(row0.len(), 32);
        assert_eq!(row1.len(), 32);
        let reference = dequantize_tensor(GgmlType::Q4_0, &q4, 64).unwrap();
        assert_eq!(row0, reference[..32]);
        assert_eq!(row1, reference[32..]);
        let (_, bytes, rows, cols) = f.matrix("m").unwrap();
        assert_eq!((rows, cols, bytes.len()), (2, 32, q4.len()));
        assert!(matches!(
            f.tensor_row_f32("m", 2),
            Err(GgufError::BadTensorShape(_))
        ));
    }

    #[test]
    fn virtual_view_validation_errors() {
        let md = virtual_metadata("llama");
        // Missing/blank architecture.
        let mut no_arch = md.clone();
        no_arch.remove("general.architecture");
        assert!(matches!(
            GgufFile::from_virtual(Vec::new(), no_arch, Vec::new()),
            Err(GgufError::MissingArchitecture)
        ));
        let mut empty_arch = md.clone();
        empty_arch.insert(
            "general.architecture".to_string(),
            Value::String(String::new()),
        );
        assert!(matches!(
            GgufFile::from_virtual(Vec::new(), empty_arch, Vec::new()),
            Err(GgufError::MissingArchitecture)
        ));

        // Duplicate tensor names.
        let owned = |name: &str| VirtualTensorSpec {
            name: name.into(),
            dims: vec![4],
            ty: GgmlType::F32,
            data: VirtualTensorData::Owned(vec![0u8; 16]),
        };
        assert!(matches!(
            GgufFile::from_virtual(Vec::new(), md.clone(), vec![owned("x"), owned("x")]),
            Err(GgufError::DuplicateTensor(n)) if n == "x"
        ));

        // Payload size mismatch (owned).
        assert!(matches!(
            GgufFile::from_virtual(
                Vec::new(),
                md.clone(),
                vec![VirtualTensorSpec {
                    name: "x".into(),
                    dims: vec![4],
                    ty: GgmlType::F32,
                    data: VirtualTensorData::Owned(vec![0u8; 15]),
                }]
            ),
            Err(GgufError::VirtualSizeMismatch {
                expected: 16,
                actual: 15,
                ..
            })
        ));

        // Range bounds: buffer index out of range, offset+len overflow, end past buffer.
        let backing = Backing::from_vec(vec![0u8; 16]);
        for data in [
            VirtualTensorData::Range {
                buffer: 1,
                offset: 0,
                len: 16,
            },
            VirtualTensorData::Range {
                buffer: 0,
                offset: u64::MAX,
                len: 1,
            },
            VirtualTensorData::Range {
                buffer: 0,
                offset: 8,
                len: 16,
            },
        ] {
            assert!(matches!(
                GgufFile::from_virtual(
                    vec![Backing::from_vec(vec![0u8; 16])],
                    md.clone(),
                    vec![VirtualTensorSpec {
                        name: "x".into(),
                        dims: vec![4],
                        ty: GgmlType::F32,
                        data,
                    }]
                ),
                Err(GgufError::BackingRange { .. })
            ));
        }
        // A valid slice at the exact end of a buffer succeeds, the buffer prefix/suffix
        // stays untouched.
        let ok = GgufFile::from_virtual(
            vec![backing],
            md.clone(),
            vec![VirtualTensorSpec {
                name: "x".into(),
                dims: vec![2],
                ty: GgmlType::F32,
                data: VirtualTensorData::Range {
                    buffer: 0,
                    offset: 8,
                    len: 8,
                },
            }],
        )
        .unwrap();
        assert_eq!(ok.tensor_bytes("x").unwrap(), &[0u8; 8]);

        // Shape errors: zero dims, >8 dims, overflowing numel.
        for dims in [vec![], vec![0], vec![1; 9], vec![u64::MAX, 2]] {
            assert!(matches!(
                GgufFile::from_virtual(
                    Vec::new(),
                    md.clone(),
                    vec![VirtualTensorSpec {
                        name: "bad".into(),
                        dims,
                        ty: GgmlType::F32,
                        data: VirtualTensorData::Owned(Vec::new()),
                    }]
                ),
                Err(GgufError::BadTensorShape(_))
            ));
        }
        // Misaligned quantized element count surfaces the quant error.
        assert!(matches!(
            GgufFile::from_virtual(
                Vec::new(),
                md.clone(),
                vec![VirtualTensorSpec {
                    name: "q".into(),
                    dims: vec![33],
                    ty: GgmlType::Q8_0,
                    data: VirtualTensorData::Owned(vec![0u8; 34]),
                }]
            ),
            Err(GgufError::Quant(QuantError::MisalignedRow { .. }))
        ));
        // Overflowing quantized byte size.
        assert!(matches!(
            GgufFile::from_virtual(
                Vec::new(),
                md.clone(),
                vec![VirtualTensorSpec {
                    name: "q".into(),
                    dims: vec![u64::MAX - (u64::MAX % 32)],
                    ty: GgmlType::Q8_0,
                    data: VirtualTensorData::Owned(Vec::new()),
                }]
            ),
            Err(GgufError::Quant(QuantError::SizeOverflow { .. }))
        ));

        // Empty virtual view is valid when metadata is present.
        let empty = GgufFile::from_virtual(Vec::new(), md, Vec::new()).unwrap();
        assert!(empty.is_virtual());
        assert!(empty.tensors().is_empty());
        assert_eq!(empty.file_len(), 0);
        assert_eq!(empty.version(), 3);
        assert_eq!(empty.alignment(), 1);
        assert_eq!(empty.data_offset(), 0);
    }

    #[test]
    fn backing_open_rejects_empty_file_and_maps_nonempty() {
        let dir = std::env::temp_dir().join(format!("loki-backing-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let empty = dir.join("empty.bin");
        std::fs::write(&empty, b"").unwrap();
        assert!(matches!(
            Backing::open(&empty),
            Err(GgufError::UnexpectedEof("backing"))
        ));
        let data = dir.join("data.bin");
        std::fs::write(&data, b"hello backing").unwrap();
        let b = Backing::open(&data).unwrap();
        assert_eq!(b.as_slice(), b"hello backing");
        assert_eq!(b.len(), 13);
        assert!(!b.is_empty());
        let v = Backing::from_vec(Vec::new());
        assert!(v.is_empty());
        assert_eq!(v.len(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contiguous_parse_and_error_behavior_unchanged() {
        // `from_bytes` / `open` still behave byte-identically for standard GGUF,
        // setting is_virtual() = false and preserving existing errors.
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_tensor("t", &[4], GgmlType::F32, vec![7u8; 16]);
        let bytes = b.build().unwrap();
        let f = GgufFile::from_bytes(bytes.clone()).unwrap();
        assert!(!f.is_virtual());
        assert_eq!(f.file_len(), bytes.len() as u64);
        assert_eq!(f.tensor_bytes("t").unwrap(), &[7u8; 16]);

        let path = std::env::temp_dir().join(format!("loki-contig-{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let opened = GgufFile::open(&path).unwrap();
        assert!(!opened.is_virtual());
        assert_eq!(opened.file_len(), bytes.len() as u64);
        assert_eq!(opened.data_offset(), f.data_offset());
        assert_eq!(
            opened.tensor_bytes("t").unwrap(),
            f.tensor_bytes("t").unwrap()
        );
        let _ = std::fs::remove_file(&path);

        // Existing parse errors keep their variants on the contiguous path.
        assert!(matches!(
            GgufFile::from_bytes(b"XXXX0000000000000000000000".to_vec()),
            Err(GgufError::InvalidMagic(_))
        ));
        // Duplicate names in a contiguous GGUF still follow the legacy
        // "last wins" index behavior (from_virtual rejects them instead).
        let mut dup = GgufBuilder::new();
        dup.add_metadata("general.architecture", Value::String("llama".into()));
        dup.add_tensor("d", &[1], GgmlType::F32, 1f32.to_le_bytes().to_vec());
        dup.add_tensor("d", &[1], GgmlType::F32, 2f32.to_le_bytes().to_vec());
        let parsed = GgufFile::from_bytes(dup.build().unwrap()).unwrap();
        assert_eq!(parsed.tensors().len(), 2);
        assert_eq!(parsed.tensor_f32("d").unwrap(), vec![2.0]);
    }
}
