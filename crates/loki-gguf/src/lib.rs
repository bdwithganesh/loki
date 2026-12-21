//! Reader, writer and quantization kernels for the GGUF file format (v1–v3).

pub mod builder;
pub mod quant;
pub mod quant_convert;
mod quant_simd;
#[cfg(target_arch = "x86_64")]
mod quant_simd_avx512;
pub mod quant_tables;
pub mod quantize;

pub use builder::GgufBuilder;
pub use quant::{
    dequantize_block, dequantize_row, dequantize_tensor, dot_row, f16_to_f32, f32_to_f16,
    simd_backend, simd_backend_for, tensor_byte_len, GgmlType, QuantError, SimdBackend,
};
pub use quantize::{
    quantize_gguf, IncompatibleTensor, QuantRecipe, QuantTarget, QuantizeOptions, QuantizeReport,
    TensorReport, TensorStatus,
};

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::ops::Deref;
use std::path::{Path, PathBuf};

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

/// A parsed, memory-mapped (or owned) GGUF file.
pub struct GgufFile {
    storage: Storage,
    version: u32,
    metadata: BTreeMap<String, Value>,
    tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    data_offset: usize,
    alignment: usize,
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("version", &self.version)
            .field("metadata_entries", &self.metadata.len())
            .field("tensors", &self.tensors.len())
            .field("data_offset", &self.data_offset)
            .finish()
    }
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

impl GgufFile {
    /// Memory-map and parse a GGUF file from disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let file = File::open(path.as_ref())?;
        let len = file.metadata()?.len();
        if len == 0 {
            return Err(GgufError::UnexpectedEof("header"));
        }
        // SAFETY: the mapping is read-only; concurrent external truncation is
        // undefined behaviour, as with any mmap-based reader.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut gguf = Self::parse(&mmap)?;
        // Keep the mapping alive by re-wrapping it as the storage.
        gguf.storage = Storage::Mmap(mmap);
        Ok(gguf)
    }

    /// Parse a GGUF file held in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, GgufError> {
        Self::parse(&bytes).map(|mut g| {
            // Parse borrowed from `bytes`, then move ownership in.
            g.storage = Storage::Owned(bytes);
            g
        })
    }

    fn parse(bytes: &[u8]) -> Result<Self, GgufError> {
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
        for t in &tensors {
            let end = t
                .offset
                .checked_add(t.byte_len)
                .ok_or_else(|| GgufError::BadTensorShape(t.name.clone()))?;
            if end > data_len {
                return Err(GgufError::UnexpectedEof("tensor data"));
            }
        }

        Ok(Self {
            storage: Storage::Owned(Vec::new()),
            version,
            metadata,
            tensors,
            index,
            data_offset,
            alignment,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Total size in bytes of the mapped/owned file storage backing this GGUF.
    pub fn file_len(&self) -> u64 {
        self.storage.len() as u64
    }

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
        self.storage
            .get(start..end)
            .ok_or_else(|| GgufError::BadTensorShape(info.name.clone()))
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
}
