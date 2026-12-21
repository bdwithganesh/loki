//! Restricted, safe pickle VM for PyTorch `archive/data.pkl` state dicts.
//!
//! The VM implements the protocol 0-5 opcodes needed for tensor state dicts
//! while never executing arbitrary Python: `GLOBAL`/`STACK_GLOBAL` resolve
//! only against a strict allowlist (`collections.OrderedDict`, `torch.Size`,
//! `torch._utils._rebuild_tensor_v2`/`_rebuild_tensor_v3`,
//! `torch._utils._rebuild_parameter`/`_rebuild_parameter_with_state`,
//! `_codecs.encode` with latin1 only, torch storage classes and torch dtype
//! markers). Every other global, arbitrary `REDUCE`/`BUILD`/`NEWOBJ`/`OBJ`/
//! `INST` target, extension opcode or out-of-band buffer is rejected with a
//! `FormatError::Pickle` naming the offset and reason.
//!
//! Resource limits: 50M opcodes, stack depth 1024, memo 2M entries, strings
//! and bytes 64 MiB each, 10M container items, nesting depth 64.

use std::collections::HashMap;

use crate::error::FormatError;
use crate::safetensors::SafeDType;

pub const MAX_OPS: u64 = 50_000_000;
pub const MAX_STACK: usize = 1024;
pub const MAX_MEMO: usize = 2_000_000;
pub const MAX_STR_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_CONTAINER_ITEMS: u64 = 10_000_000;
pub const MAX_DEPTH: u16 = 64;
pub const MAX_RANK: usize = 8;

fn perr(offset: usize, detail: impl Into<String>) -> FormatError {
    FormatError::Pickle {
        offset,
        detail: detail.into(),
    }
}

/// Torch storage classes allowed in persistent IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TorchStorageType {
    Float,
    Half,
    BFloat16,
    Double,
    Long,
    Int,
    Short,
    Char,
    Byte,
    Bool,
}

impl TorchStorageType {
    pub fn from_class_name(name: &str) -> Option<Self> {
        Some(match name {
            "FloatStorage" => TorchStorageType::Float,
            "HalfStorage" => TorchStorageType::Half,
            "BFloat16Storage" => TorchStorageType::BFloat16,
            "DoubleStorage" => TorchStorageType::Double,
            "LongStorage" => TorchStorageType::Long,
            "IntStorage" => TorchStorageType::Int,
            "ShortStorage" => TorchStorageType::Short,
            "CharStorage" => TorchStorageType::Char,
            "ByteStorage" => TorchStorageType::Byte,
            "BoolStorage" => TorchStorageType::Bool,
            _ => return None,
        })
    }

    pub fn class_name(self) -> &'static str {
        match self {
            TorchStorageType::Float => "FloatStorage",
            TorchStorageType::Half => "HalfStorage",
            TorchStorageType::BFloat16 => "BFloat16Storage",
            TorchStorageType::Double => "DoubleStorage",
            TorchStorageType::Long => "LongStorage",
            TorchStorageType::Int => "IntStorage",
            TorchStorageType::Short => "ShortStorage",
            TorchStorageType::Char => "CharStorage",
            TorchStorageType::Byte => "ByteStorage",
            TorchStorageType::Bool => "BoolStorage",
        }
    }

    pub fn dtype(self) -> SafeDType {
        match self {
            TorchStorageType::Float => SafeDType::F32,
            TorchStorageType::Half => SafeDType::F16,
            TorchStorageType::BFloat16 => SafeDType::BF16,
            TorchStorageType::Double => SafeDType::F64,
            TorchStorageType::Long => SafeDType::I64,
            TorchStorageType::Int => SafeDType::I32,
            TorchStorageType::Short => SafeDType::I16,
            TorchStorageType::Char => SafeDType::I8,
            TorchStorageType::Byte => SafeDType::U8,
            TorchStorageType::Bool => SafeDType::Bool,
        }
    }

    pub fn elem_size(self) -> u64 {
        self.dtype().size()
    }
}

/// Torch dtype markers (`torch.float32`, ...) allowed in `_rebuild_tensor_v3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TorchDTypeMarker {
    Float32,
    Float16,
    BFloat16,
    Float64,
    Int64,
    Int32,
    Int16,
    Int8,
    UInt8,
    Bool,
}

impl TorchDTypeMarker {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "float32" => TorchDTypeMarker::Float32,
            "float16" => TorchDTypeMarker::Float16,
            "bfloat16" => TorchDTypeMarker::BFloat16,
            "float64" => TorchDTypeMarker::Float64,
            "int64" => TorchDTypeMarker::Int64,
            "int32" => TorchDTypeMarker::Int32,
            "int16" => TorchDTypeMarker::Int16,
            "int8" => TorchDTypeMarker::Int8,
            "uint8" => TorchDTypeMarker::UInt8,
            "bool" => TorchDTypeMarker::Bool,
            _ => return None,
        })
    }

    pub fn dtype(self) -> SafeDType {
        match self {
            TorchDTypeMarker::Float32 => SafeDType::F32,
            TorchDTypeMarker::Float16 => SafeDType::F16,
            TorchDTypeMarker::BFloat16 => SafeDType::BF16,
            TorchDTypeMarker::Float64 => SafeDType::F64,
            TorchDTypeMarker::Int64 => SafeDType::I64,
            TorchDTypeMarker::Int32 => SafeDType::I32,
            TorchDTypeMarker::Int16 => SafeDType::I16,
            TorchDTypeMarker::Int8 => SafeDType::I8,
            TorchDTypeMarker::UInt8 => SafeDType::U8,
            TorchDTypeMarker::Bool => SafeDType::Bool,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            TorchDTypeMarker::Float32 => "torch.float32",
            TorchDTypeMarker::Float16 => "torch.float16",
            TorchDTypeMarker::BFloat16 => "torch.bfloat16",
            TorchDTypeMarker::Float64 => "torch.float64",
            TorchDTypeMarker::Int64 => "torch.int64",
            TorchDTypeMarker::Int32 => "torch.int32",
            TorchDTypeMarker::Int16 => "torch.int16",
            TorchDTypeMarker::Int8 => "torch.int8",
            TorchDTypeMarker::UInt8 => "torch.uint8",
            TorchDTypeMarker::Bool => "torch.bool",
        }
    }
}

/// Persistent storage reference `('storage', storage_type, key, location, numel)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageRef {
    pub storage_type: TorchStorageType,
    pub key: String,
    pub location: String,
    pub numel: u64,
}

/// Tensor reconstructed by `_rebuild_tensor_v2`/`_rebuild_tensor_v3`.
#[derive(Debug, Clone, PartialEq)]
pub struct PickleTensor {
    pub storage: StorageRef,
    pub storage_offset: i64,
    /// Shape in PyTorch order (may contain zeros; rejected by the container layer).
    pub shape: Vec<i64>,
    /// Strides in elements (may be arbitrary; validated by the container layer).
    pub stride: Vec<i64>,
    pub dtype: SafeDType,
}

/// Result of parsing a state-dict pickle.
#[derive(Debug, Clone, Default)]
pub struct ParsedStateDict {
    pub entries: Vec<(String, PickleTensor)>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Global {
    OrderedDict,
    TorchSize,
    RebuildTensorV2,
    RebuildTensorV3,
    RebuildParameter,
    RebuildParameterWithState,
    CodecsEncode,
    StorageType(TorchStorageType),
    DType(TorchDTypeMarker),
}

impl Global {
    fn display(&self) -> String {
        match self {
            Global::OrderedDict => "collections.OrderedDict".into(),
            Global::TorchSize => "torch.Size".into(),
            Global::RebuildTensorV2 => "torch._utils._rebuild_tensor_v2".into(),
            Global::RebuildTensorV3 => "torch._utils._rebuild_tensor_v3".into(),
            Global::RebuildParameter => "torch._utils._rebuild_parameter".into(),
            Global::RebuildParameterWithState => {
                "torch._utils._rebuild_parameter_with_state".into()
            }
            Global::CodecsEncode => "_codecs.encode".into(),
            Global::StorageType(t) => format!("torch.{}", t.class_name()),
            Global::DType(d) => d.name().into(),
        }
    }
}

fn resolve_global(module: &str, name: &str) -> Result<Global, String> {
    Ok(match (module, name) {
        ("collections", "OrderedDict") => Global::OrderedDict,
        ("torch", "Size") => Global::TorchSize,
        ("torch._utils", "_rebuild_tensor_v2") => Global::RebuildTensorV2,
        ("torch._utils", "_rebuild_tensor_v3") => Global::RebuildTensorV3,
        ("torch._utils", "_rebuild_parameter") => Global::RebuildParameter,
        ("torch._utils", "_rebuild_parameter_with_state") => Global::RebuildParameterWithState,
        ("_codecs", "encode") => Global::CodecsEncode,
        ("torch", n) => {
            if let Some(t) = TorchStorageType::from_class_name(n) {
                Global::StorageType(t)
            } else if let Some(d) = TorchDTypeMarker::from_name(n) {
                Global::DType(d)
            } else if n.ends_with("Storage") {
                return Err(format!(
                    "disallowed pickle global 'torch.{n}': unsupported storage class"
                ));
            } else {
                return Err(format!("disallowed pickle global 'torch.{n}'"));
            }
        }
        ("torch._utils", "_rebuild_qtensor") => {
            return Err(
                "disallowed pickle global 'torch._utils._rebuild_qtensor': quantized tensors are not supported"
                    .into(),
            )
        }
        _ => {
            return Err(format!(
                "disallowed pickle global '{module}.{name}' (not in the allowlist)"
            ))
        }
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum KeyKey {
    Str(String),
    Int(i64),
    Bool(bool),
    Bytes(Vec<u8>),
    Float(u64),
    Tuple(Vec<KeyKey>),
}

impl KeyKey {
    fn of(v: &Value) -> Option<Self> {
        Some(match v {
            Value::Str(s) => KeyKey::Str(s.clone()),
            Value::Int(i) => KeyKey::Int(*i),
            Value::Bool(b) => KeyKey::Bool(*b),
            Value::Bytes(b) => KeyKey::Bytes(b.clone()),
            Value::Float(f) => KeyKey::Float(f.to_bits()),
            Value::Tuple(items) => {
                KeyKey::Tuple(items.iter().map(KeyKey::of).collect::<Option<Vec<_>>>()?)
            }
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
struct Mapping {
    items: Vec<(Value, Value)>,
    index: HashMap<KeyKey, usize>,
}

impl Mapping {
    fn insert(&mut self, key: Value, value: Value, offset: usize) -> Result<(), FormatError> {
        if let Some(k) = KeyKey::of(&key) {
            if self.index.contains_key(&k) {
                return Err(perr(
                    offset,
                    format!("duplicate mapping key {}", describe_key(&key)),
                ));
            }
            let idx = self.items.len();
            self.index.insert(k, idx);
        }
        self.items.push((key, value));
        Ok(())
    }
}

fn describe_key(key: &Value) -> String {
    match key {
        Value::Str(s) => format!("'{s}'"),
        Value::Int(i) => i.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Bytes(b) => format!("<bytes len {}>", b.len()),
        other => format!("<{}>", value_kind(other)),
    }
}

fn value_kind(v: &Value) -> &'static str {
    match v {
        Value::None => "None",
        Value::Bool(_) => "bool",
        Value::Int(_) => "int",
        Value::Float(_) => "float",
        Value::Str(_) => "str",
        Value::Bytes(_) => "bytes",
        Value::Tuple(_) => "tuple",
        Value::List(_) => "list",
        Value::Dict(_) => "dict",
        Value::OrderedDict(_) => "OrderedDict",
        Value::Set(_) => "set",
        Value::Global(_) => "global",
        Value::StorageRef(_) => "StorageRef",
        Value::Tensor(_) => "Tensor",
        Value::PersistentId(_) => "PersistentId",
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Dict(Mapping),
    OrderedDict(Mapping),
    Set(Vec<Value>),
    Global(Global),
    StorageRef(StorageRef),
    Tensor(PickleTensor),
    PersistentId(String),
}

#[derive(Debug, Clone)]
struct StackVal {
    value: Value,
    depth: u16,
}

struct Vm<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<StackVal>,
    marks: Vec<usize>,
    memo: Vec<Option<StackVal>>,
    ops: u64,
    max_ops: u64,
    container_items: u64,
    op_offset: usize,
}

fn bump_depth(children_max: u16, own: u16, offset: usize) -> Result<u16, FormatError> {
    let d = children_max.saturating_add(own);
    if d > MAX_DEPTH {
        return Err(perr(
            offset,
            format!("pickle nesting depth exceeds limit {MAX_DEPTH}"),
        ));
    }
    Ok(d)
}

impl<'a> Vm<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: Vec::new(),
            ops: 0,
            max_ops: MAX_OPS,
            container_items: 0,
            op_offset: 0,
        }
    }

    fn err(&self, detail: impl Into<String>) -> FormatError {
        perr(self.op_offset, detail)
    }

    fn read_u8(&mut self) -> Result<u8, FormatError> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| self.err("unexpected end of pickle data"))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], FormatError> {
        let start = self.pos;
        let end = start
            .checked_add(n)
            .ok_or_else(|| self.err("pickle field length overflow"))?;
        let slice = self
            .data
            .get(start..end)
            .ok_or_else(|| self.err(format!("unexpected end of pickle data reading {n} bytes")))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, FormatError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, FormatError> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_line(&mut self) -> Result<&'a [u8], FormatError> {
        let start = self.pos;
        let rest = &self.data[start..];
        let nl = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| self.err("unterminated text line in pickle"))?;
        if nl > 1024 * 1024 {
            return Err(self.err("pickle text line exceeds 1 MiB limit"));
        }
        self.pos = start + nl + 1;
        Ok(&rest[..nl])
    }

    fn line_str(&mut self, what: &str) -> Result<String, FormatError> {
        let line = self.read_line()?;
        std::str::from_utf8(line)
            .map(str::to_string)
            .map_err(|_| self.err(format!("{what} is not valid UTF-8")))
    }

    fn len_to_usize(&self, len: u64, what: &str) -> Result<usize, FormatError> {
        if len > MAX_STR_BYTES as u64 {
            return Err(self.err(format!("{what} length {len} exceeds limit {MAX_STR_BYTES}")));
        }
        usize::try_from(len).map_err(|_| self.err(format!("{what} length does not fit in memory")))
    }

    fn bytes_payload(&mut self, len: u64, what: &str) -> Result<Vec<u8>, FormatError> {
        let n = self.len_to_usize(len, what)?;
        Ok(self.read_exact(n)?.to_vec())
    }

    fn unicode_payload(&mut self, len: u64, what: &str) -> Result<String, FormatError> {
        let n = self.len_to_usize(len, what)?;
        let bytes = self.read_exact(n)?;
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|_| self.err(format!("{what} is not valid UTF-8")))
    }

    fn push(&mut self, value: Value, depth: u16) -> Result<(), FormatError> {
        if self.stack.len() >= MAX_STACK {
            return Err(self.err(format!("pickle stack exceeds limit {MAX_STACK}")));
        }
        let depth = bump_depth(depth, 0, self.op_offset)?;
        self.stack.push(StackVal { value, depth });
        Ok(())
    }

    fn push_container(&mut self, value: Value, child_depth: u16) -> Result<(), FormatError> {
        // One extra level for the container itself.
        let depth = bump_depth(child_depth, 1, self.op_offset)?;
        self.push(value, depth)
    }

    fn pop(&mut self) -> Result<StackVal, FormatError> {
        self.stack
            .pop()
            .ok_or_else(|| self.err("pickle stack underflow"))
    }

    fn pop_mark(&mut self) -> Result<Vec<StackVal>, FormatError> {
        let mark = self
            .marks
            .pop()
            .ok_or_else(|| self.err("pickle MARK not found on instruction stack"))?;
        if mark > self.stack.len() {
            return Err(self.err("corrupt pickle MARK stack"));
        }
        Ok(self.stack.split_off(mark))
    }

    fn add_container_items(&mut self, n: u64) -> Result<(), FormatError> {
        self.container_items = self
            .container_items
            .checked_add(n)
            .ok_or_else(|| self.err("pickle container item count overflow"))?;
        if self.container_items > MAX_CONTAINER_ITEMS {
            return Err(self.err(format!(
                "pickle container items exceed limit {MAX_CONTAINER_ITEMS}"
            )));
        }
        Ok(())
    }

    fn memo_put(&mut self, index: usize) -> Result<(), FormatError> {
        if index >= MAX_MEMO {
            return Err(self.err(format!(
                "pickle memo index {index} exceeds limit {MAX_MEMO}"
            )));
        }
        let top = self
            .stack
            .last()
            .cloned()
            .ok_or_else(|| self.err("memo put with empty stack"))?;
        if index >= self.memo.len() {
            self.memo.resize(index + 1, None);
        }
        self.memo[index] = Some(top);
        Ok(())
    }

    fn memo_get(&mut self, index: usize) -> Result<(), FormatError> {
        let val = self
            .memo
            .get(index)
            .and_then(|v| v.clone())
            .ok_or_else(|| self.err(format!("pickle memo index {index} is not defined")))?;
        self.push(val.value, val.depth)
    }

    fn memoize(&mut self) -> Result<(), FormatError> {
        let index = self.memo.len();
        self.memo_put(index)
    }

    fn run(&mut self) -> Result<ParsedStateDict, FormatError> {
        loop {
            self.op_offset = self.pos;
            self.ops += 1;
            if self.ops > self.max_ops {
                return Err(self.err(format!(
                    "pickle opcode count exceeds limit {}",
                    self.max_ops
                )));
            }
            if self.pos >= self.data.len() {
                return Err(self.err("pickle ended without STOP opcode"));
            }
            let op = self.read_u8()?;
            match op {
                // PROTO
                0x80 => {
                    let proto = self.read_u8()?;
                    if proto > 5 {
                        return Err(self.err(format!("unsupported pickle protocol {proto}")));
                    }
                }
                // FRAME
                0x95 => {
                    let len = self.read_u64()?;
                    let remaining = (self.data.len() - self.pos) as u64;
                    if len > remaining {
                        return Err(self.err(format!(
                            "pickle FRAME length {len} exceeds remaining data {remaining}"
                        )));
                    }
                }
                // STOP
                b'.' => {
                    if self.pos != self.data.len() {
                        return Err(self.err(format!(
                            "{} trailing byte(s) after pickle STOP",
                            self.data.len() - self.pos
                        )));
                    }
                    return self.finish();
                }
                // MARK
                b'(' => {
                    if self.marks.len() >= MAX_STACK {
                        return Err(self.err("pickle MARK stack exceeds limit"));
                    }
                    self.marks.push(self.stack.len());
                }
                // POP
                b'0' => {
                    self.pop()?;
                }
                // POP_MARK
                b'1' => {
                    self.pop_mark()?;
                }
                // DUP
                b'2' => {
                    let top = self
                        .stack
                        .last()
                        .cloned()
                        .ok_or_else(|| self.err("pickle stack underflow"))?;
                    self.push(top.value, top.depth)?;
                }
                // NONE
                b'N' => self.push(Value::None, 0)?,
                // NEWTRUE / NEWFALSE
                0x88 => self.push(Value::Bool(true), 0)?,
                0x89 => self.push(Value::Bool(false), 0)?,
                // BOOL / INT (protocol 0/1): `I01`/`I00` are booleans, other
                // decimal payloads are integers.
                b'I' => {
                    let line = self.read_line()?;
                    match line {
                        b"01" => self.push(Value::Bool(true), 0)?,
                        b"00" => self.push(Value::Bool(false), 0)?,
                        other => {
                            let s = std::str::from_utf8(other)
                                .map_err(|_| self.err("INT payload is not ASCII"))?;
                            let v: i64 = s
                                .parse()
                                .map_err(|_| self.err(format!("invalid INT payload '{s}'")))?;
                            self.push(Value::Int(v), 0)?;
                        }
                    }
                }
                // INT
                b'J' => {
                    let v = i32::from_le_bytes(self.read_exact(4)?.try_into().unwrap());
                    self.push(Value::Int(v as i64), 0)?;
                }
                // BININT1
                b'K' => {
                    let v = self.read_u8()?;
                    self.push(Value::Int(v as i64), 0)?;
                }
                // BININT2
                b'M' => {
                    let b = self.read_exact(2)?;
                    let v = u16::from_le_bytes([b[0], b[1]]);
                    self.push(Value::Int(v as i64), 0)?;
                }
                // LONG
                b'L' => {
                    let line = self.read_line()?;
                    let s = std::str::from_utf8(line)
                        .map_err(|_| self.err("LONG payload is not ASCII"))?;
                    let s = s.strip_suffix('L').unwrap_or(s);
                    let v: i64 = s
                        .parse()
                        .map_err(|_| self.err(format!("invalid LONG payload '{s}'")))?;
                    self.push(Value::Int(v), 0)?;
                }
                // LONG1
                0x8a => {
                    let n = self.read_u8()? as usize;
                    let bytes = self.read_exact(n)?.to_vec();
                    let v = decode_long(&bytes, self.op_offset)?;
                    self.push(Value::Int(v), 0)?;
                }
                // LONG4
                0x8b => {
                    let n = self.read_u32()? as i32;
                    if n < 0 || n > 1 << 20 {
                        return Err(self.err(format!("invalid LONG4 length {n}")));
                    }
                    let bytes = self.read_exact(n as usize)?.to_vec();
                    let v = decode_long(&bytes, self.op_offset)?;
                    self.push(Value::Int(v), 0)?;
                }
                // FLOAT
                b'F' => {
                    let line = self.read_line()?;
                    let s = std::str::from_utf8(line)
                        .map_err(|_| self.err("FLOAT payload is not ASCII"))?;
                    let v: f64 = s
                        .parse()
                        .map_err(|_| self.err(format!("invalid FLOAT payload '{s}'")))?;
                    self.push(Value::Float(v), 0)?;
                }
                // BINFLOAT (big-endian IEEE 754)
                b'G' => {
                    let b = self.read_exact(8)?;
                    let v = f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                    self.push(Value::Float(v), 0)?;
                }
                // STRING (protocol 0 quoted string / bytes)
                b'S' => {
                    let line = self.read_line()?;
                    let bytes = parse_quoted(line, self.op_offset)?;
                    match String::from_utf8(bytes) {
                        Ok(s) => self.push(Value::Str(s), 0)?,
                        Err(e) => self.push(Value::Bytes(e.into_bytes()), 0)?,
                    }
                }
                // BINSTRING / SHORT_BINSTRING (Python 2 byte strings)
                b'T' => {
                    let n = self.read_u32()? as u64;
                    let bytes = self.bytes_payload(n, "BINSTRING")?;
                    self.push(Value::Bytes(bytes), 0)?;
                }
                b'U' => {
                    let n = self.read_u8()? as u64;
                    let bytes = self.bytes_payload(n, "SHORT_BINSTRING")?;
                    self.push(Value::Bytes(bytes), 0)?;
                }
                // UNICODE (raw-unicode-escape line)
                b'V' => {
                    let line = self.read_line()?.to_vec();
                    let s = decode_raw_unicode_escape(&line, self.op_offset)?;
                    self.push(Value::Str(s), 0)?;
                }
                // BINUNICODE / SHORT_BINUNICODE / BINUNICODE8
                b'X' => {
                    let n = self.read_u32()? as u64;
                    let s = self.unicode_payload(n, "BINUNICODE")?;
                    self.push(Value::Str(s), 0)?;
                }
                0x8c => {
                    let n = self.read_u8()? as u64;
                    let s = self.unicode_payload(n, "SHORT_BINUNICODE")?;
                    self.push(Value::Str(s), 0)?;
                }
                0x8d => {
                    let n = self.read_u64()?;
                    let s = self.unicode_payload(n, "BINUNICODE8")?;
                    self.push(Value::Str(s), 0)?;
                }
                // BINBYTES / SHORT_BINBYTES / BINBYTES8 / BYTEARRAY8
                b'B' => {
                    let n = self.read_u32()? as u64;
                    let b = self.bytes_payload(n, "BINBYTES")?;
                    self.push(Value::Bytes(b), 0)?;
                }
                b'C' => {
                    let n = self.read_u8()? as u64;
                    let b = self.bytes_payload(n, "SHORT_BINBYTES")?;
                    self.push(Value::Bytes(b), 0)?;
                }
                0x8e => {
                    let n = self.read_u64()?;
                    let b = self.bytes_payload(n, "BINBYTES8")?;
                    self.push(Value::Bytes(b), 0)?;
                }
                0x96 => {
                    let n = self.read_u64()?;
                    let b = self.bytes_payload(n, "BYTEARRAY8")?;
                    self.push(Value::Bytes(b), 0)?;
                }
                // EMPTY_TUPLE / TUPLE / TUPLE1..3
                b')' => self.push_container(Value::Tuple(Vec::new()), 0)?,
                b't' => {
                    let items = self.pop_mark()?;
                    let maxd = items.iter().map(|v| v.depth).max().unwrap_or(0);
                    self.add_container_items(items.len() as u64)?;
                    let vals = items.into_iter().map(|v| v.value).collect();
                    self.push_container(Value::Tuple(vals), maxd)?;
                }
                0x85 | 0x86 | 0x87 => {
                    let n = (op - 0x84) as usize;
                    let mut items = Vec::with_capacity(n);
                    for _ in 0..n {
                        items.push(self.pop()?);
                    }
                    items.reverse();
                    let maxd = items.iter().map(|v| v.depth).max().unwrap_or(0);
                    self.add_container_items(items.len() as u64)?;
                    let vals = items.into_iter().map(|v| v.value).collect();
                    self.push_container(Value::Tuple(vals), maxd)?;
                }
                // EMPTY_LIST / LIST / APPEND / APPENDS
                b']' => self.push_container(Value::List(Vec::new()), 0)?,
                b'l' => {
                    let items = self.pop_mark()?;
                    let maxd = items.iter().map(|v| v.depth).max().unwrap_or(0);
                    self.add_container_items(items.len() as u64)?;
                    let vals = items.into_iter().map(|v| v.value).collect();
                    self.push_container(Value::List(vals), maxd)?;
                }
                b'a' => {
                    let item = self.pop()?;
                    let list = self.pop()?;
                    let mut vals = match list.value {
                        Value::List(v) => v,
                        other => {
                            return Err(self.err(format!(
                                "APPEND target is {}, not a list",
                                value_kind(&other)
                            )))
                        }
                    };
                    self.add_container_items(1)?;
                    let d = list.depth.max(item.depth);
                    vals.push(item.value);
                    self.push_container(Value::List(vals), d)?;
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    let list = self.pop()?;
                    let mut vals = match list.value {
                        Value::List(v) => v,
                        other => {
                            return Err(self.err(format!(
                                "APPENDS target is {}, not a list",
                                value_kind(&other)
                            )))
                        }
                    };
                    self.add_container_items(items.len() as u64)?;
                    let mut d = list.depth;
                    for it in items {
                        d = d.max(it.depth);
                        vals.push(it.value);
                    }
                    self.push_container(Value::List(vals), d)?;
                }
                // EMPTY_DICT / DICT / SETITEM / SETITEMS
                b'}' => {
                    let m = Mapping::default();
                    self.push_container(Value::Dict(m), 0)?;
                }
                b'd' => {
                    let items = self.pop_mark()?;
                    if items.len() % 2 != 0 {
                        return Err(self.err("DICT requires an even number of stack items"));
                    }
                    let maxd = items.iter().map(|v| v.depth).max().unwrap_or(0);
                    self.add_container_items(items.len() as u64)?;
                    let mut map = Mapping::default();
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        map.insert(k.value, v.value, self.op_offset)?;
                    }
                    self.push_container(Value::Dict(map), maxd)?;
                }
                b's' => {
                    let val = self.pop()?;
                    let key = self.pop()?;
                    let mut dict = self.pop()?;
                    let map = match &mut dict.value {
                        Value::Dict(m) | Value::OrderedDict(m) => m,
                        other => {
                            return Err(self.err(format!(
                                "SETITEM target is {}, not a dict",
                                value_kind(other)
                            )))
                        }
                    };
                    self.add_container_items(1)?;
                    map.insert(key.value, val.value, self.op_offset)?;
                    let d = dict.depth.max(key.depth).max(val.depth);
                    self.push_container(dict.value, d)?;
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    if items.len() % 2 != 0 {
                        return Err(self.err("SETITEMS requires an even number of stack items"));
                    }
                    let mut dict = self.pop()?;
                    let map = match &mut dict.value {
                        Value::Dict(m) | Value::OrderedDict(m) => m,
                        other => {
                            return Err(self.err(format!(
                                "SETITEMS target is {}, not a dict",
                                value_kind(other)
                            )))
                        }
                    };
                    self.add_container_items(items.len() as u64)?;
                    let mut maxd = dict.depth;
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        maxd = maxd.max(k.depth).max(v.depth);
                        map.insert(k.value, v.value, self.op_offset)?;
                    }
                    self.push_container(dict.value, maxd)?;
                }
                // EMPTY_SET / ADDITEMS / FROZENSET
                0x8f => {
                    self.push_container(Value::Set(Vec::new()), 0)?;
                }
                0x90 => {
                    let items = self.pop_mark()?;
                    let set = self.pop()?;
                    let mut vals = match set.value {
                        Value::Set(v) => v,
                        other => {
                            return Err(self.err(format!(
                                "ADDITEMS target is {}, not a set",
                                value_kind(&other)
                            )))
                        }
                    };
                    self.add_container_items(items.len() as u64)?;
                    let mut d = set.depth;
                    for it in items {
                        d = d.max(it.depth);
                        if !vals.contains(&it.value) {
                            vals.push(it.value);
                        }
                    }
                    self.push_container(Value::Set(vals), d)?;
                }
                0x91 => {
                    let items = self.pop_mark()?;
                    let maxd = items.iter().map(|v| v.depth).max().unwrap_or(0);
                    self.add_container_items(items.len() as u64)?;
                    let vals = items.into_iter().map(|v| v.value).collect();
                    self.push_container(Value::Set(vals), maxd)?;
                }
                // GLOBAL
                b'c' => {
                    let module = self.line_str("GLOBAL module")?;
                    let name = self.line_str("GLOBAL name")?;
                    let g = resolve_global(&module, &name).map_err(|e| self.err(e))?;
                    self.push(Value::Global(g), 0)?;
                }
                // STACK_GLOBAL
                0x93 => {
                    let name = self.pop()?;
                    let module = self.pop()?;
                    let (Value::Str(module), Value::Str(name)) = (module.value, name.value) else {
                        return Err(self.err("STACK_GLOBAL requires two string operands"));
                    };
                    let g = resolve_global(&module, &name).map_err(|e| self.err(e))?;
                    self.push(Value::Global(g), 0)?;
                }
                // REDUCE
                b'R' => {
                    let args = self.pop()?;
                    let func = self.pop()?;
                    let (value, depth) = self.call(func, args)?;
                    self.push_container(value, depth)?;
                }
                // BUILD
                b'b' => {
                    let state = self.pop()?;
                    let obj = self.pop()?;
                    let (value, depth) = self.apply_build(obj, state)?;
                    self.push_container(value, depth)?;
                }
                // NEWOBJ
                0x81 => {
                    let args = self.pop()?;
                    let cls = self.pop()?;
                    let (value, depth) = self.call(cls, args)?;
                    self.push_container(value, depth)?;
                }
                // NEWOBJ_EX
                0x92 => {
                    let kwargs = self.pop()?;
                    let args = self.pop()?;
                    let cls = self.pop()?;
                    match &kwargs.value {
                        Value::Dict(m) | Value::OrderedDict(m) if m.items.is_empty() => {}
                        other => {
                            return Err(self.err(format!(
                                "NEWOBJ_EX keyword arguments are not supported ({})",
                                value_kind(other)
                            )))
                        }
                    }
                    let (value, depth) = self.call(cls, args)?;
                    self.push_container(value, depth)?;
                }
                // OBJ
                b'o' => {
                    let items = self.pop_mark()?;
                    let mut it = items.into_iter();
                    let cls = it
                        .next()
                        .ok_or_else(|| self.err("OBJ requires a class on the stack"))?;
                    let maxd = it.clone().map(|v| v.depth).max().unwrap_or(0);
                    let args = StackVal {
                        value: Value::Tuple(it.map(|v| v.value).collect()),
                        depth: maxd,
                    };
                    let (value, depth) = self.call(cls, args)?;
                    self.push_container(value, depth)?;
                }
                // INST
                b'i' => {
                    let module = self.line_str("INST module")?;
                    let name = self.line_str("INST name")?;
                    let g = resolve_global(&module, &name).map_err(|e| self.err(e))?;
                    let items = self.pop_mark()?;
                    let maxd = items.iter().map(|v| v.depth).max().unwrap_or(0);
                    let args = StackVal {
                        value: Value::Tuple(items.into_iter().map(|v| v.value).collect()),
                        depth: maxd,
                    };
                    let (value, depth) = self.call(
                        StackVal {
                            value: Value::Global(g),
                            depth: 0,
                        },
                        args,
                    )?;
                    self.push_container(value, depth)?;
                }
                // PERSID (text form)
                b'P' => {
                    let line = self.line_str("PERSID")?;
                    self.push(Value::PersistentId(line), 0)?;
                }
                // BINPERSID
                b'Q' => {
                    let pid = self.pop()?;
                    let storage = self.make_storage_ref(pid.value)?;
                    self.push(Value::StorageRef(storage), 0)?;
                }
                // MEMOIZE / PUT / BINPUT / LONG_BINPUT
                0x94 => self.memoize()?,
                b'p' => {
                    let line = self.read_line()?;
                    let s = std::str::from_utf8(line)
                        .map_err(|_| self.err("PUT index is not ASCII"))?;
                    let idx: usize = s
                        .parse()
                        .map_err(|_| self.err(format!("invalid PUT memo index '{s}'")))?;
                    self.memo_put(idx)?;
                }
                b'q' => {
                    let idx = self.read_u8()? as usize;
                    self.memo_put(idx)?;
                }
                b'r' => {
                    let idx = self.read_u32()? as usize;
                    self.memo_put(idx)?;
                }
                // GET / BINGET / LONG_BINGET
                b'g' => {
                    let line = self.read_line()?;
                    let s = std::str::from_utf8(line)
                        .map_err(|_| self.err("GET index is not ASCII"))?;
                    let idx: usize = s
                        .parse()
                        .map_err(|_| self.err(format!("invalid GET memo index '{s}'")))?;
                    self.memo_get(idx)?;
                }
                b'h' => {
                    let idx = self.read_u8()? as usize;
                    self.memo_get(idx)?;
                }
                b'j' => {
                    let idx = self.read_u32()? as usize;
                    self.memo_get(idx)?;
                }
                // EXT1/2/4
                0x82..=0x84 => {
                    return Err(
                        self.err("pickle EXT opcodes (copyreg extension registry) are not allowed")
                    )
                }
                // NEXT_BUFFER / READONLY_BUFFER
                0x97 | 0x98 => return Err(self.err("pickle out-of-band buffers are not supported")),
                other => {
                    return Err(self.err(format!(
                        "unknown or unsupported pickle opcode 0x{other:02x}"
                    )))
                }
            }
        }
    }

    fn make_storage_ref(&self, value: Value) -> Result<StorageRef, FormatError> {
        let Value::Tuple(items) = value else {
            return Err(self.err(format!(
                "BINPERSID expects a tuple, got {}",
                value_kind(&value)
            )));
        };
        if items.len() != 5 {
            return Err(self.err(format!(
                "unsupported persistent id with {} elements (expected 5: 'storage', storage_type, key, location, numel)",
                items.len()
            )));
        }
        let mut it = items.into_iter();
        let tag = it.next().unwrap();
        let st = it.next().unwrap();
        let key = it.next().unwrap();
        let loc = it.next().unwrap();
        let numel = it.next().unwrap();
        let Value::Str(tag) = tag else {
            return Err(self.err("unsupported persistent id (first element must be 'storage')"));
        };
        if tag != "storage" {
            return Err(self.err(format!(
                "unsupported persistent id type '{tag}' (only 'storage' is allowed)"
            )));
        }
        let Value::Global(Global::StorageType(storage_type)) = st else {
            return Err(
                self.err("persistent id storage type is not an allowlisted torch storage class")
            );
        };
        let Value::Str(key) = key else {
            return Err(self.err("persistent id storage key is not a string"));
        };
        let Value::Str(location) = loc else {
            return Err(self.err("persistent id location is not a string"));
        };
        if location != "cpu" {
            return Err(self.err(format!(
                "tensor storage on location '{location}' is not supported; save the checkpoint from CPU tensors"
            )));
        }
        let Value::Int(numel) = numel else {
            return Err(self.err("persistent id storage element count is not an integer"));
        };
        if numel < 0 {
            return Err(self.err("persistent id storage element count is negative"));
        }
        Ok(StorageRef {
            storage_type,
            key,
            location,
            numel: numel as u64,
        })
    }

    fn call(&self, func: StackVal, args: StackVal) -> Result<(Value, u16), FormatError> {
        let Value::Global(g) = func.value else {
            return Err(self.err(format!(
                "REDUCE/NEWOBJ target is {}, not an allowlisted global",
                value_kind(&func.value)
            )));
        };
        let args_depth = args.depth;
        let items = match args.value {
            Value::Tuple(t) => t,
            other => {
                return Err(self.err(format!(
                    "{} expects a tuple of arguments, got {}",
                    g.display(),
                    value_kind(&other)
                )))
            }
        };
        let value = match g {
            Global::OrderedDict => match items.len() {
                0 => Value::OrderedDict(Mapping::default()),
                1 => match &items[0] {
                    Value::Dict(m) | Value::OrderedDict(m) => {
                        let mut map = Mapping::default();
                        for (k, v) in &m.items {
                            map.insert(k.clone(), v.clone(), self.op_offset)?;
                        }
                        Value::OrderedDict(map)
                    }
                    Value::List(pairs) => {
                        let mut map = Mapping::default();
                        if pairs.len() % 2 != 0 {
                            return Err(self.err("OrderedDict list argument has odd length"));
                        }
                        for pair in pairs.chunks(2) {
                            map.insert(pair[0].clone(), pair[1].clone(), self.op_offset)?;
                        }
                        Value::OrderedDict(map)
                    }
                    other => {
                        return Err(self.err(format!(
                            "collections.OrderedDict argument of type {} is not supported",
                            value_kind(other)
                        )))
                    }
                },
                n => {
                    return Err(
                        self.err(format!("collections.OrderedDict called with {n} arguments"))
                    )
                }
            },
            Global::TorchSize => {
                let ints = match items.len() {
                    1 => match &items[0] {
                        Value::Tuple(t) => Some(t),
                        Value::List(t) => Some(t),
                        _ => None,
                    },
                    _ => None,
                }
                .ok_or_else(|| {
                    self.err("torch.Size expects a single tuple/list argument of integers")
                })?;
                let mut vals = Vec::with_capacity(ints.len());
                for v in ints {
                    match v {
                        Value::Int(i) => vals.push(Value::Int(*i)),
                        other => {
                            return Err(self.err(format!(
                                "torch.Size element is {}, not an integer",
                                value_kind(other)
                            )))
                        }
                    }
                }
                Value::Tuple(vals)
            }
            Global::RebuildTensorV2 | Global::RebuildTensorV3 => {
                let is_v3 = matches!(g, Global::RebuildTensorV3);
                let (lo, hi) = if is_v3 { (7, 8) } else { (6, 7) };
                if items.len() < lo || items.len() > hi {
                    return Err(self.err(format!(
                        "{} expects {lo} or {hi} arguments, got {}",
                        g.display(),
                        items.len()
                    )));
                }
                let storage = match &items[0] {
                    Value::StorageRef(s) => s.clone(),
                    other => {
                        return Err(self.err(format!(
                            "{} first argument is {}, not a storage reference",
                            g.display(),
                            value_kind(other)
                        )))
                    }
                };
                let storage_offset = match &items[1] {
                    Value::Int(i) => *i,
                    other => {
                        return Err(self.err(format!(
                            "{} storage_offset is {}, not an integer",
                            g.display(),
                            value_kind(other)
                        )))
                    }
                };
                if storage_offset < 0 {
                    return Err(self.err("negative storage_offset is not supported"));
                }
                let shape = int_tuple(&items[2], "size", self.op_offset)?;
                let stride = int_tuple(&items[3], "stride", self.op_offset)?;
                if shape.len() != stride.len() {
                    return Err(self.err(format!(
                        "tensor size rank {} differs from stride rank {}",
                        shape.len(),
                        stride.len()
                    )));
                }
                if shape.len() > MAX_RANK {
                    return Err(self.err(format!(
                        "tensor rank {} exceeds limit {MAX_RANK}",
                        shape.len()
                    )));
                }
                if shape.iter().any(|&d| d < 0) {
                    return Err(self.err("negative tensor dimension is not supported"));
                }
                if stride.iter().any(|&s| s < 0) {
                    return Err(self.err("negative tensor stride is not supported"));
                }
                if !matches!(items[4], Value::Bool(_)) {
                    return Err(self.err(format!(
                        "{} requires_grad is {}, not a bool",
                        g.display(),
                        value_kind(&items[4])
                    )));
                }
                check_ignored_object(&items[5], "backward_hooks", self.op_offset)?;
                let mut dtype = storage.storage_type.dtype();
                if is_v3 {
                    let Some(Value::Global(Global::DType(marker))) = items.get(6) else {
                        return Err(self.err(format!(
                            "{} dtype argument is not an allowlisted torch dtype marker",
                            g.display()
                        )));
                    };
                    let marker = *marker;
                    let marker_dtype = marker.dtype();
                    if marker_dtype.size() != storage.storage_type.elem_size() {
                        return Err(self.err(format!(
                            "{} dtype {} is inconsistent with {} storage element size {}",
                            g.display(),
                            marker.name(),
                            storage.storage_type.class_name(),
                            storage.storage_type.elem_size()
                        )));
                    }
                    dtype = marker_dtype;
                    if let Some(meta) = items.get(7) {
                        check_ignored_object(meta, "metadata", self.op_offset)?;
                    }
                } else if let Some(meta) = items.get(6) {
                    check_ignored_object(meta, "metadata", self.op_offset)?;
                }
                Value::Tensor(PickleTensor {
                    storage,
                    storage_offset,
                    shape,
                    stride,
                    dtype,
                })
            }
            Global::RebuildParameter | Global::RebuildParameterWithState => {
                let want = if matches!(g, Global::RebuildParameter) {
                    3
                } else {
                    4
                };
                if items.len() != want {
                    return Err(self.err(format!(
                        "{} expects {want} arguments, got {}",
                        g.display(),
                        items.len()
                    )));
                }
                let tensor = match &items[0] {
                    Value::Tensor(t) => t.clone(),
                    other => {
                        return Err(self.err(format!(
                            "{} first argument is {}, not a tensor",
                            g.display(),
                            value_kind(other)
                        )))
                    }
                };
                if !matches!(items[1], Value::Bool(_)) {
                    return Err(self.err(format!(
                        "{} requires_grad is {}, not a bool",
                        g.display(),
                        value_kind(&items[1])
                    )));
                }
                check_ignored_object(&items[2], "backward_hooks", self.op_offset)?;
                if want == 4 {
                    check_ignored_object(&items[3], "state", self.op_offset)?;
                }
                Value::Tensor(tensor)
            }
            Global::CodecsEncode => {
                if items.len() != 2 {
                    return Err(self.err(format!(
                        "_codecs.encode expects 2 arguments, got {}",
                        items.len()
                    )));
                }
                let encoding = match &items[1] {
                    Value::Str(s) => s.as_str(),
                    other => {
                        return Err(self.err(format!(
                            "_codecs.encode encoding is {}, not a string",
                            value_kind(other)
                        )))
                    }
                };
                let lower = encoding.to_ascii_lowercase();
                if !matches!(lower.as_str(), "latin1" | "latin-1" | "iso-8859-1") {
                    return Err(self.err(format!(
                        "_codecs.encode encoding '{encoding}' is not allowed (only latin1)"
                    )));
                }
                let bytes = match &items[0] {
                    Value::Bytes(b) => b.clone(),
                    Value::Str(s) => {
                        let mut out = Vec::with_capacity(s.len());
                        for ch in s.chars() {
                            let cp = ch as u32;
                            if cp > 0xFF {
                                return Err(self.err(format!(
                                    "_codecs.encode latin1 cannot encode U+{cp:04X}"
                                )));
                            }
                            out.push(cp as u8);
                        }
                        out
                    }
                    other => {
                        return Err(self.err(format!(
                            "_codecs.encode argument is {}, not str or bytes",
                            value_kind(other)
                        )))
                    }
                };
                Value::Bytes(bytes)
            }
            Global::StorageType(_) | Global::DType(_) => {
                return Err(self.err(format!("{} is a marker and cannot be called", g.display())))
            }
        };
        Ok((value, args_depth))
    }

    fn apply_build(&self, obj: StackVal, state: StackVal) -> Result<(Value, u16), FormatError> {
        match obj.value {
            Value::OrderedDict(m) | Value::Dict(m) => {
                // Torch stores module metadata (`_metadata`) as an OrderedDict
                // BUILD state (a plain dict); it carries no tensors.
                check_ignored_object(&state.value, "state", self.op_offset)?;
                Ok((Value::OrderedDict(m), obj.depth.max(state.depth)))
            }
            other => Err(self.err(format!(
                "BUILD state is not supported for {}",
                value_kind(&other)
            ))),
        }
    }

    fn finish(&mut self) -> Result<ParsedStateDict, FormatError> {
        if !self.marks.is_empty() {
            return Err(self.err("pickle ended with unmatched MARK"));
        }
        if self.stack.len() != 1 {
            return Err(self.err(format!(
                "pickle ended with {} values on the stack (expected 1)",
                self.stack.len()
            )));
        }
        let root = self.stack.pop().unwrap().value;
        let map = match root {
            Value::Dict(m) | Value::OrderedDict(m) => m,
            other => {
                return Err(self.err(format!(
                    "top-level pickled object is {}, expected a state dict mapping",
                    value_kind(&other)
                )))
            }
        };
        let mut entries: Vec<(String, PickleTensor)> = Vec::new();
        let mut warnings = Vec::new();
        for (k, v) in map.items {
            let key = match k {
                Value::Str(s) => s,
                other => {
                    return Err(self.err(format!(
                        "state dict key {} is not a string",
                        describe_key(&other)
                    )))
                }
            };
            match v {
                Value::Tensor(t) => entries.push((key, t)),
                other => {
                    if other != Value::None {
                        warnings.push(format!(
                            "ignoring non-tensor state entry '{key}' ({})",
                            value_kind(&other)
                        ));
                    }
                }
            }
        }
        Ok(ParsedStateDict { entries, warnings })
    }
}

fn check_ignored_object(value: &Value, what: &str, offset: usize) -> Result<(), FormatError> {
    match value {
        Value::None | Value::OrderedDict(_) | Value::Dict(_) => Ok(()),
        Value::Str(_) => Ok(()),
        other => Err(perr(
            offset,
            format!("unexpected {what} object of type {}", value_kind(other)),
        )),
    }
}

fn int_tuple(value: &Value, what: &str, offset: usize) -> Result<Vec<i64>, FormatError> {
    match value {
        Value::Tuple(items) | Value::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for v in items {
                match v {
                    Value::Int(i) => out.push(*i),
                    other => {
                        return Err(perr(
                            offset,
                            format!(
                                "tensor {what} contains {}, not an integer",
                                value_kind(other)
                            ),
                        ))
                    }
                }
            }
            Ok(out)
        }
        other => Err(perr(
            offset,
            format!("tensor {what} is {}, not a tuple", value_kind(other)),
        )),
    }
}

fn decode_long(bytes: &[u8], offset: usize) -> Result<i64, FormatError> {
    if bytes.is_empty() {
        return Ok(0);
    }
    let take = bytes.len().min(8);
    // Sign-extend from the highest byte that fits in i64 and verify any higher
    // bytes are consistent sign extension, otherwise the value exceeds i64.
    let fill = if bytes[take - 1] & 0x80 != 0 {
        0xFF
    } else {
        0x00
    };
    if bytes.len() > 8 {
        let neg = bytes[7] & 0x80 != 0;
        let expected = if neg { 0xFF } else { 0x00 };
        if bytes[8..].iter().any(|&b| b != expected) {
            return Err(perr(offset, "LONG1/LONG4 integer exceeds i64 range"));
        }
    }
    let mut buf = [fill; 8];
    buf[..take].copy_from_slice(&bytes[..take]);
    Ok(i64::from_le_bytes(buf))
}

fn parse_quoted(line: &[u8], offset: usize) -> Result<Vec<u8>, FormatError> {
    if line.len() < 2 {
        return Err(perr(offset, "truncated STRING payload"));
    }
    let quote = line[0];
    if (quote != b'\'' && quote != b'"') || line[line.len() - 1] != quote {
        return Err(perr(offset, "malformed STRING quotes"));
    }
    let body = &line[1..line.len() - 1];
    let mut out = Vec::with_capacity(body.len());
    let mut i = 0;
    while i < body.len() {
        let b = body[i];
        if b != b'\\' {
            out.push(b);
            i += 1;
            continue;
        }
        i += 1;
        let Some(&esc) = body.get(i) else {
            return Err(perr(offset, "truncated escape in STRING payload"));
        };
        i += 1;
        match esc {
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'\\' => out.push(b'\\'),
            b'\'' => out.push(b'\''),
            b'"' => out.push(b'"'),
            b'x' => {
                if i + 2 > body.len() {
                    return Err(perr(offset, "truncated \\x escape in STRING payload"));
                }
                let hex = std::str::from_utf8(&body[i..i + 2])
                    .map_err(|_| perr(offset, "invalid \\x escape"))?;
                let v =
                    u8::from_str_radix(hex, 16).map_err(|_| perr(offset, "invalid \\x escape"))?;
                out.push(v);
                i += 2;
            }
            b'0'..=b'7' => {
                let mut v = (esc - b'0') as u32;
                let mut n = 0;
                while n < 2 && i < body.len() && (b'0'..=b'7').contains(&body[i]) {
                    v = v * 8 + (body[i] - b'0') as u32;
                    i += 1;
                    n += 1;
                }
                if v > 0xFF {
                    return Err(perr(offset, "octal escape out of range in STRING payload"));
                }
                out.push(v as u8);
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

fn decode_raw_unicode_escape(data: &[u8], offset: usize) -> Result<String, FormatError> {
    let mut out = String::new();
    let mut i = 0;
    let mut bytes = Vec::new();
    while i < data.len() {
        let b = data[i];
        if b == b'\\' {
            i += 1;
            let Some(&esc) = data.get(i) else {
                return Err(perr(offset, "truncated escape in UNICODE payload"));
            };
            i += 1;
            match esc {
                b'u' => {
                    if i + 4 > data.len() {
                        return Err(perr(offset, "truncated \\u escape in UNICODE payload"));
                    }
                    let hex = std::str::from_utf8(&data[i..i + 4])
                        .map_err(|_| perr(offset, "invalid \\u escape in UNICODE payload"))?;
                    let cp = u32::from_str_radix(hex, 16)
                        .map_err(|_| perr(offset, "invalid \\u escape in UNICODE payload"))?;
                    i += 4;
                    if let Some(c) = char::from_u32(cp) {
                        out.push(c);
                    } else {
                        // Surrogate halves are combined by the caller's UTF-16
                        // pairs in raw-unicode-escape; survive lone halves.
                        out.push(char::REPLACEMENT_CHARACTER);
                    }
                }
                b'U' => {
                    if i + 8 > data.len() {
                        return Err(perr(offset, "truncated \\U escape in UNICODE payload"));
                    }
                    let hex = std::str::from_utf8(&data[i..i + 8])
                        .map_err(|_| perr(offset, "invalid \\U escape in UNICODE payload"))?;
                    let cp = u32::from_str_radix(hex, 16)
                        .map_err(|_| perr(offset, "invalid \\U escape in UNICODE payload"))?;
                    i += 8;
                    out.push(
                        char::from_u32(cp).ok_or_else(|| perr(offset, "invalid Unicode scalar"))?,
                    );
                }
                b'\\' => out.push('\\'),
                other => {
                    if !bytes.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&bytes));
                        bytes.clear();
                    }
                    out.push(other as char);
                }
            }
        } else if b < 0x80 {
            if !bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(&bytes));
                bytes.clear();
            }
            out.push(b as char);
            i += 1;
        } else {
            bytes.push(b);
            i += 1;
        }
    }
    if !bytes.is_empty() {
        out.push_str(&String::from_utf8_lossy(&bytes));
    }
    Ok(out)
}

/// Parse a PyTorch `data.pkl` payload into state-dict entries.
pub fn parse_state_dict(data: &[u8]) -> Result<ParsedStateDict, FormatError> {
    parse_state_dict_with_op_limit(data, MAX_OPS)
}

fn parse_state_dict_with_op_limit(
    data: &[u8],
    max_ops: u64,
) -> Result<ParsedStateDict, FormatError> {
    if data.is_empty() {
        return Err(perr(0, "empty pickle payload"));
    }
    // A legacy (pre-zip) torch file starts directly with a pickle stream;
    // give the same actionable message as the container layer.
    if data[0] != 0x80 && !matches!(data[0], b'N' | b'}' | b']' | b')' | b'c' | b'(') {
        return Err(perr(0, "data.pkl does not start with a pickle opcode"));
    }
    let mut vm = Vm::new(data);
    vm.max_ops = max_ops;
    vm.run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_long_handles_sign_extension_and_overflow() {
        assert_eq!(decode_long(&[], 0).unwrap(), 0);
        assert_eq!(decode_long(&[0xff], 0).unwrap(), -1);
        assert_eq!(decode_long(&[0x00, 0x01], 0).unwrap(), 256);
        assert_eq!(
            decode_long(&[0, 0, 0, 0, 0, 0, 0, 0x80, 0xff], 0).unwrap(),
            i64::MIN
        );
        assert!(decode_long(&[0, 0, 0, 0, 0, 0, 0, 0x80, 0x00], 0).is_err());
        assert!(decode_long(&[0; 9], 0).is_ok());
        assert!(decode_long(&[1, 0, 0, 0, 0, 0, 0, 0, 1], 0).is_err());
    }

    #[test]
    fn rejects_unknown_global_and_empty_pickle() {
        let err = parse_state_dict(&[]).unwrap_err();
        assert!(matches!(err, FormatError::Pickle { .. }), "{err:?}");
        // PROTO 2; GLOBAL os system; STOP
        let data = b"\x80\x02cos\nsystem\n.";
        let err = parse_state_dict(data).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("os.system"), "{msg}");
        // Protocol 0/1 text INT (`I42\n`) is parsed as an integer; a bare int
        // is rejected only when the top-level object is validated.
        let err = parse_state_dict(b"\x80\x02I42\n.").unwrap_err();
        assert!(
            err.to_string().contains("expected a state dict mapping"),
            "{err}"
        );
        assert!(parse_state_dict(b"\x80\x02Iabc\n.").is_err());
    }

    #[test]
    fn opcode_limit_is_enforced() {
        // PROTO 2, EMPTY_DICT, STOP = 3 ops; a limit of 2 rejects at STOP.
        let err = parse_state_dict_with_op_limit(b"\x80\x02}.", 2).unwrap_err();
        assert!(
            err.to_string().contains("opcode count exceeds limit 2"),
            "{err}"
        );
        let ok = parse_state_dict_with_op_limit(b"\x80\x02}.", 3).unwrap();
        assert!(ok.entries.is_empty());
        // A normal pickle is far below the default 50M opcode limit.
        assert!(MAX_OPS >= 50_000_000);
    }

    #[test]
    fn resolves_only_allowlisted_globals() {
        assert_eq!(
            resolve_global("collections", "OrderedDict").unwrap(),
            Global::OrderedDict
        );
        for (m, n) in [
            ("os", "system"),
            ("builtins", "eval"),
            ("torch._utils", "_rebuild_qtensor"),
            ("torch", "load"),
            ("torch", "UntypedStorage"),
        ] {
            assert!(resolve_global(m, n).is_err(), "{m}.{n}");
        }
    }
}
