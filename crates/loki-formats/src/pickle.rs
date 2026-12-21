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
//! Values live in an arena (`Vec<Node>`) and the stack/memo hold small
//! `usize` ids. `DUP`, memo puts/gets and shared references are O(1) with no
//! deep clones, and container mutations operate on the shared node in place
//! (matching Python alias semantics, including shared/cyclic containers;
//! cycles are safe because nodes are dropped non-recursively and equality /
//! hashing / extraction use visited/depth guards).
//!
//! Resource limits: 50M opcodes, stack depth 1024, memo 2M entries, strings
//! and bytes 64 MiB each, 512 MiB cumulative string/bytes allocation, 10M
//! container items, structural nesting depth 64 (per-container depth is
//! preserved across mutation opcodes like `SETITEMS`/`APPEND`/`BUILD`).

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use crate::error::FormatError;
use crate::safetensors::SafeDType;

pub const MAX_OPS: u64 = 50_000_000;
pub const MAX_STACK: usize = 1024;
pub const MAX_MEMO: usize = 2_000_000;
pub const MAX_STR_BYTES: usize = 64 * 1024 * 1024;
/// Cumulative bytes allocated for strings/bytes/encoded results across one
/// pickle (prevents repeated memoized re-encoding amplification).
pub const MAX_ALLOC_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_CONTAINER_ITEMS: u64 = 10_000_000;
/// Maximum arena nodes (values) created by one pickle.
pub const MAX_NODES: usize = 8_000_000;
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

type ValId = usize;

#[derive(Debug)]
struct Node {
    value: Value,
    /// Structural nesting depth of this value (primitives 0, containers
    /// `1 + max(child depth)`). Mutations preserve/update this depth instead
    /// of incrementing it per opcode.
    depth: u16,
}

#[derive(Debug)]
enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<ValId>),
    List(Vec<ValId>),
    Dict(Mapping),
    OrderedDict(Mapping),
    Set(Vec<ValId>),
    Global(Global),
    StorageRef(StorageRef),
    Tensor(PickleTensor),
    PersistentId(String),
}

#[derive(Debug, Default)]
struct Mapping {
    items: Vec<(ValId, ValId)>,
    /// Hash buckets of key positions for O(1) duplicate-key detection without
    /// cloning key values out of the arena.
    buckets: HashMap<u64, Vec<usize>>,
}

impl Mapping {
    fn new() -> Self {
        Self::default()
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

struct Vm<'a> {
    data: &'a [u8],
    pos: usize,
    nodes: Vec<Node>,
    stack: Vec<ValId>,
    marks: Vec<usize>,
    memo: Vec<Option<ValId>>,
    ops: u64,
    max_ops: u64,
    container_items: u64,
    alloc_bytes: u64,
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
            nodes: Vec::new(),
            stack: Vec::new(),
            marks: Vec::new(),
            memo: Vec::new(),
            ops: 0,
            max_ops: MAX_OPS,
            container_items: 0,
            alloc_bytes: 0,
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
        let s = std::str::from_utf8(line)
            .map_err(|_| self.err(format!("{what} is not valid UTF-8")))?;
        self.charge_alloc(s.len())?;
        Ok(s.to_string())
    }

    fn len_to_usize(&self, len: u64, what: &str) -> Result<usize, FormatError> {
        if len > MAX_STR_BYTES as u64 {
            return Err(self.err(format!("{what} length {len} exceeds limit {MAX_STR_BYTES}")));
        }
        usize::try_from(len).map_err(|_| self.err(format!("{what} length does not fit in memory")))
    }

    /// Charge cumulative dynamically allocated string/bytes payload bytes.
    fn charge_alloc(&mut self, bytes: usize) -> Result<(), FormatError> {
        let bytes = bytes as u64;
        let total = self
            .alloc_bytes
            .checked_add(bytes)
            .ok_or_else(|| self.err("pickle allocation byte count overflow"))?;
        if total > MAX_ALLOC_BYTES {
            return Err(self.err(format!(
                "pickle cumulative string/bytes allocation exceeds limit {MAX_ALLOC_BYTES}"
            )));
        }
        self.alloc_bytes = total;
        Ok(())
    }

    fn bytes_payload(&mut self, len: u64, what: &str) -> Result<Vec<u8>, FormatError> {
        let n = self.len_to_usize(len, what)?;
        self.charge_alloc(n)?;
        Ok(self.read_exact(n)?.to_vec())
    }

    fn unicode_payload(&mut self, len: u64, what: &str) -> Result<String, FormatError> {
        let n = self.len_to_usize(len, what)?;
        self.charge_alloc(n)?;
        let bytes = self.read_exact(n)?;
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|_| self.err(format!("{what} is not valid UTF-8")))
    }

    // ---- arena helpers -------------------------------------------------

    fn alloc_node(&mut self, value: Value, depth: u16) -> Result<ValId, FormatError> {
        if depth > MAX_DEPTH {
            return Err(self.err(format!("pickle nesting depth exceeds limit {MAX_DEPTH}")));
        }
        if self.nodes.len() >= MAX_NODES {
            return Err(self.err(format!("pickle value count exceeds limit {MAX_NODES}")));
        }
        self.nodes.push(Node { value, depth });
        Ok(self.nodes.len() - 1)
    }

    fn push_id(&mut self, id: ValId) -> Result<(), FormatError> {
        if self.stack.len() >= MAX_STACK {
            return Err(self.err(format!("pickle stack exceeds limit {MAX_STACK}")));
        }
        self.stack.push(id);
        Ok(())
    }

    fn push_primitive(&mut self, value: Value) -> Result<(), FormatError> {
        let id = self.alloc_node(value, 0)?;
        self.push_id(id)
    }

    fn alloc_container(&mut self, value: Value, child_max: u16) -> Result<ValId, FormatError> {
        let depth = bump_depth(child_max, 1, self.op_offset)?;
        self.alloc_node(value, depth)
    }

    fn node_depth(&self, id: ValId) -> Result<u16, FormatError> {
        self.nodes
            .get(id)
            .map(|n| n.depth)
            .ok_or_else(|| self.err("invalid pickle value reference"))
    }

    fn max_depth_of(&self, ids: &[ValId]) -> Result<u16, FormatError> {
        let mut maxd = 0u16;
        for &id in ids {
            maxd = maxd.max(self.node_depth(id)?);
        }
        Ok(maxd)
    }

    /// Update a container's structural depth after a mutation:
    /// `max(existing_depth, new_child_depth + 1)`. Existing depth is never
    /// incremented just because another mutation opcode ran.
    fn raise_depth(&mut self, container: ValId, new_child_depth: u16) -> Result<(), FormatError> {
        let required = bump_depth(new_child_depth, 1, self.op_offset)?;
        let current = self.node_depth(container)?;
        if required > current {
            self.nodes[container].depth = required;
        }
        Ok(())
    }

    fn pop_id(&mut self) -> Result<ValId, FormatError> {
        self.stack
            .pop()
            .ok_or_else(|| self.err("pickle stack underflow"))
    }

    fn pop_mark(&mut self) -> Result<Vec<ValId>, FormatError> {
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
        let top = *self
            .stack
            .last()
            .ok_or_else(|| self.err("memo put with empty stack"))?;
        if index >= self.memo.len() {
            // Bound the resize target by MAX_MEMO (checked above).
            self.memo.resize(index + 1, None);
        }
        self.memo[index] = Some(top);
        Ok(())
    }

    fn memo_get(&mut self, index: usize) -> Result<(), FormatError> {
        let id = self
            .memo
            .get(index)
            .copied()
            .flatten()
            .ok_or_else(|| self.err(format!("pickle memo index {index} is not defined")))?;
        self.push_id(id)
    }

    fn memoize(&mut self) -> Result<(), FormatError> {
        let index = self.memo.len();
        self.memo_put(index)
    }

    fn value_kind(&self, id: ValId) -> &'static str {
        match self.nodes.get(id).map(|n| &n.value) {
            Some(v) => value_kind(v),
            None => "invalid-ref",
        }
    }

    fn describe_key(&self, id: ValId) -> String {
        match self.nodes.get(id).map(|n| &n.value) {
            Some(Value::Str(s)) => {
                let mut shown: String = s.chars().take(64).collect();
                if s.chars().count() > 64 {
                    shown.push_str("...");
                }
                format!("'{shown}'")
            }
            Some(Value::Int(i)) => i.to_string(),
            Some(Value::Bool(b)) => b.to_string(),
            Some(Value::Bytes(b)) => format!("<bytes len {}>", b.len()),
            Some(other) => format!("<{}>", value_kind(other)),
            None => "<invalid>".into(),
        }
    }

    fn hash_key(&self, id: ValId) -> Option<u64> {
        let mut hasher = DefaultHasher::new();
        let mut visiting = HashSet::new();
        if self.hash_key_inner(id, &mut hasher, &mut visiting, 0) {
            Some(hasher.finish())
        } else {
            None
        }
    }

    fn hash_key_inner(
        &self,
        id: ValId,
        h: &mut DefaultHasher,
        visiting: &mut HashSet<ValId>,
        depth: u32,
    ) -> bool {
        if depth > MAX_DEPTH as u32 || !visiting.insert(id) {
            return false;
        }
        let ok = match self.nodes.get(id).map(|n| &n.value) {
            Some(Value::Str(s)) => {
                1u8.hash(h);
                s.hash(h);
                true
            }
            Some(Value::Int(i)) => {
                2u8.hash(h);
                i.hash(h);
                true
            }
            Some(Value::Bool(b)) => {
                3u8.hash(h);
                b.hash(h);
                true
            }
            Some(Value::Bytes(b)) => {
                4u8.hash(h);
                b.hash(h);
                true
            }
            Some(Value::Float(f)) => {
                5u8.hash(h);
                f.to_bits().hash(h);
                true
            }
            Some(Value::Tuple(items)) => {
                6u8.hash(h);
                items.len().hash(h);
                let mut all = true;
                for &it in items {
                    if !self.hash_key_inner(it, h, visiting, depth + 1) {
                        all = false;
                        break;
                    }
                }
                all
            }
            _ => false,
        };
        visiting.remove(&id);
        ok
    }

    fn values_equal(&self, a: ValId, b: ValId) -> bool {
        let mut visiting = HashSet::new();
        self.values_equal_inner(a, b, &mut visiting, 0)
    }

    fn values_equal_inner(
        &self,
        a: ValId,
        b: ValId,
        visiting: &mut HashSet<(ValId, ValId)>,
        depth: u32,
    ) -> bool {
        if a == b {
            return true;
        }
        if depth > MAX_DEPTH as u32 {
            return false;
        }
        if !visiting.insert((a, b)) {
            // Cycle: coinductively assume already-visited pairs are equal.
            return true;
        }
        let res = match (
            self.nodes.get(a).map(|n| &n.value),
            self.nodes.get(b).map(|n| &n.value),
        ) {
            (Some(Value::None), Some(Value::None)) => true,
            (Some(Value::Bool(x)), Some(Value::Bool(y))) => x == y,
            (Some(Value::Int(x)), Some(Value::Int(y))) => x == y,
            (Some(Value::Float(x)), Some(Value::Float(y))) => x.to_bits() == y.to_bits(),
            (Some(Value::Str(x)), Some(Value::Str(y))) => x == y,
            (Some(Value::Bytes(x)), Some(Value::Bytes(y))) => x == y,
            (Some(Value::Tuple(xs)), Some(Value::Tuple(ys))) => {
                xs.len() == ys.len()
                    && xs
                        .iter()
                        .zip(ys)
                        .all(|(&x, &y)| self.values_equal_inner(x, y, visiting, depth + 1))
            }
            (Some(Value::Global(x)), Some(Value::Global(y))) => x == y,
            _ => false,
        };
        visiting.remove(&(a, b));
        res
    }

    fn insert_mapping(
        &mut self,
        dict: ValId,
        key: ValId,
        value: ValId,
        offset: usize,
    ) -> Result<(), FormatError> {
        let is_dict = matches!(
            self.nodes.get(dict).map(|n| &n.value),
            Some(Value::Dict(_)) | Some(Value::OrderedDict(_))
        );
        if !is_dict {
            let kind = self.value_kind(dict);
            return Err(perr(
                offset,
                format!("SETITEM/SETITEMS target is {kind}, not a dict"),
            ));
        }
        let hash = self.hash_key(key);
        let dup = {
            let map = match &self.nodes[dict].value {
                Value::Dict(m) | Value::OrderedDict(m) => m,
                _ => unreachable!(),
            };
            match hash {
                Some(h) => {
                    let mut dup = false;
                    if let Some(bucket) = map.buckets.get(&h) {
                        for &idx in bucket {
                            if self.values_equal(map.items[idx].0, key) {
                                dup = true;
                                break;
                            }
                        }
                    }
                    dup
                }
                None => {
                    let mut dup = false;
                    for &(k, _) in &map.items {
                        if self.values_equal(k, key) {
                            dup = true;
                            break;
                        }
                    }
                    dup
                }
            }
        };
        if dup {
            return Err(perr(
                offset,
                format!("duplicate mapping key {}", self.describe_key(key)),
            ));
        }
        let node = &mut self.nodes[dict];
        let map = match &mut node.value {
            Value::Dict(m) | Value::OrderedDict(m) => m,
            _ => unreachable!(),
        };
        let idx = map.items.len();
        map.items.push((key, value));
        if let Some(h) = hash {
            map.buckets.entry(h).or_default().push(idx);
        }
        Ok(())
    }

    fn check_ignored_object(
        &self,
        id: ValId,
        what: &str,
        offset: usize,
    ) -> Result<(), FormatError> {
        match self.nodes.get(id).map(|n| &n.value) {
            Some(Value::None)
            | Some(Value::OrderedDict(_))
            | Some(Value::Dict(_))
            | Some(Value::Str(_)) => Ok(()),
            Some(other) => Err(perr(
                offset,
                format!("unexpected {what} object of type {}", value_kind(other)),
            )),
            None => Err(perr(offset, "invalid pickle value reference")),
        }
    }

    fn int_tuple(
        &self,
        id: ValId,
        what: &str,
        offset: usize,
        max_len: Option<usize>,
    ) -> Result<Vec<i64>, FormatError> {
        let items: &[ValId] = match self.nodes.get(id).map(|n| &n.value) {
            Some(Value::Tuple(items)) | Some(Value::List(items)) => items,
            Some(other) => {
                return Err(perr(
                    offset,
                    format!("tensor {what} is {}, not a tuple", value_kind(other)),
                ))
            }
            None => return Err(perr(offset, "invalid pickle value reference")),
        };
        if let Some(max) = max_len {
            if items.len() > max {
                return Err(perr(
                    offset,
                    format!("tensor rank {} exceeds limit {max}", items.len()),
                ));
            }
        }
        let mut out = Vec::with_capacity(items.len());
        for &item in items {
            match self.nodes.get(item).map(|n| &n.value) {
                Some(Value::Int(i)) => out.push(*i),
                Some(other) => {
                    return Err(perr(
                        offset,
                        format!(
                            "tensor {what} contains {}, not an integer",
                            value_kind(other)
                        ),
                    ))
                }
                None => return Err(perr(offset, "invalid pickle value reference")),
            }
        }
        Ok(out)
    }

    fn arg_node<'b>(
        &'b self,
        args: &'b [ValId],
        idx: usize,
        what: &str,
    ) -> Result<&'b Value, FormatError> {
        let id = *args
            .get(idx)
            .ok_or_else(|| self.err(format!("missing {what} argument")))?;
        self.nodes
            .get(id)
            .map(|n| &n.value)
            .ok_or_else(|| self.err("invalid pickle value reference"))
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
                    self.pop_id()?;
                }
                // POP_MARK
                b'1' => {
                    self.pop_mark()?;
                }
                // DUP: pushes the same arena id (O(1), no deep clone).
                b'2' => {
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| self.err("pickle stack underflow"))?;
                    self.push_id(top)?;
                }
                // NONE
                b'N' => self.push_primitive(Value::None)?,
                // NEWTRUE / NEWFALSE
                0x88 => self.push_primitive(Value::Bool(true))?,
                0x89 => self.push_primitive(Value::Bool(false))?,
                // BOOL / INT (protocol 0/1): `I01`/`I00` are booleans, other
                // decimal payloads are integers.
                b'I' => {
                    let line = self.read_line()?;
                    match line {
                        b"01" => self.push_primitive(Value::Bool(true))?,
                        b"00" => self.push_primitive(Value::Bool(false))?,
                        other => {
                            let s = std::str::from_utf8(other)
                                .map_err(|_| self.err("INT payload is not ASCII"))?;
                            let v: i64 = s
                                .parse()
                                .map_err(|_| self.err(format!("invalid INT payload '{s}'")))?;
                            self.push_primitive(Value::Int(v))?;
                        }
                    }
                }
                // BININT
                b'J' => {
                    let v = i32::from_le_bytes(self.read_exact(4)?.try_into().unwrap());
                    self.push_primitive(Value::Int(v as i64))?;
                }
                // BININT1
                b'K' => {
                    let v = self.read_u8()?;
                    self.push_primitive(Value::Int(v as i64))?;
                }
                // BININT2
                b'M' => {
                    let b = self.read_exact(2)?;
                    let v = u16::from_le_bytes([b[0], b[1]]);
                    self.push_primitive(Value::Int(v as i64))?;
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
                    self.push_primitive(Value::Int(v))?;
                }
                // LONG1
                0x8a => {
                    let n = self.read_u8()? as usize;
                    let bytes = self.read_exact(n)?.to_vec();
                    let v = decode_long(&bytes, self.op_offset)?;
                    self.push_primitive(Value::Int(v))?;
                }
                // LONG4
                0x8b => {
                    let n = self.read_u32()? as i32;
                    if n < 0 || n > 1 << 20 {
                        return Err(self.err(format!("invalid LONG4 length {n}")));
                    }
                    let bytes = self.read_exact(n as usize)?.to_vec();
                    let v = decode_long(&bytes, self.op_offset)?;
                    self.push_primitive(Value::Int(v))?;
                }
                // FLOAT
                b'F' => {
                    let line = self.read_line()?;
                    let s = std::str::from_utf8(line)
                        .map_err(|_| self.err("FLOAT payload is not ASCII"))?;
                    let v: f64 = s
                        .parse()
                        .map_err(|_| self.err(format!("invalid FLOAT payload '{s}'")))?;
                    self.push_primitive(Value::Float(v))?;
                }
                // BINFLOAT (big-endian IEEE 754)
                b'G' => {
                    let b = self.read_exact(8)?;
                    let v = f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                    self.push_primitive(Value::Float(v))?;
                }
                // STRING (protocol 0 quoted string / bytes)
                b'S' => {
                    let line = self.read_line()?;
                    let bytes = parse_quoted(line, self.op_offset)?;
                    self.charge_alloc(bytes.len())?;
                    match String::from_utf8(bytes) {
                        Ok(s) => self.push_primitive(Value::Str(s))?,
                        Err(e) => self.push_primitive(Value::Bytes(e.into_bytes()))?,
                    }
                }
                // BINSTRING / SHORT_BINSTRING (Python 2 byte strings)
                b'T' => {
                    let n = self.read_u32()? as u64;
                    let bytes = self.bytes_payload(n, "BINSTRING")?;
                    self.push_primitive(Value::Bytes(bytes))?;
                }
                b'U' => {
                    let n = self.read_u8()? as u64;
                    let bytes = self.bytes_payload(n, "SHORT_BINSTRING")?;
                    self.push_primitive(Value::Bytes(bytes))?;
                }
                // UNICODE (raw-unicode-escape line)
                b'V' => {
                    let line = self.read_line()?.to_vec();
                    let s = decode_raw_unicode_escape(&line, self.op_offset)?;
                    self.charge_alloc(s.len())?;
                    self.push_primitive(Value::Str(s))?;
                }
                // BINUNICODE / SHORT_BINUNICODE / BINUNICODE8
                b'X' => {
                    let n = self.read_u32()? as u64;
                    let s = self.unicode_payload(n, "BINUNICODE")?;
                    self.push_primitive(Value::Str(s))?;
                }
                0x8c => {
                    let n = self.read_u8()? as u64;
                    let s = self.unicode_payload(n, "SHORT_BINUNICODE")?;
                    self.push_primitive(Value::Str(s))?;
                }
                0x8d => {
                    let n = self.read_u64()?;
                    let s = self.unicode_payload(n, "BINUNICODE8")?;
                    self.push_primitive(Value::Str(s))?;
                }
                // BINBYTES / SHORT_BINBYTES / BINBYTES8 / BYTEARRAY8
                b'B' => {
                    let n = self.read_u32()? as u64;
                    let b = self.bytes_payload(n, "BINBYTES")?;
                    self.push_primitive(Value::Bytes(b))?;
                }
                b'C' => {
                    let n = self.read_u8()? as u64;
                    let b = self.bytes_payload(n, "SHORT_BINBYTES")?;
                    self.push_primitive(Value::Bytes(b))?;
                }
                0x8e => {
                    let n = self.read_u64()?;
                    let b = self.bytes_payload(n, "BINBYTES8")?;
                    self.push_primitive(Value::Bytes(b))?;
                }
                0x96 => {
                    let n = self.read_u64()?;
                    let b = self.bytes_payload(n, "BYTEARRAY8")?;
                    self.push_primitive(Value::Bytes(b))?;
                }
                // EMPTY_TUPLE / TUPLE / TUPLE1..3
                b')' => {
                    let id = self.alloc_container(Value::Tuple(Vec::new()), 0)?;
                    self.push_id(id)?;
                }
                b't' => {
                    let items = self.pop_mark()?;
                    let maxd = self.max_depth_of(&items)?;
                    self.add_container_items(items.len() as u64)?;
                    let id = self.alloc_container(Value::Tuple(items), maxd)?;
                    self.push_id(id)?;
                }
                0x85 | 0x86 | 0x87 => {
                    let n = (op - 0x84) as usize;
                    let mut items = Vec::with_capacity(n);
                    for _ in 0..n {
                        items.push(self.pop_id()?);
                    }
                    items.reverse();
                    let maxd = self.max_depth_of(&items)?;
                    self.add_container_items(items.len() as u64)?;
                    let id = self.alloc_container(Value::Tuple(items), maxd)?;
                    self.push_id(id)?;
                }
                // EMPTY_LIST / LIST / APPEND / APPENDS
                b']' => {
                    let id = self.alloc_container(Value::List(Vec::new()), 0)?;
                    self.push_id(id)?;
                }
                b'l' => {
                    let items = self.pop_mark()?;
                    let maxd = self.max_depth_of(&items)?;
                    self.add_container_items(items.len() as u64)?;
                    let id = self.alloc_container(Value::List(items), maxd)?;
                    self.push_id(id)?;
                }
                b'a' => {
                    let item = self.pop_id()?;
                    let list = self.pop_id()?;
                    if !matches!(self.nodes.get(list).map(|n| &n.value), Some(Value::List(_))) {
                        let kind = self.value_kind(list);
                        return Err(self.err(format!("APPEND target is {kind}, not a list")));
                    }
                    self.add_container_items(1)?;
                    let item_depth = self.node_depth(item)?;
                    if let Some(Value::List(vals)) = self.nodes.get_mut(list).map(|n| &mut n.value)
                    {
                        vals.push(item);
                    }
                    // Preserve the container's structural depth across
                    // repeated mutations; only a deeper new child can raise it.
                    self.raise_depth(list, item_depth)?;
                    self.push_id(list)?;
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    let list = self.pop_id()?;
                    if !matches!(self.nodes.get(list).map(|n| &n.value), Some(Value::List(_))) {
                        let kind = self.value_kind(list);
                        return Err(self.err(format!("APPENDS target is {kind}, not a list")));
                    }
                    self.add_container_items(items.len() as u64)?;
                    let max_new = self.max_depth_of(&items)?;
                    if let Some(Value::List(vals)) = self.nodes.get_mut(list).map(|n| &mut n.value)
                    {
                        vals.extend_from_slice(&items);
                    }
                    self.raise_depth(list, max_new)?;
                    self.push_id(list)?;
                }
                // EMPTY_DICT / DICT / SETITEM / SETITEMS
                b'}' => {
                    let id = self.alloc_container(Value::Dict(Mapping::new()), 0)?;
                    self.push_id(id)?;
                }
                b'd' => {
                    let items = self.pop_mark()?;
                    if items.len() % 2 != 0 {
                        return Err(self.err("DICT requires an even number of stack items"));
                    }
                    let maxd = self.max_depth_of(&items)?;
                    self.add_container_items(items.len() as u64)?;
                    let id = self.alloc_container(Value::Dict(Mapping::new()), maxd)?;
                    for pair in items.chunks(2) {
                        self.insert_mapping(id, pair[0], pair[1], self.op_offset)?;
                    }
                    self.push_id(id)?;
                }
                b's' => {
                    let val = self.pop_id()?;
                    let key = self.pop_id()?;
                    let dict = self.pop_id()?;
                    if !matches!(
                        self.nodes.get(dict).map(|n| &n.value),
                        Some(Value::Dict(_)) | Some(Value::OrderedDict(_))
                    ) {
                        let kind = self.value_kind(dict);
                        return Err(self.err(format!("SETITEM target is {kind}, not a dict")));
                    }
                    self.add_container_items(1)?;
                    self.insert_mapping(dict, key, val, self.op_offset)?;
                    let new_child = self.node_depth(key)?.max(self.node_depth(val)?);
                    self.raise_depth(dict, new_child)?;
                    self.push_id(dict)?;
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    if items.len() % 2 != 0 {
                        return Err(self.err("SETITEMS requires an even number of stack items"));
                    }
                    let dict = self.pop_id()?;
                    if !matches!(
                        self.nodes.get(dict).map(|n| &n.value),
                        Some(Value::Dict(_)) | Some(Value::OrderedDict(_))
                    ) {
                        let kind = self.value_kind(dict);
                        return Err(self.err(format!("SETITEMS target is {kind}, not a dict")));
                    }
                    self.add_container_items(items.len() as u64)?;
                    let mut max_new = 0u16;
                    for pair in items.chunks(2) {
                        max_new = max_new
                            .max(self.node_depth(pair[0])?)
                            .max(self.node_depth(pair[1])?);
                        self.insert_mapping(dict, pair[0], pair[1], self.op_offset)?;
                    }
                    self.raise_depth(dict, max_new)?;
                    self.push_id(dict)?;
                }
                // EMPTY_SET / ADDITEMS / FROZENSET
                0x8f => {
                    let id = self.alloc_container(Value::Set(Vec::new()), 0)?;
                    self.push_id(id)?;
                }
                0x90 => {
                    let items = self.pop_mark()?;
                    let set = self.pop_id()?;
                    if !matches!(self.nodes.get(set).map(|n| &n.value), Some(Value::Set(_))) {
                        let kind = self.value_kind(set);
                        return Err(self.err(format!("ADDITEMS target is {kind}, not a set")));
                    }
                    self.add_container_items(items.len() as u64)?;
                    let max_new = self.max_depth_of(&items)?;
                    // Deduplicate small sets by value; large sets use identity
                    // only to avoid quadratic work on adversarial inputs.
                    let dedup = match self.nodes.get(set).map(|n| &n.value) {
                        Some(Value::Set(v)) => v.len() <= 1024,
                        _ => false,
                    };
                    let existing: Vec<ValId> = if dedup {
                        match self.nodes.get(set).map(|n| &n.value) {
                            Some(Value::Set(v)) => v.clone(),
                            _ => Vec::new(),
                        }
                    } else {
                        Vec::new()
                    };
                    let new_items: Vec<ValId> = if dedup {
                        let mut out = Vec::new();
                        for it in items {
                            if existing.iter().any(|&v| self.values_equal(v, it))
                                || out.iter().any(|&v| self.values_equal(v, it))
                            {
                                continue;
                            }
                            out.push(it);
                        }
                        out
                    } else {
                        items
                    };
                    if let Some(Value::Set(vals)) = self.nodes.get_mut(set).map(|n| &mut n.value) {
                        vals.extend_from_slice(&new_items);
                    }
                    self.raise_depth(set, max_new)?;
                    self.push_id(set)?;
                }
                0x91 => {
                    let items = self.pop_mark()?;
                    let maxd = self.max_depth_of(&items)?;
                    self.add_container_items(items.len() as u64)?;
                    let id = self.alloc_container(Value::Set(items), maxd)?;
                    self.push_id(id)?;
                }
                // GLOBAL
                b'c' => {
                    let module = self.line_str("GLOBAL module")?;
                    let name = self.line_str("GLOBAL name")?;
                    let g = resolve_global(&module, &name).map_err(|e| self.err(e))?;
                    self.push_primitive(Value::Global(g))?;
                }
                // STACK_GLOBAL
                0x93 => {
                    let name = self.pop_id()?;
                    let module = self.pop_id()?;
                    let (module, name) = {
                        let m = match self.nodes.get(module).map(|n| &n.value) {
                            Some(Value::Str(s)) => s.clone(),
                            _ => return Err(self.err("STACK_GLOBAL requires two string operands")),
                        };
                        let n = match self.nodes.get(name).map(|n| &n.value) {
                            Some(Value::Str(s)) => s.clone(),
                            _ => return Err(self.err("STACK_GLOBAL requires two string operands")),
                        };
                        (m, n)
                    };
                    let g = resolve_global(&module, &name).map_err(|e| self.err(e))?;
                    self.push_primitive(Value::Global(g))?;
                }
                // REDUCE
                b'R' => {
                    let args = self.pop_id()?;
                    let func = self.pop_id()?;
                    let id = self.call(func, args)?;
                    self.push_id(id)?;
                }
                // BUILD: metadata state is ignored; the mapping/OrderedDict
                // keeps its structural depth (only mutation ops preserve depth).
                b'b' => {
                    let state = self.pop_id()?;
                    let obj = self.pop_id()?;
                    let ok = matches!(
                        self.nodes.get(obj).map(|n| &n.value),
                        Some(Value::OrderedDict(_)) | Some(Value::Dict(_))
                    );
                    if !ok {
                        let kind = self.value_kind(obj);
                        return Err(self.err(format!("BUILD state is not supported for {kind}")));
                    }
                    self.check_ignored_object(state, "state", self.op_offset)?;
                    if matches!(self.nodes.get(obj).map(|n| &n.value), Some(Value::Dict(_))) {
                        let old = std::mem::replace(&mut self.nodes[obj].value, Value::None);
                        if let Value::Dict(m) = old {
                            self.nodes[obj].value = Value::OrderedDict(m);
                        }
                    }
                    self.push_id(obj)?;
                }
                // NEWOBJ
                0x81 => {
                    let args = self.pop_id()?;
                    let cls = self.pop_id()?;
                    let id = self.call(cls, args)?;
                    self.push_id(id)?;
                }
                // NEWOBJ_EX
                0x92 => {
                    let kwargs = self.pop_id()?;
                    let args = self.pop_id()?;
                    let cls = self.pop_id()?;
                    let empty = match self.nodes.get(kwargs).map(|n| &n.value) {
                        Some(Value::Dict(m)) | Some(Value::OrderedDict(m)) => m.items.is_empty(),
                        _ => false,
                    };
                    if !empty {
                        let kind = self.value_kind(kwargs);
                        return Err(self.err(format!(
                            "NEWOBJ_EX keyword arguments are not supported ({kind})"
                        )));
                    }
                    let id = self.call(cls, args)?;
                    self.push_id(id)?;
                }
                // OBJ
                b'o' => {
                    let items = self.pop_mark()?;
                    let mut it = items.into_iter();
                    let cls = it
                        .next()
                        .ok_or_else(|| self.err("OBJ requires a class on the stack"))?;
                    let rest: Vec<ValId> = it.collect();
                    let maxd = self.max_depth_of(&rest)?;
                    self.add_container_items(rest.len() as u64)?;
                    let args = self.alloc_container(Value::Tuple(rest), maxd)?;
                    let id = self.call(cls, args)?;
                    self.push_id(id)?;
                }
                // INST
                b'i' => {
                    let module = self.line_str("INST module")?;
                    let name = self.line_str("INST name")?;
                    let g = resolve_global(&module, &name).map_err(|e| self.err(e))?;
                    let items = self.pop_mark()?;
                    let maxd = self.max_depth_of(&items)?;
                    self.add_container_items(items.len() as u64)?;
                    let args = self.alloc_container(Value::Tuple(items), maxd)?;
                    let cls = self.alloc_node(Value::Global(g), 0)?;
                    let id = self.call(cls, args)?;
                    self.push_id(id)?;
                }
                // PERSID (text form)
                b'P' => {
                    let line = self.line_str("PERSID")?;
                    self.push_primitive(Value::PersistentId(line))?;
                }
                // BINPERSID
                b'Q' => {
                    let pid = self.pop_id()?;
                    let storage = self.make_storage_ref(pid)?;
                    self.push_primitive(Value::StorageRef(storage))?;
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

    fn make_storage_ref(&self, value: ValId) -> Result<StorageRef, FormatError> {
        let items: &[ValId] = match self.nodes.get(value).map(|n| &n.value) {
            Some(Value::Tuple(items)) => items,
            Some(Value::PersistentId(id)) => {
                return Err(self.err(format!(
                "text PERSID persistent id '{id}' is not supported as a tensor storage reference"
            )))
            }
            Some(other) => {
                return Err(self.err(format!(
                    "BINPERSID expects a tuple, got {}",
                    value_kind(other)
                )))
            }
            None => return Err(self.err("invalid pickle value reference")),
        };
        if items.len() != 5 {
            return Err(self.err(format!(
                "unsupported persistent id with {} elements (expected 5: 'storage', storage_type, key, location, numel)",
                items.len()
            )));
        }
        let node_val = |id: ValId| -> Result<&Value, FormatError> {
            self.nodes
                .get(id)
                .map(|n| &n.value)
                .ok_or_else(|| self.err("invalid pickle value reference"))
        };
        let Value::Str(tag) = node_val(items[0])? else {
            return Err(self.err("unsupported persistent id (first element must be 'storage')"));
        };
        if tag != "storage" {
            return Err(self.err(format!(
                "unsupported persistent id type '{tag}' (only 'storage' is allowed)"
            )));
        }
        let Value::Global(Global::StorageType(storage_type)) = node_val(items[1])? else {
            return Err(
                self.err("persistent id storage type is not an allowlisted torch storage class")
            );
        };
        let storage_type = *storage_type;
        let Value::Str(key) = node_val(items[2])? else {
            return Err(self.err("persistent id storage key is not a string"));
        };
        let Value::Str(location) = node_val(items[3])? else {
            return Err(self.err("persistent id location is not a string"));
        };
        if location != "cpu" {
            return Err(self.err(format!(
                "tensor storage on location '{location}' is not supported; save the checkpoint from CPU tensors"
            )));
        }
        let Value::Int(numel) = node_val(items[4])? else {
            return Err(self.err("persistent id storage element count is not an integer"));
        };
        if *numel < 0 {
            return Err(self.err("persistent id storage element count is negative"));
        }
        Ok(StorageRef {
            storage_type,
            key: key.clone(),
            location: location.clone(),
            numel: *numel as u64,
        })
    }

    /// Execute an allowlisted callable on `args_id` (a tuple of argument ids)
    /// and allocate/return the result node.
    fn call(&mut self, func_id: ValId, args_id: ValId) -> Result<ValId, FormatError> {
        let g = match self.nodes.get(func_id).map(|n| &n.value) {
            Some(Value::Global(g)) => g.clone(),
            Some(other) => {
                return Err(self.err(format!(
                    "REDUCE/NEWOBJ target is {}, not an allowlisted global",
                    value_kind(other)
                )))
            }
            None => return Err(self.err("invalid pickle value reference")),
        };
        let args_depth = self.node_depth(args_id)?;
        let args_len = match self.nodes.get(args_id).map(|n| &n.value) {
            Some(Value::Tuple(items)) => items.len(),
            Some(other) => {
                return Err(self.err(format!(
                    "{} expects a tuple of arguments, got {}",
                    g.display(),
                    value_kind(other)
                )))
            }
            None => return Err(self.err("invalid pickle value reference")),
        };
        // Validate argument counts BEFORE copying any argument ids, so a huge
        // memoized argument tuple is rejected without cloning it.
        match &g {
            Global::OrderedDict => {
                if args_len > 1 {
                    return Err(self.err(format!(
                        "collections.OrderedDict called with {args_len} arguments"
                    )));
                }
            }
            Global::TorchSize => {
                if args_len != 1 {
                    return Err(
                        self.err("torch.Size expects a single tuple/list argument of integers")
                    );
                }
            }
            Global::RebuildTensorV2 | Global::RebuildTensorV3 => {
                let is_v3 = matches!(g, Global::RebuildTensorV3);
                let (lo, hi) = if is_v3 { (7, 8) } else { (6, 7) };
                if args_len < lo || args_len > hi {
                    return Err(self.err(format!(
                        "{} expects {lo} or {hi} arguments, got {args_len}",
                        g.display()
                    )));
                }
            }
            Global::RebuildParameter | Global::RebuildParameterWithState => {
                let want = if matches!(g, Global::RebuildParameter) {
                    3
                } else {
                    4
                };
                if args_len != want {
                    return Err(self.err(format!(
                        "{} expects {want} arguments, got {args_len}",
                        g.display()
                    )));
                }
            }
            Global::CodecsEncode => {
                if args_len != 2 {
                    return Err(self.err(format!(
                        "_codecs.encode expects 2 arguments, got {args_len}"
                    )));
                }
            }
            Global::StorageType(_) | Global::DType(_) => {
                return Err(self.err(format!("{} is a marker and cannot be called", g.display())));
            }
        }
        let args: Vec<ValId> = match &self.nodes[args_id].value {
            Value::Tuple(items) => items.clone(),
            _ => unreachable!(),
        };
        let result_depth = bump_depth(args_depth, 1, self.op_offset)?;
        match g {
            Global::OrderedDict => match args.len() {
                0 => {
                    let id = self.alloc_container(Value::OrderedDict(Mapping::new()), 0)?;
                    Ok(id)
                }
                1 => {
                    let arg0 = args[0];
                    enum CopyArg {
                        Mapping(Vec<(ValId, ValId)>),
                        Pairs(Vec<ValId>),
                        Unsupported,
                    }
                    let shape_kind = match self.nodes.get(arg0).map(|n| &n.value) {
                        Some(Value::Dict(m)) | Some(Value::OrderedDict(m)) => {
                            Some((true, m.items.len()))
                        }
                        Some(Value::List(p)) => Some((false, p.len())),
                        _ => None,
                    };
                    let Some((is_mapping, len)) = shape_kind else {
                        let kind = self.value_kind(arg0);
                        return Err(self.err(format!(
                            "collections.OrderedDict argument of type {kind} is not supported"
                        )));
                    };
                    if !is_mapping && len % 2 != 0 {
                        return Err(self.err("OrderedDict list argument has odd length"));
                    }
                    let items_to_add = if is_mapping { len } else { len / 2 };
                    self.add_container_items(items_to_add as u64)?;
                    let copy = match self.nodes.get(arg0).map(|n| &n.value) {
                        Some(Value::Dict(m)) | Some(Value::OrderedDict(m)) => {
                            CopyArg::Mapping(m.items.clone())
                        }
                        Some(Value::List(p)) => CopyArg::Pairs(p.clone()),
                        _ => CopyArg::Unsupported,
                    };
                    match copy {
                        CopyArg::Mapping(items) => {
                            let mut child_max = 0u16;
                            for &(k, v) in &items {
                                child_max =
                                    child_max.max(self.node_depth(k)?).max(self.node_depth(v)?);
                            }
                            let id = self
                                .alloc_container(Value::OrderedDict(Mapping::new()), child_max)?;
                            for (k, v) in items {
                                self.insert_mapping(id, k, v, self.op_offset)?;
                            }
                            Ok(id)
                        }
                        CopyArg::Pairs(pairs) => {
                            let mut child_max = 0u16;
                            for &p in &pairs {
                                child_max = child_max.max(self.node_depth(p)?);
                            }
                            let id = self
                                .alloc_container(Value::OrderedDict(Mapping::new()), child_max)?;
                            for pair in pairs.chunks(2) {
                                self.insert_mapping(id, pair[0], pair[1], self.op_offset)?;
                            }
                            Ok(id)
                        }
                        CopyArg::Unsupported => {
                            let kind = self.value_kind(arg0);
                            Err(self.err(format!(
                                "collections.OrderedDict argument of type {kind} is not supported"
                            )))
                        }
                    }
                }
                _ => unreachable!(),
            },
            Global::TorchSize => {
                let arg0 = args[0];
                let seq_len = match self.nodes.get(arg0).map(|n| &n.value) {
                    Some(Value::Tuple(t)) | Some(Value::List(t)) => Some(t.len()),
                    _ => None,
                }
                .ok_or_else(|| {
                    self.err("torch.Size expects a single tuple/list argument of integers")
                })?;
                // Validate every element is an integer before copying ids.
                let mut bad_kind: Option<&'static str> = None;
                if let Some(Value::Tuple(t) | Value::List(t)) =
                    self.nodes.get(arg0).map(|n| &n.value)
                {
                    for &id in t {
                        match self.nodes.get(id).map(|n| &n.value) {
                            Some(Value::Int(_)) => {}
                            Some(other) => {
                                bad_kind = Some(value_kind(other));
                                break;
                            }
                            None => return Err(self.err("invalid pickle value reference")),
                        }
                    }
                }
                if let Some(kind) = bad_kind {
                    return Err(self.err(format!("torch.Size element is {kind}, not an integer")));
                }
                self.add_container_items(seq_len as u64)?;
                let ids: Vec<ValId> = match &self.nodes[arg0].value {
                    Value::Tuple(t) | Value::List(t) => t.clone(),
                    _ => unreachable!(),
                };
                let id = self.alloc_container(Value::Tuple(ids), 0)?;
                Ok(id)
            }
            Global::RebuildTensorV2 | Global::RebuildTensorV3 => {
                let is_v3 = matches!(g, Global::RebuildTensorV3);
                let storage = match self.arg_node(&args, 0, "storage")? {
                    Value::StorageRef(s) => s.clone(),
                    other => {
                        return Err(self.err(format!(
                            "{} first argument is {}, not a storage reference",
                            g.display(),
                            value_kind(other)
                        )))
                    }
                };
                let storage_offset = match self.arg_node(&args, 1, "storage_offset")? {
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
                let shape = self.int_tuple(args[2], "size", self.op_offset, Some(MAX_RANK))?;
                let stride = self.int_tuple(args[3], "stride", self.op_offset, Some(MAX_RANK))?;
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
                if !matches!(self.arg_node(&args, 4, "requires_grad")?, Value::Bool(_)) {
                    let kind = self.value_kind(args[4]);
                    return Err(self.err(format!(
                        "{} requires_grad is {kind}, not a bool",
                        g.display()
                    )));
                }
                self.check_ignored_object(args[5], "backward_hooks", self.op_offset)?;
                let mut dtype = storage.storage_type.dtype();
                if is_v3 {
                    let marker = match self.nodes.get(args[6]).map(|n| &n.value) {
                        Some(Value::Global(Global::DType(marker))) => *marker,
                        _ => {
                            return Err(self.err(format!(
                                "{} dtype argument is not an allowlisted torch dtype marker",
                                g.display()
                            )))
                        }
                    };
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
                    if let Some(&meta) = args.get(7) {
                        self.check_ignored_object(meta, "metadata", self.op_offset)?;
                    }
                } else if let Some(&meta) = args.get(6) {
                    self.check_ignored_object(meta, "metadata", self.op_offset)?;
                }
                let id = self.alloc_node(
                    Value::Tensor(PickleTensor {
                        storage,
                        storage_offset,
                        shape,
                        stride,
                        dtype,
                    }),
                    result_depth,
                )?;
                Ok(id)
            }
            Global::RebuildParameter | Global::RebuildParameterWithState => {
                let want = if matches!(g, Global::RebuildParameter) {
                    3
                } else {
                    4
                };
                let tensor = match self.arg_node(&args, 0, "data")? {
                    Value::Tensor(t) => t.clone(),
                    other => {
                        return Err(self.err(format!(
                            "{} first argument is {}, not a tensor",
                            g.display(),
                            value_kind(other)
                        )))
                    }
                };
                if !matches!(self.arg_node(&args, 1, "requires_grad")?, Value::Bool(_)) {
                    let kind = self.value_kind(args[1]);
                    return Err(self.err(format!(
                        "{} requires_grad is {kind}, not a bool",
                        g.display()
                    )));
                }
                self.check_ignored_object(args[2], "backward_hooks", self.op_offset)?;
                if want == 4 {
                    self.check_ignored_object(args[3], "state", self.op_offset)?;
                }
                let id = self.alloc_node(Value::Tensor(tensor), result_depth)?;
                Ok(id)
            }
            Global::CodecsEncode => {
                let encoding = match self.arg_node(&args, 1, "encoding")? {
                    Value::Str(s) => s.clone(),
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
                let (arg_is_bytes, arg_len) = match self.arg_node(&args, 0, "value")? {
                    Value::Bytes(b) => (true, b.len()),
                    Value::Str(s) => (false, s.len()),
                    other => {
                        return Err(self.err(format!(
                            "_codecs.encode argument is {}, not str or bytes",
                            value_kind(other)
                        )))
                    }
                };
                let bytes = if arg_is_bytes {
                    self.charge_alloc(arg_len)?;
                    match self.arg_node(&args, 0, "value")? {
                        Value::Bytes(b) => b.clone(),
                        _ => unreachable!(),
                    }
                } else {
                    // UTF-8 byte length is an upper bound on the latin1 output.
                    self.charge_alloc(arg_len)?;
                    let mut out = Vec::with_capacity(arg_len);
                    match self.arg_node(&args, 0, "value")? {
                        Value::Str(s) => {
                            for ch in s.chars() {
                                let cp = ch as u32;
                                if cp > 0xFF {
                                    return Err(self.err(format!(
                                        "_codecs.encode latin1 cannot encode U+{cp:04X}"
                                    )));
                                }
                                out.push(cp as u8);
                            }
                        }
                        _ => unreachable!(),
                    }
                    out
                };
                let id = self.alloc_node(Value::Bytes(bytes), result_depth)?;
                Ok(id)
            }
            Global::StorageType(_) | Global::DType(_) => unreachable!(),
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
        let root = self.pop_id()?;
        let items: Vec<(ValId, ValId)> = match self.nodes.get(root).map(|n| &n.value) {
            Some(Value::Dict(m)) | Some(Value::OrderedDict(m)) => m.items.clone(),
            Some(other) => {
                return Err(self.err(format!(
                    "top-level pickled object is {}, expected a state dict mapping",
                    value_kind(other)
                )))
            }
            None => return Err(self.err("invalid pickle value reference")),
        };
        let mut entries: Vec<(String, PickleTensor)> = Vec::new();
        let mut warnings = Vec::new();
        for (k, v) in items {
            let key = match self.nodes.get(k).map(|n| &n.value) {
                Some(Value::Str(s)) => s.clone(),
                Some(other) => {
                    return Err(self.err(format!(
                        "state dict key {} is not a string",
                        self.describe_key_value(other, k)
                    )))
                }
                None => return Err(self.err("invalid pickle value reference")),
            };
            match self.nodes.get(v).map(|n| &n.value) {
                Some(Value::Tensor(t)) => entries.push((key, t.clone())),
                Some(Value::None) => {}
                Some(other) => {
                    warnings.push(format!(
                        "ignoring non-tensor state entry '{key}' ({})",
                        value_kind(other)
                    ));
                }
                None => return Err(self.err("invalid pickle value reference")),
            }
        }
        Ok(ParsedStateDict { entries, warnings })
    }

    fn describe_key_value(&self, v: &Value, id: ValId) -> String {
        match v {
            Value::Str(s) => {
                let mut shown: String = s.chars().take(64).collect();
                if s.chars().count() > 64 {
                    shown.push_str("...");
                }
                format!("'{shown}'")
            }
            Value::Int(i) => i.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Bytes(b) => format!("<bytes len {}>", b.len()),
            _ => format!("<{}>", self.value_kind(id)),
        }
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

    #[test]
    fn flat_mutations_preserve_depth_and_deep_nesting_still_rejects() {
        // Protocol-2 OrderedDict with 70 SETITEMS batches of 100 keys each:
        // structural depth stays 1 (the old code incremented it per batch and
        // rejected after 64 batches).
        let mut pkl = vec![0x80, 0x02];
        pkl.extend_from_slice(b"ccollections\nOrderedDict\n)R");
        for batch in 0..70u32 {
            pkl.push(b'(');
            for i in 0..100u32 {
                let key = format!("k{}_{}", batch, i);
                pkl.push(b'X');
                pkl.extend_from_slice(&(key.len() as u32).to_le_bytes());
                pkl.extend_from_slice(key.as_bytes());
                pkl.push(b'N');
            }
            pkl.push(b'u');
        }
        pkl.push(b'.');
        let parsed = parse_state_dict(&pkl).unwrap();
        assert!(parsed.entries.is_empty());
        assert!(parsed.warnings.is_empty());

        // Repeated APPEND on one list (70 times) also keeps depth 2 (dict ->
        // list), not 71.
        let mut pkl = vec![0x80, 0x02, b'}'];
        pkl.push(b'X');
        pkl.extend_from_slice(&1u32.to_le_bytes());
        pkl.push(b'l');
        pkl.push(b']'); // empty list on stack
        for _ in 0..70 {
            pkl.push(b'K');
            pkl.push(1);
            pkl.push(b'a');
        }
        pkl.push(b's');
        pkl.push(b'.');
        let parsed = parse_state_dict(&pkl).unwrap();
        assert!(parsed.entries.is_empty());
        assert_eq!(parsed.warnings.len(), 1);
        assert!(parsed.warnings[0].contains("non-tensor state entry 'l' (list)"));

        // Deep nesting beyond 64 levels is still rejected (TUPLE1 chain).
        let mut deep = vec![0x80, 0x02, b'K', 0];
        for _ in 0..70 {
            deep.push(0x85);
        }
        deep.push(b'.');
        let err = parse_state_dict(&deep).unwrap_err();
        assert!(err.to_string().contains("nesting depth"), "{err}");
    }

    #[test]
    fn memo_and_dup_share_ids_without_clone_amplification() {
        // 1 MiB string held on the stack; 10k DUP+BINPUT+POP and 10k
        // BINGET+POP loops must be O(1) per op (no deep clones).
        let big = vec![b'a'; 1 << 20];
        let mut pkl = vec![0x80, 0x02, b'}'];
        pkl.push(b'X');
        pkl.extend_from_slice(&1u32.to_le_bytes());
        pkl.push(b'k');
        pkl.push(b'X');
        pkl.extend_from_slice(&(big.len() as u32).to_le_bytes());
        pkl.extend_from_slice(&big);
        for i in 0..10_000u32 {
            pkl.push(b'2'); // DUP
            pkl.push(b'r'); // LONG_BINPUT
            pkl.extend_from_slice(&(300 + (i % 8)).to_le_bytes());
            pkl.push(b'0'); // POP
            pkl.push(b'j'); // LONG_BINGET
            pkl.extend_from_slice(&(300 + (i % 8)).to_le_bytes());
            pkl.push(b'0'); // POP
        }
        pkl.push(b's');
        pkl.push(b'.');
        let start = std::time::Instant::now();
        let parsed = parse_state_dict(&pkl).unwrap();
        assert!(parsed.entries.is_empty());
        assert_eq!(
            parsed.warnings,
            vec!["ignoring non-tensor state entry 'k' (str)"]
        );
        assert!(
            start.elapsed().as_secs() < 10,
            "memo/DUP loops took too long: {:?}",
            start.elapsed()
        );

        // Arena alias semantics and cycles: one memoized list mutated through
        // aliases, then appended to itself; the VM rejects the non-mapping
        // top-level result and drops the cyclic arena without recursion.
        // PROTO2; EMPTY_LIST; BINPUT 0; alias append 1; pop; alias append 2;
        // pop; self-append (cycle); POP; STOP.
        let mut cyc = vec![0x80, 0x02, b']', b'q', 0];
        for v in [1u8, 2u8] {
            cyc.push(b'h');
            cyc.push(0);
            cyc.push(b'K');
            cyc.push(v);
            cyc.push(b'a');
            cyc.push(b'0');
        }
        cyc.extend_from_slice(b"h\x00h\x00a0.");
        let mut vm = Vm::new(&cyc);
        let err = vm.run().unwrap_err();
        assert!(
            err.to_string().contains("expected a state dict mapping"),
            "{err}"
        );
        assert_eq!(vm.memo.len(), 1);
        let list_id = vm.memo[0].expect("memoized list");
        let items = match &vm.nodes[list_id].value {
            Value::List(items) => items.clone(),
            other => panic!("expected list, got {other:?}"),
        };
        assert_eq!(items.len(), 3);
        assert_eq!(vm.value_kind(items[0]), "int");
        assert_eq!(vm.value_kind(items[1]), "int");
        assert_eq!(items[2], list_id, "self-append must alias the same node");
        let ints: Vec<i64> = items[..2]
            .iter()
            .map(|&id| match &vm.nodes[id].value {
                Value::Int(i) => *i,
                other => panic!("expected int, got {other:?}"),
            })
            .collect();
        assert_eq!(ints, vec![1, 2]);
        // Appending the depth-1 list to itself raises depth to 2 once (child
        // depth + 1) and stays bounded rather than overflowing or recurse.
        assert_eq!(vm.nodes[list_id].depth, 2);
    }
}
