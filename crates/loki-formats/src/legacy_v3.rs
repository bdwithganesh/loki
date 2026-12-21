//! Legacy v3 container (`.ninfer`) reader.
//!
//! Layout: a 32-byte header (`NINFER\0\x03` magic, little-endian `u64` JSON
//! metadata length, 16-byte digest), JSON metadata starting at offset 32, and
//! a payload aligned up to 4 KiB (`align_up(32 + json_len, 4096)`).
//!
//! Metadata describes `components` (per-component configs and resource maps),
//! `objects` (packed tensors in GGUF block layouts or contiguous little-endian
//! elements, plus raw-byte resources), `bindings` (parameter name -> whole
//! object or element ranges inside an object), `uses`, `metadata`,
//! `provenance` and `files`. Object offsets are relative to the payload start;
//! binding ranges are flat element indices in the object's logical row-major
//! tensor, not byte offsets.
//!
//! Parsing is header-only and bounded: the JSON metadata is capped at 64 MiB,
//! every arithmetic operation is checked, object ranges must stay inside the
//! payload and must not overlap, and tensor shapes/formats/layouts are
//! validated against `loki-gguf` block sizes.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use loki_gguf::{tensor_byte_len, GgmlType};
use serde::Deserialize;

use crate::error::{io_at, FormatError};

pub const MAGIC: &[u8; 8] = b"NINFER\0\x03";
pub const MAGIC_LABEL: &str = "NINFER\\0\\x03";
pub const HEADER_BYTES: u64 = 32;
pub const PAYLOAD_ALIGN: u64 = 4096;
/// Maximum accepted JSON metadata length (64 MiB).
pub const MAX_JSON_BYTES: u64 = 64 << 20;
pub const MAX_OBJECTS: usize = 1_000_000;
pub const MAX_BINDINGS: usize = 5_000_000;
pub const MAX_PARTS_PER_BINDING: usize = 4096;
pub const MAX_COMPONENTS: usize = 64;
pub const MAX_SHAPE_DIMS: usize = 4;

fn container(detail: impl Into<String>) -> FormatError {
    FormatError::Container {
        detail: detail.into(),
    }
}

fn layout(detail: impl Into<String>) -> FormatError {
    FormatError::UnsupportedLayout {
        detail: detail.into(),
    }
}

fn corrupt(name: &str, detail: impl Into<String>) -> FormatError {
    FormatError::CorruptTensor {
        name: name.to_string(),
        detail: detail.into(),
    }
}

// ---------------------------------------------------------------------------
// Raw JSON schema (unknown fields are ignored; all fields validated manually)
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawMeta {
    components: BTreeMap<String, RawComponent>,
    objects: Vec<RawObject>,
    bindings: BTreeMap<String, RawBinding>,
    uses: Vec<RawUse>,
    metadata: BTreeMap<String, serde_json::Value>,
    provenance: Option<serde_json::Value>,
    files: Vec<RawFile>,
}

/// `uses` entries are counted only; their fields are ignored and the entry is
/// zero-sized so a large uses list cannot amplify the JSON size cap.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawUse {}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawComponent {
    config: Option<serde_json::Value>,
    resources: BTreeMap<String, String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawObject {
    id: Option<String>,
    kind: Option<String>,
    format: Option<String>,
    layout: Option<String>,
    encoding: Option<String>,
    shape: Option<Vec<u64>>,
    offset: Option<u64>,
    bytes: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawBinding {
    object: Option<String>,
    parts: Option<Vec<RawPart>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawPart {
    object: Option<String>,
    range: Option<Vec<u64>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawFile {
    path: Option<String>,
    payload_bytes: Option<u64>,
}

// ---------------------------------------------------------------------------
// Public typed model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TensorObject {
    pub id: String,
    /// Canonical GGML type for the object's `format`.
    pub ty: GgmlType,
    /// Raw `format` string from the container (e.g. `gguf_q8_0`, `bf16`).
    pub format: String,
    pub layout: String,
    /// Torch-order shape (`[out, in]` for matrices; last dimension contiguous).
    pub shape: Vec<u64>,
    pub numel: u64,
    /// Byte offset relative to the payload start.
    pub offset: u64,
    pub bytes: u64,
    /// Absolute byte offset in the container file.
    pub abs_offset: u64,
}

#[derive(Debug, Clone)]
pub struct ResourceObject {
    pub id: String,
    pub encoding: String,
    /// Byte offset relative to the payload start.
    pub offset: u64,
    pub bytes: u64,
    /// Absolute byte offset in the container file.
    pub abs_offset: u64,
}

#[derive(Debug, Clone)]
pub enum Object {
    Tensor(TensorObject),
    Resource(ResourceObject),
}

impl Object {
    pub fn id(&self) -> &str {
        match self {
            Object::Tensor(t) => &t.id,
            Object::Resource(r) => &r.id,
        }
    }

    pub fn offset(&self) -> u64 {
        match self {
            Object::Tensor(t) => t.offset,
            Object::Resource(r) => r.offset,
        }
    }

    pub fn bytes(&self) -> u64 {
        match self {
            Object::Tensor(t) => t.bytes,
            Object::Resource(r) => r.bytes,
        }
    }

    pub fn abs_offset(&self) -> u64 {
        match self {
            Object::Tensor(t) => t.abs_offset,
            Object::Resource(r) => r.abs_offset,
        }
    }
}

/// One component entry (`text`, `ngram`, `vision`, `mtp`, ...).
#[derive(Debug, Clone)]
pub struct ComponentInfo {
    pub name: String,
    /// Raw component `config` object.
    pub config: Option<serde_json::Value>,
    /// Resource alias -> resource object id.
    pub resources: BTreeMap<String, String>,
    /// `config.architectures[0]` when present.
    pub architecture: Option<String>,
    /// `config.model_type` when present.
    pub model_type: Option<String>,
}

/// One part of a binding: an element range inside a tensor object.
#[derive(Debug, Clone, Copy)]
pub struct BindingPart {
    /// Index into [`LegacyV3File::objects`].
    pub object: usize,
    pub elem_start: u64,
    pub elem_end: u64,
}

#[derive(Debug, Clone)]
pub struct Binding {
    /// Index into [`LegacyV3File::objects`].
    pub object: usize,
    /// Empty for a whole-object binding; one or more contiguous element ranges
    /// otherwise (consecutive in the same object, concatenated as one slice).
    pub parts: Vec<BindingPart>,
}

/// A binding resolved to a contiguous byte slice of one tensor object.
#[derive(Debug, Clone)]
pub struct ResolvedBinding {
    pub object_index: usize,
    pub ty: GgmlType,
    /// Absolute file offset of the first byte of the bound slice.
    pub abs_offset: u64,
    pub byte_len: u64,
    /// Torch-order shape of the bound parameter.
    pub shape: Vec<u64>,
    pub elem_start: u64,
    pub elem_count: u64,
    pub full_object: bool,
}

#[derive(Debug, Clone)]
pub struct LegacyFileEntry {
    pub path: Option<String>,
    pub payload_bytes: Option<u64>,
}

/// A parsed legacy v3 container header and metadata document.
#[derive(Debug)]
pub struct LegacyV3File {
    path: PathBuf,
    file_len: u64,
    json_len: u64,
    digest: [u8; 16],
    payload_start: u64,
    metadata: BTreeMap<String, serde_json::Value>,
    provenance: Option<serde_json::Value>,
    files: Vec<LegacyFileEntry>,
    components: BTreeMap<String, ComponentInfo>,
    objects: Vec<Object>,
    object_index: HashMap<String, usize>,
    bindings: BTreeMap<String, Binding>,
    uses_count: usize,
    bindings_with_parts: usize,
}

/// Map a container `format` string to a GGML type.
pub fn legacy_format_to_ggml(format: &str) -> Option<GgmlType> {
    let lower = format.to_ascii_lowercase();
    let gguf_name = match lower.as_str() {
        "fp32" | "f32" => return Some(GgmlType::F32),
        "fp16" | "f16" => return Some(GgmlType::F16),
        "bf16" => return Some(GgmlType::BF16),
        "int32" | "i32" => return Some(GgmlType::I32),
        "int16" | "i16" => return Some(GgmlType::I16),
        "int64" | "i64" => return Some(GgmlType::I64),
        "int8" | "i8" => return Some(GgmlType::I8),
        "fp64" | "f64" => return Some(GgmlType::F64),
        other => other.strip_prefix("gguf_")?,
    };
    let ty = match gguf_name {
        "q4_0" => GgmlType::Q4_0,
        "q4_1" => GgmlType::Q4_1,
        "q5_0" => GgmlType::Q5_0,
        "q5_1" => GgmlType::Q5_1,
        "q8_0" => GgmlType::Q8_0,
        "q8_1" => GgmlType::Q8_1,
        "q2_k" => GgmlType::Q2_K,
        "q3_k" => GgmlType::Q3_K,
        "q4_k" => GgmlType::Q4_K,
        "q5_k" => GgmlType::Q5_K,
        "q6_k" => GgmlType::Q6_K,
        "q2_0" => GgmlType::Q2_0,
        "q1_0" => GgmlType::Q1_0,
        "q8_k" => GgmlType::Q8_K,
        "iq2_xxs" => GgmlType::IQ2_XXS,
        "iq2_xs" => GgmlType::IQ2_XS,
        "iq3_xxs" => GgmlType::IQ3_XXS,
        "iq1_s" => GgmlType::IQ1_S,
        "iq4_nl" => GgmlType::IQ4_NL,
        "iq3_s" => GgmlType::IQ3_S,
        "iq2_s" => GgmlType::IQ2_S,
        "iq4_xs" => GgmlType::IQ4_XS,
        "iq1_m" => GgmlType::IQ1_M,
        "mxfp4" => GgmlType::MXFP4,
        "nvfp4" => GgmlType::NVFP4,
        "tq1_0" => GgmlType::TQ1_0,
        "tq2_0" => GgmlType::TQ2_0,
        "q4_0_4_4" => GgmlType::Q4_0_4_4,
        "q4_0_4_8" => GgmlType::Q4_0_4_8,
        "q4_0_8_8" => GgmlType::Q4_0_8_8,
        "ptq1_0" => GgmlType::PTQ1_0,
        _ => return None,
    };
    Some(ty)
}

fn json_str_field<'a>(value: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    value.get(key).and_then(|v| v.as_str())
}

fn checked_add(a: u64, b: u64, what: &str) -> Result<u64, FormatError> {
    a.checked_add(b)
        .ok_or_else(|| container(format!("{what} overflows u64")))
}

/// Round `value` up to the next multiple of `align` (checked).
fn align_up(value: u64, align: u64) -> Result<u64, FormatError> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        checked_add(value, align - rem, "payload alignment")
    }
}

impl LegacyV3File {
    /// Parse and validate a legacy v3 container header and JSON metadata.
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let mut file = File::open(path).map_err(|e| io_at(path, e))?;
        let file_len = file.metadata().map_err(|e| io_at(path, e))?.len();
        Self::parse(&mut file, path, file_len)
    }

    fn parse(file: &mut File, path: &Path, file_len: u64) -> Result<Self, FormatError> {
        if file_len < HEADER_BYTES {
            return Err(container(format!(
                "file is {file_len} bytes, shorter than the {HEADER_BYTES}-byte header"
            )));
        }
        let mut header = [0u8; HEADER_BYTES as usize];
        file.read_exact(&mut header).map_err(|e| io_at(path, e))?;
        if &header[0..8] != MAGIC {
            return Err(container(format!(
                "bad magic {:02x?}; expected legacy v3 magic {MAGIC_LABEL}",
                &header[0..8]
            )));
        }
        let json_len = u64::from_le_bytes(header[8..16].try_into().expect("8-byte slice"));
        let mut digest = [0u8; 16];
        digest.copy_from_slice(&header[16..32]);
        if json_len < 2 {
            return Err(container(format!(
                "metadata length {json_len} is too small to contain JSON"
            )));
        }
        if json_len > MAX_JSON_BYTES {
            return Err(FormatError::Limits {
                what: format!("legacy v3 metadata JSON length in {}", path.display()),
                limit: MAX_JSON_BYTES,
            });
        }
        let json_end = checked_add(HEADER_BYTES, json_len, "metadata end")?;
        if json_end > file_len {
            return Err(container(format!(
                "metadata length {json_len} extends to byte {json_end}, past the {file_len}-byte file"
            )));
        }
        let payload_start = align_up(json_end, PAYLOAD_ALIGN)?;
        if payload_start > file_len {
            return Err(container(format!(
                "aligned payload start {payload_start} is past the {file_len}-byte file"
            )));
        }
        let payload_len = file_len - payload_start;

        let json_len_usize = usize::try_from(json_len).map_err(|_| FormatError::Limits {
            what: "metadata JSON length".into(),
            limit: usize::MAX as u64,
        })?;
        let mut json_bytes = vec![0u8; json_len_usize];
        file.seek(SeekFrom::Start(HEADER_BYTES))
            .map_err(|e| io_at(path, e))?;
        file.read_exact(&mut json_bytes)
            .map_err(|e| io_at(path, e))?;
        let raw: RawMeta = serde_json::from_slice(&json_bytes).map_err(|e| {
            container(format!(
                "invalid legacy v3 metadata JSON in {}: {e}",
                path.display()
            ))
        })?;

        // ---- objects ----
        if raw.objects.len() > MAX_OBJECTS {
            return Err(FormatError::Limits {
                what: format!("legacy v3 object count in {}", path.display()),
                limit: MAX_OBJECTS as u64,
            });
        }
        let mut objects = Vec::with_capacity(raw.objects.len());
        let mut object_index: HashMap<String, usize> = HashMap::with_capacity(raw.objects.len());
        for (i, ro) in raw.objects.iter().enumerate() {
            let id = ro
                .id
                .clone()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| container(format!("object #{i} has a missing or empty id")))?;
            if object_index.contains_key(&id) {
                return Err(container(format!("duplicate object id '{id}'")));
            }
            let kind = ro
                .kind
                .as_deref()
                .ok_or_else(|| container(format!("object '{id}' has no kind")))?;
            let offset = ro
                .offset
                .ok_or_else(|| container(format!("object '{id}' has no offset")))?;
            let bytes = ro
                .bytes
                .ok_or_else(|| container(format!("object '{id}' has no byte size")))?;
            if bytes == 0 {
                return Err(corrupt(&id, "object has zero bytes"));
            }
            let end = checked_add(offset, bytes, "object range")?;
            if end > payload_len {
                return Err(corrupt(
                    &id,
                    format!(
                        "object payload range {offset}..{end} exceeds the {payload_len}-byte payload"
                    ),
                ));
            }
            let abs_offset = checked_add(payload_start, offset, "object file offset")?;
            let object = match kind {
                "resource" => {
                    let encoding = ro
                        .encoding
                        .clone()
                        .ok_or_else(|| corrupt(&id, "resource object has no encoding"))?;
                    if encoding != "raw_bytes_v1" {
                        return Err(layout(format!(
                            "resource object '{id}' uses unsupported encoding '{encoding}' (only raw_bytes_v1 is supported)"
                        )));
                    }
                    Object::Resource(ResourceObject {
                        id: id.clone(),
                        encoding,
                        offset,
                        bytes,
                        abs_offset,
                    })
                }
                "tensor" => {
                    let format = ro
                        .format
                        .clone()
                        .ok_or_else(|| corrupt(&id, "tensor object has no format"))?;
                    let ty = legacy_format_to_ggml(&format).ok_or_else(|| {
                        layout(format!(
                            "tensor object '{id}' uses unsupported format '{format}'"
                        ))
                    })?;
                    let layout_name = ro
                        .layout
                        .clone()
                        .ok_or_else(|| corrupt(&id, "tensor object has no layout"))?;
                    let expected_layout = if ty.block_size() > 1 {
                        "gguf_blocks_v1"
                    } else {
                        "contiguous_le_v1"
                    };
                    if layout_name != expected_layout {
                        return Err(layout(format!(
                            "tensor object '{id}' with format '{format}' uses layout '{layout_name}'; expected '{expected_layout}'"
                        )));
                    }
                    let shape = ro
                        .shape
                        .clone()
                        .ok_or_else(|| corrupt(&id, "tensor object has no shape"))?;
                    if shape.is_empty() || shape.len() > MAX_SHAPE_DIMS {
                        return Err(corrupt(
                            &id,
                            format!(
                                "tensor shape {shape:?} must have 1..={MAX_SHAPE_DIMS} dimensions"
                            ),
                        ));
                    }
                    if shape.iter().any(|&d| d == 0) {
                        return Err(corrupt(
                            &id,
                            format!("tensor shape {shape:?} contains a zero dimension"),
                        ));
                    }
                    let bs = ty.block_size() as u64;
                    if bs > 1 {
                        let cols = *shape.last().expect("shape is non-empty");
                        if cols % bs != 0 {
                            return Err(corrupt(
                                &id,
                                format!(
                                    "innermost dimension {cols} of shape {shape:?} is not a multiple of {} block size {bs} for format '{format}'",
                                    ty.name()
                                ),
                            ));
                        }
                    }
                    let mut numel = 1u64;
                    for &d in &shape {
                        numel = numel.checked_mul(d).ok_or_else(|| {
                            corrupt(
                                &id,
                                format!("tensor shape {shape:?} element count overflows"),
                            )
                        })?;
                    }
                    let expected = tensor_byte_len(ty, numel).map_err(|e| {
                        corrupt(
                            &id,
                            format!(
                                "tensor shape {shape:?} is incompatible with format '{format}': {e}"
                            ),
                        )
                    })?;
                    if bytes != expected {
                        return Err(corrupt(
                            &id,
                            format!(
                                "byte size {bytes} does not match format '{format}' ({numel} values, block size {bs} -> {expected} bytes)"
                            ),
                        ));
                    }
                    Object::Tensor(TensorObject {
                        id: id.clone(),
                        ty,
                        format,
                        layout: layout_name,
                        shape,
                        numel,
                        offset,
                        bytes,
                        abs_offset,
                    })
                }
                other => {
                    return Err(layout(format!(
                        "object '{id}' has unsupported kind '{other}'"
                    )))
                }
            };
            object_index.insert(id, i);
            objects.push(object);
        }

        // Object payload ranges must not overlap (gaps are allowed for
        // alignment padding; resources and tensors share the same payload).
        let mut ranges: Vec<(u64, u64, &str)> = objects
            .iter()
            .map(|o| (o.offset(), o.offset() + o.bytes(), o.id()))
            .collect();
        ranges.sort_unstable_by_key(|&(start, _, _)| start);
        for pair in ranges.windows(2) {
            let (s0, e0, id0) = pair[0];
            let (s1, _, id1) = pair[1];
            if s1 < e0 {
                return Err(container(format!(
                    "objects '{id0}' (payload {s0}..{e0}) and '{id1}' (starting at {s1}) overlap"
                )));
            }
        }

        // ---- components ----
        if raw.components.len() > MAX_COMPONENTS {
            return Err(FormatError::Limits {
                what: format!("legacy v3 component count in {}", path.display()),
                limit: MAX_COMPONENTS as u64,
            });
        }
        let mut components = BTreeMap::new();
        for (name, rc) in &raw.components {
            let mut referenced = 0usize;
            for (alias, target) in &rc.resources {
                referenced += 1;
                match object_index.get(target).map(|&i| &objects[i]) {
                    Some(Object::Resource(_)) => {}
                    Some(other) => {
                        return Err(container(format!(
                            "component '{name}' resource '{alias}' references non-resource object '{}' (kind {})",
                            other.id(),
                            match other {
                                Object::Tensor(_) => "tensor",
                                Object::Resource(_) => "resource",
                            }
                        )))
                    }
                    None => {
                        return Err(container(format!(
                            "component '{name}' resource '{alias}' references missing object '{target}'"
                        )))
                    }
                }
            }
            if referenced > MAX_OBJECTS {
                return Err(FormatError::Limits {
                    what: "component resource references".into(),
                    limit: MAX_OBJECTS as u64,
                });
            }
            let architecture = rc
                .config
                .as_ref()
                .and_then(|c| c.get("architectures"))
                .and_then(|a| a.as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let model_type = rc
                .config
                .as_ref()
                .and_then(|c| json_str_field(c, "model_type"))
                .map(str::to_string);
            components.insert(
                name.clone(),
                ComponentInfo {
                    name: name.clone(),
                    config: rc.config.clone(),
                    resources: rc.resources.clone(),
                    architecture,
                    model_type,
                },
            );
        }

        // ---- bindings ----
        if raw.bindings.len() > MAX_BINDINGS {
            return Err(FormatError::Limits {
                what: format!("legacy v3 binding count in {}", path.display()),
                limit: MAX_BINDINGS as u64,
            });
        }
        let mut bindings = BTreeMap::new();
        let mut bindings_with_parts = 0usize;
        for (name, rb) in &raw.bindings {
            if name.is_empty() {
                return Err(container("binding with empty parameter name"));
            }
            let binding = match (&rb.object, &rb.parts) {
                (Some(_), Some(_)) => {
                    return Err(container(format!(
                        "binding '{name}' specifies both 'object' and 'parts'"
                    )))
                }
                (None, None) => {
                    return Err(container(format!(
                        "binding '{name}' specifies neither 'object' nor 'parts'"
                    )))
                }
                (Some(oid), None) => {
                    let Some(&idx) = object_index.get(oid) else {
                        return Err(container(format!(
                            "binding '{name}' references missing object '{oid}'"
                        )));
                    };
                    if !matches!(objects[idx], Object::Tensor(_)) {
                        return Err(layout(format!(
                            "binding '{name}' references non-tensor object '{oid}'"
                        )));
                    }
                    Binding {
                        object: idx,
                        parts: Vec::new(),
                    }
                }
                (None, Some(parts)) => {
                    if parts.is_empty() {
                        return Err(layout(format!("binding '{name}' has an empty parts list")));
                    }
                    if parts.len() > MAX_PARTS_PER_BINDING {
                        return Err(FormatError::Limits {
                            what: format!("parts in binding '{name}'"),
                            limit: MAX_PARTS_PER_BINDING as u64,
                        });
                    }
                    let mut out: Vec<BindingPart> = Vec::with_capacity(parts.len());
                    let mut first_obj: Option<usize> = None;
                    for (pi, part) in parts.iter().enumerate() {
                        let p_obj = part.object.as_deref().ok_or_else(|| {
                            container(format!("binding '{name}' part #{pi} has no object"))
                        })?;
                        let Some(&idx) = object_index.get(p_obj) else {
                            return Err(container(format!(
                                "binding '{name}' part #{pi} references missing object '{p_obj}'"
                            )));
                        };
                        let Object::Tensor(tensor) = &objects[idx] else {
                            return Err(layout(format!(
                                "binding '{name}' part #{pi} references non-tensor object '{p_obj}'"
                            )));
                        };
                        let range = part.range.as_ref().ok_or_else(|| {
                            container(format!("binding '{name}' part #{pi} has no range"))
                        })?;
                        if range.len() != 2 {
                            return Err(container(format!(
                                "binding '{name}' part #{pi} range {range:?} must have exactly two elements"
                            )));
                        }
                        let (start, end) = (range[0], range[1]);
                        let bs = tensor.ty.block_size() as u64;
                        if start >= end {
                            return Err(corrupt(
                                &tensor.id,
                                format!(
                                    "binding '{name}' part #{pi} has empty or reversed element range {start}..{end}"
                                ),
                            ));
                        }
                        if end > tensor.numel {
                            return Err(corrupt(
                                &tensor.id,
                                format!(
                                    "binding '{name}' part #{pi} element range {start}..{end} exceeds the object's {} elements",
                                    tensor.numel
                                ),
                            ));
                        }
                        if start % bs != 0 || (end - start) % bs != 0 {
                            return Err(corrupt(
                                &tensor.id,
                                format!(
                                    "binding '{name}' part #{pi} element range {start}..{end} is not aligned to the {} block size {bs}",
                                    tensor.ty.name()
                                ),
                            ));
                        }
                        if let Some(prev) = out.last() {
                            if prev.object != idx {
                                return Err(layout(format!(
                                    "binding '{name}' parts span multiple objects; only contiguous parts of one object can be concatenated"
                                )));
                            }
                            if prev.elem_end != start {
                                return Err(layout(format!(
                                    "binding '{name}' parts are not contiguous in the object ({:?} followed by {start}..{end})",
                                    prev.elem_start..prev.elem_end
                                )));
                            }
                        }
                        first_obj.get_or_insert(idx);
                        out.push(BindingPart {
                            object: idx,
                            elem_start: start,
                            elem_end: end,
                        });
                    }
                    bindings_with_parts += 1;
                    Binding {
                        object: first_obj.expect("parts is non-empty"),
                        parts: out,
                    }
                }
            };
            bindings.insert(name.clone(), binding);
        }

        let files = raw
            .files
            .iter()
            .map(|f| LegacyFileEntry {
                path: f.path.clone(),
                payload_bytes: f.payload_bytes,
            })
            .collect();

        Ok(Self {
            path: path.to_path_buf(),
            file_len,
            json_len,
            digest,
            payload_start,
            metadata: raw.metadata,
            provenance: raw.provenance,
            files,
            components,
            objects,
            object_index,
            bindings,
            uses_count: raw.uses.len(),
            bindings_with_parts,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn json_len(&self) -> u64 {
        self.json_len
    }

    pub fn payload_start(&self) -> u64 {
        self.payload_start
    }

    pub fn payload_len(&self) -> u64 {
        self.file_len - self.payload_start
    }

    pub fn digest(&self) -> [u8; 16] {
        self.digest
    }

    pub fn digest_hex(&self) -> String {
        let mut s = String::with_capacity(32);
        for b in self.digest {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    pub fn metadata(&self) -> &BTreeMap<String, serde_json::Value> {
        &self.metadata
    }

    pub fn name(&self) -> Option<&str> {
        self.metadata.get("name").and_then(|v| v.as_str())
    }

    pub fn provenance(&self) -> Option<&serde_json::Value> {
        self.provenance.as_ref()
    }

    pub fn files(&self) -> &[LegacyFileEntry] {
        &self.files
    }

    pub fn components(&self) -> &BTreeMap<String, ComponentInfo> {
        &self.components
    }

    pub fn component(&self, name: &str) -> Option<&ComponentInfo> {
        self.components.get(name)
    }

    pub fn objects(&self) -> &[Object] {
        &self.objects
    }

    pub fn tensor_count(&self) -> usize {
        self.objects
            .iter()
            .filter(|o| matches!(o, Object::Tensor(_)))
            .count()
    }

    pub fn resource_count(&self) -> usize {
        self.objects
            .iter()
            .filter(|o| matches!(o, Object::Resource(_)))
            .count()
    }

    pub fn object(&self, id: &str) -> Option<&Object> {
        self.object_index.get(id).map(|&i| &self.objects[i])
    }

    pub fn object_index(&self, id: &str) -> Option<usize> {
        self.object_index.get(id).copied()
    }

    pub fn bindings(&self) -> &BTreeMap<String, Binding> {
        &self.bindings
    }

    pub fn binding(&self, name: &str) -> Option<&Binding> {
        self.bindings.get(name)
    }

    pub fn uses_count(&self) -> usize {
        self.uses_count
    }

    pub fn bindings_with_parts(&self) -> usize {
        self.bindings_with_parts
    }

    /// Resolve a binding to its contiguous byte slice and derived shape.
    pub fn resolve(&self, binding: &Binding) -> Result<ResolvedBinding, FormatError> {
        let tensor = match &self.objects[binding.object] {
            Object::Tensor(t) => t,
            Object::Resource(_) => {
                return Err(layout(format!(
                    "binding references non-tensor object #{}",
                    binding.object
                )))
            }
        };
        if binding.parts.is_empty() {
            return Ok(ResolvedBinding {
                object_index: binding.object,
                ty: tensor.ty,
                abs_offset: tensor.abs_offset,
                byte_len: tensor.bytes,
                shape: tensor.shape.clone(),
                elem_start: 0,
                elem_count: tensor.numel,
                full_object: true,
            });
        }
        let bs = tensor.ty.block_size() as u64;
        let ts = tensor.ty.type_size() as u64;
        let start = binding
            .parts
            .first()
            .expect("parts is non-empty")
            .elem_start;
        let end = binding.parts.last().expect("parts is non-empty").elem_end;
        let elem_count = end.checked_sub(start).ok_or_else(|| {
            corrupt(
                &tensor.id,
                format!("binding element range {start}..{end} underflows"),
            )
        })?;
        let rel_bytes = (start / bs)
            .checked_mul(ts)
            .ok_or_else(|| corrupt(&tensor.id, "binding byte offset overflows u64"))?;
        let byte_len = (elem_count / bs)
            .checked_mul(ts)
            .ok_or_else(|| corrupt(&tensor.id, "binding byte length overflows u64"))?;
        let abs_offset = tensor
            .abs_offset
            .checked_add(rel_bytes)
            .ok_or_else(|| corrupt(&tensor.id, "binding file offset overflows u64"))?;
        let shape = if tensor.shape.len() >= 2 {
            let cols = *tensor.shape.last().expect("rank >= 2");
            if cols > 0 && elem_count % cols == 0 {
                vec![elem_count / cols, cols]
            } else {
                vec![elem_count]
            }
        } else {
            vec![elem_count]
        };
        Ok(ResolvedBinding {
            object_index: binding.object,
            ty: tensor.ty,
            abs_offset,
            byte_len,
            shape,
            elem_start: start,
            elem_count,
            full_object: false,
        })
    }

    pub fn resolve_binding(&self, name: &str) -> Result<ResolvedBinding, FormatError> {
        let Some(binding) = self.bindings.get(name) else {
            return Err(container(format!("binding '{name}' does not exist")));
        };
        self.resolve(binding)
    }

    /// Resolve a component resource alias to its resource object.
    pub fn component_resource(&self, component: &str, alias: &str) -> Option<&ResourceObject> {
        let target = self.components.get(component)?.resources.get(alias)?;
        match self.object(target)? {
            Object::Resource(r) => Some(r),
            Object::Tensor(_) => None,
        }
    }

    /// Read a complete object's raw bytes, refusing objects larger than
    /// `max_bytes`.
    pub fn read_object_bytes(
        &self,
        object: &Object,
        max_bytes: u64,
    ) -> Result<Vec<u8>, FormatError> {
        if object.bytes() > max_bytes {
            return Err(FormatError::Limits {
                what: format!("object '{}' size", object.id()),
                limit: max_bytes,
            });
        }
        let len = usize::try_from(object.bytes()).map_err(|_| FormatError::Limits {
            what: format!("object '{}' size", object.id()),
            limit: usize::MAX as u64,
        })?;
        let mut file = File::open(&self.path).map_err(|e| io_at(&self.path, e))?;
        file.seek(SeekFrom::Start(object.abs_offset()))
            .map_err(|e| io_at(&self.path, e))?;
        let mut buf = vec![0u8; len];
        file.read_exact(&mut buf)
            .map_err(|e| io_at(&self.path, e))?;
        Ok(buf)
    }

    /// Read a resource object by id (bounded by `max_bytes`).
    pub fn read_resource(&self, id: &str, max_bytes: u64) -> Result<Vec<u8>, FormatError> {
        let Some(object) = self.object(id) else {
            return Err(container(format!("missing resource object '{id}'")));
        };
        if !matches!(object, Object::Resource(_)) {
            return Err(container(format!("object '{id}' is not a resource object")));
        }
        self.read_object_bytes(object, max_bytes)
    }

    /// Verify that the container declares exactly one self-contained inline
    /// payload whose size matches the file.
    pub fn self_contained_issue(&self) -> Option<String> {
        let actual_payload = self.payload_len();
        match self.files.as_slice() {
            [file] => {
                if let Some(path) = &file.path {
                    return Some(format!(
                        "external container files are not supported (files[0].path = '{path}')"
                    ));
                }
                match file.payload_bytes {
                    Some(declared) if declared == actual_payload => None,
                    Some(declared) => Some(format!(
                        "declared payload size {declared} differs from the actual {actual_payload}-byte payload"
                    )),
                    None => Some("files[0] has no payload_bytes".to_string()),
                }
            }
            [] => {
                Some("files list is empty; expected one self-contained inline payload".to_string())
            }
            files => Some(format!(
                "multi-file containers are not supported ({} files listed)",
                files.len()
            )),
        }
    }

    pub fn require_self_contained(&self) -> Result<(), FormatError> {
        match self.self_contained_issue() {
            None => Ok(()),
            Some(detail) => Err(layout(detail)),
        }
    }

    /// Distinct resource object ids referenced by components (sorted).
    pub fn referenced_resources(&self) -> Vec<&str> {
        let mut set: HashSet<&str> = HashSet::new();
        for component in self.components.values() {
            for target in component.resources.values() {
                if let Some(Object::Resource(r)) = self.object(target) {
                    set.insert(r.id.as_str());
                }
            }
        }
        let mut out: Vec<&str> = set.into_iter().collect();
        out.sort_unstable();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_table_covers_gguf_layouts_and_elements() {
        assert_eq!(legacy_format_to_ggml("gguf_q8_0"), Some(GgmlType::Q8_0));
        assert_eq!(legacy_format_to_ggml("gguf_q5_k"), Some(GgmlType::Q5_K));
        assert_eq!(legacy_format_to_ggml("gguf_iq1_m"), Some(GgmlType::IQ1_M));
        assert_eq!(
            legacy_format_to_ggml("gguf_iq2_xxs"),
            Some(GgmlType::IQ2_XXS)
        );
        assert_eq!(legacy_format_to_ggml("gguf_mxfp4"), Some(GgmlType::MXFP4));
        assert_eq!(legacy_format_to_ggml("gguf_iq4_nl"), Some(GgmlType::IQ4_NL));
        assert_eq!(legacy_format_to_ggml("bf16"), Some(GgmlType::BF16));
        assert_eq!(legacy_format_to_ggml("fp32"), Some(GgmlType::F32));
        assert_eq!(legacy_format_to_ggml("int32"), Some(GgmlType::I32));
        assert_eq!(legacy_format_to_ggml("fp16"), Some(GgmlType::F16));
        assert_eq!(legacy_format_to_ggml("gguf_not_a_type"), None);
        assert_eq!(legacy_format_to_ggml("q8_0"), None);
    }

    #[test]
    fn alignment_is_checked() {
        assert_eq!(align_up(4096, 4096).unwrap(), 4096);
        assert_eq!(align_up(4097, 4096).unwrap(), 8192);
        assert_eq!(align_up(7450624, 4096).unwrap(), 7450624);
        assert!(align_up(u64::MAX, 4096).is_err());
    }
}
