//! Minimal bounded protobuf wire reader for ONNX models (inspect-only).
//!
//! Parses `ModelProto` (IR version, producer, opset imports, graph), the
//! graph's nodes/inputs/outputs and initializer metadata (dims, data type,
//! name). Initializer payloads are never copied or loaded. Only wire types 0
//! (varint), 1 (fixed64), 2 (length-delimited) and 5 (fixed32) are accepted;
//! nesting, string lengths, tensor ranks and counts are bounded.

use std::path::Path;

use loki_gguf::{Backing, GgufError};

use crate::error::{io_at, FormatError};

pub const MAX_DEPTH: usize = 16;
pub const MAX_STRING_BYTES: u64 = 1 << 20;
pub const MAX_TENSORS: usize = 1_000_000;
pub const MAX_NODES: usize = 10_000_000;
/// Maximum `opset_import` entries accepted in a `ModelProto`.
pub const MAX_OPSETS: usize = 1_024;
/// Maximum graph inputs or outputs accepted (each list separately).
pub const MAX_IO: usize = 65_536;
pub const MAX_RANK: usize = 64;
pub const MAX_DIMS_VALUE: u64 = 1 << 40;

fn oerr(detail: impl Into<String>) -> FormatError {
    FormatError::Container {
        detail: format!("ONNX: {}", detail.into()),
    }
}

/// ONNX `TensorProto.DataType` name.
pub fn dtype_name(data_type: i32) -> String {
    match data_type {
        0 => "UNDEFINED".into(),
        1 => "FLOAT".into(),
        2 => "UINT8".into(),
        3 => "INT8".into(),
        4 => "UINT16".into(),
        5 => "INT16".into(),
        6 => "INT32".into(),
        7 => "INT64".into(),
        8 => "STRING".into(),
        9 => "BOOL".into(),
        10 => "FLOAT16".into(),
        11 => "DOUBLE".into(),
        12 => "UINT32".into(),
        13 => "UINT64".into(),
        14 => "COMPLEX64".into(),
        15 => "COMPLEX128".into(),
        16 => "BFLOAT16".into(),
        17 => "FLOAT8E5M2".into(),
        18 => "FLOAT8E4M3FN".into(),
        19 => "FLOAT8E4M3FNUZ".into(),
        20 => "FLOAT8E5M2FNUZ".into(),
        21 => "UINT4".into(),
        22 => "INT4".into(),
        23 => "FLOAT4E2M1".into(),
        24 => "FLOAT8E8M0".into(),
        25 => "UINT2".into(),
        26 => "INT2".into(),
        other => format!("TYPE_{other}"),
    }
}

/// Element size in bytes for fixed-width ONNX data types. Returns `None` for
/// variable-width (`STRING`), sub-byte (`INT4`/`UINT4`/`INT2`/`UINT2`/
/// `FLOAT4E2M1`) and unknown data types so byte totals are never fabricated.
pub fn dtype_size(data_type: i32) -> Option<u64> {
    Some(match data_type {
        1 => 4,
        2 | 3 | 9 | 17 | 18 | 19 | 20 | 24 => 1,
        4 | 5 | 10 | 16 => 2,
        6 | 12 => 4,
        7 | 11 | 13 | 14 => 8,
        15 => 16,
        _ => return None,
    })
}

#[derive(Debug, Clone)]
pub struct OnnxTensor {
    pub name: String,
    pub data_type: i32,
    pub dims: Vec<u64>,
    pub numel: u64,
    /// Byte size for fixed-width local initializers; `0` when `unknown_size`.
    pub byte_len: u64,
    /// True for variable-width (`STRING`), sub-byte or externally stored
    /// initializers whose byte size cannot be derived from metadata alone.
    pub unknown_size: bool,
    pub has_raw_data: bool,
}

#[derive(Debug, Clone, Default)]
pub struct OnnxValueInfo {
    pub name: String,
    pub elem_type: Option<i32>,
    /// Dimension labels: numeric values, symbolic names or `?`.
    pub dims: Vec<String>,
}

impl OnnxValueInfo {
    pub fn describe(&self) -> String {
        let ty = self
            .elem_type
            .map(dtype_name)
            .unwrap_or_else(|| "?".to_string());
        if self.dims.is_empty() {
            format!("{}: {ty}", self.name)
        } else {
            format!("{}: {ty}[{}]", self.name, self.dims.join(", "))
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct OnnxSummary {
    pub file_len: u64,
    pub ir_version: Option<u64>,
    pub producer_name: Option<String>,
    pub producer_version: Option<String>,
    pub domain: Option<String>,
    pub model_version: Option<i64>,
    pub opsets: Vec<(String, u64)>,
    pub graph_name: Option<String>,
    pub node_count: usize,
    pub inputs: Vec<OnnxValueInfo>,
    pub outputs: Vec<OnnxValueInfo>,
    pub initializers: Vec<OnnxTensor>,
    pub sparse_initializer_count: usize,
}

impl OnnxSummary {
    pub fn hint(&self) -> String {
        format!(
            "ONNX models are inspect-only in this build; export/convert the graph to a supported format (for example a supported Hugging Face checkpoint or GGUF) to run it"
        )
    }

    pub fn not_loadable_error(&self) -> FormatError {
        FormatError::NotLoadable {
            format: "onnx".into(),
            reason: "ONNX graphs are inspect-only in this build".into(),
            hint: Some("convert the model to GGUF or a supported Hugging Face checkpoint".into()),
        }
    }

    pub fn parse(path: &Path) -> Result<Self, FormatError> {
        let backing = match Backing::open(path) {
            Ok(b) => b,
            Err(GgufError::Io(e)) => return Err(io_at(path, e)),
            Err(GgufError::UnexpectedEof(_)) => return Err(oerr("file is empty or truncated")),
            Err(e) => return Err(oerr(e.to_string())),
        };
        let bytes = backing.as_slice();
        let mut summary = Self::parse_bytes(bytes)?;
        summary.file_len = bytes.len() as u64;
        Ok(summary)
    }

    pub fn parse_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        if bytes.is_empty() {
            return Err(oerr("empty file"));
        }
        let mut cur = Cur::new(bytes);
        let mut summary = OnnxSummary {
            file_len: bytes.len() as u64,
            ..OnnxSummary::default()
        };
        let mut saw_graph = false;
        while let Some((field, wire)) = cur.tag().map_err(oerr)? {
            match (field, wire) {
                (1, 0) => summary.ir_version = Some(cur.varint().map_err(oerr)?),
                (2, 2) => summary.producer_name = Some(cur.string(MAX_STRING_BYTES).map_err(oerr)?),
                (3, 2) => {
                    summary.producer_version = Some(cur.string(MAX_STRING_BYTES).map_err(oerr)?)
                }
                (4, 2) => summary.domain = Some(cur.string(MAX_STRING_BYTES).map_err(oerr)?),
                (5, 0) => {
                    summary.model_version = Some(cur.varint().map_err(oerr)? as i64);
                }
                (7, 2) => {
                    if saw_graph {
                        return Err(oerr("ONNX model contains more than one graph field"));
                    }
                    saw_graph = true;
                    let graph = cur.bytes().map_err(oerr)?;
                    parse_graph(graph, &mut summary, 1).map_err(oerr)?;
                }
                (8, 2) => {
                    if summary.opsets.len() >= MAX_OPSETS {
                        return Err(oerr(format!(
                            "opset_import count exceeds limit {MAX_OPSETS}"
                        )));
                    }
                    let op = cur.bytes().map_err(oerr)?;
                    let (domain, version) = parse_opset(op).map_err(oerr)?;
                    summary.opsets.push((domain, version));
                }
                (_, w) => cur.skip(w, 0).map_err(oerr)?,
            }
        }
        if !saw_graph {
            return Err(oerr("ModelProto has no graph field (field 7)"));
        }
        Ok(summary)
    }
}

fn parse_opset(bytes: &[u8]) -> Result<(String, u64), String> {
    let mut cur = Cur::new(bytes);
    let mut domain = String::new();
    let mut version = 0u64;
    while let Some((field, wire)) = cur.tag()? {
        match (field, wire) {
            (1, 2) => domain = cur.string(MAX_STRING_BYTES)?,
            (2, 0) => version = cur.varint()?,
            (_, w) => cur.skip(w, 0)?,
        }
    }
    Ok((domain, version))
}

fn parse_graph(bytes: &[u8], summary: &mut OnnxSummary, depth: usize) -> Result<(), String> {
    if depth > MAX_DEPTH {
        return Err(format!("protobuf nesting exceeds limit {MAX_DEPTH}"));
    }
    let mut cur = Cur::new(bytes);
    while let Some((field, wire)) = cur.tag()? {
        match (field, wire) {
            (1, 2) => {
                // NodeProto: only count, validation of node fields is not needed
                // for inspection; bounds are still checked by `bytes`.
                let _ = cur.bytes()?;
                summary.node_count = summary
                    .node_count
                    .checked_add(1)
                    .ok_or_else(|| "node count overflow".to_string())?;
                if summary.node_count > MAX_NODES {
                    return Err(format!("node count exceeds limit {MAX_NODES}"));
                }
            }
            (2, 2) => summary.graph_name = Some(cur.string(MAX_STRING_BYTES)?),
            (5, 2) => {
                if summary.initializers.len() >= MAX_TENSORS {
                    return Err(format!("initializer count exceeds limit {MAX_TENSORS}"));
                }
                let t = cur.bytes()?;
                let init = parse_tensor(t, depth + 1)?;
                summary.initializers.push(init);
            }
            (11, 2) => {
                if summary.inputs.len() >= MAX_IO {
                    return Err(format!("graph input count exceeds limit {MAX_IO}"));
                }
                let v = cur.bytes()?;
                let input = parse_value_info(v, depth + 1)?;
                summary.inputs.push(input);
            }
            (12, 2) => {
                if summary.outputs.len() >= MAX_IO {
                    return Err(format!("graph output count exceeds limit {MAX_IO}"));
                }
                let v = cur.bytes()?;
                let output = parse_value_info(v, depth + 1)?;
                summary.outputs.push(output);
            }
            (15, 2) => {
                if summary.sparse_initializer_count >= MAX_TENSORS {
                    return Err(format!(
                        "sparse initializer count exceeds limit {MAX_TENSORS}"
                    ));
                }
                let _ = cur.bytes()?;
                summary.sparse_initializer_count += 1;
            }
            (_, w) => cur.skip(w, depth)?,
        }
    }
    Ok(())
}

fn parse_tensor(bytes: &[u8], depth: usize) -> Result<OnnxTensor, String> {
    if depth > MAX_DEPTH {
        return Err(format!("protobuf nesting exceeds limit {MAX_DEPTH}"));
    }
    let mut cur = Cur::new(bytes);
    let mut dims: Vec<u64> = Vec::new();
    let mut data_type: Option<i32> = None;
    let mut name = String::new();
    let mut has_raw_data = false;
    let mut has_external_data = false;
    let mut data_location = 0u64;
    while let Some((field, wire)) = cur.tag()? {
        match (field, wire) {
            (1, 0) => {
                let v = cur.varint()? as i64;
                if v < 0 || v as u64 > MAX_DIMS_VALUE {
                    return Err(format!("tensor dimension {v} is out of range"));
                }
                if dims.len() >= MAX_RANK {
                    return Err(format!("tensor rank exceeds limit {MAX_RANK}"));
                }
                dims.push(v as u64);
            }
            (1, 2) => {
                // Packed repeated int64.
                let packed = cur.bytes()?;
                let mut pc = Cur::new(packed);
                while !pc.is_empty() {
                    let v = pc.varint()? as i64;
                    if v < 0 || v as u64 > MAX_DIMS_VALUE {
                        return Err(format!("tensor dimension {v} is out of range"));
                    }
                    if dims.len() >= MAX_RANK {
                        return Err(format!("tensor rank exceeds limit {MAX_RANK}"));
                    }
                    dims.push(v as u64);
                }
            }
            (2, 0) => {
                let v = cur.varint()?;
                data_type = Some(i32::try_from(v).map_err(|_| "data_type out of range")?);
            }
            (8, 2) => name = cur.string(MAX_STRING_BYTES)?,
            (9, 2) => {
                let raw = cur.bytes()?;
                if !raw.is_empty() {
                    has_raw_data = true;
                }
            }
            (13, 2) => {
                let _ = cur.bytes()?;
                has_external_data = true;
            }
            (14, 0) => {
                data_location = cur.varint()?;
            }
            (_, w) => cur.skip(w, depth)?,
        }
    }
    let data_type = data_type.ok_or_else(|| format!("initializer '{name}' has no data_type"))?;
    let mut numel: u64 = 1;
    for &d in &dims {
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| format!("initializer '{name}' shape overflows u64"))?;
    }
    // STRING is variable-width; sub-byte and unknown dtypes have no fixed
    // element size; external data (field 13 or data_location == 1) is not
    // stored in this file. Report those as unknown rather than inventing a
    // byte total.
    let external = has_external_data || data_location == 1;
    let element_size = if external || data_type == 8 {
        None
    } else {
        dtype_size(data_type)
    };
    let (byte_len, unknown_size) = match element_size {
        Some(sz) => (
            numel
                .checked_mul(sz)
                .ok_or_else(|| format!("initializer '{name}' byte size overflows u64"))?,
            false,
        ),
        None => (0, true),
    };
    Ok(OnnxTensor {
        name,
        data_type,
        dims,
        numel,
        byte_len,
        unknown_size,
        has_raw_data,
    })
}

fn parse_value_info(bytes: &[u8], depth: usize) -> Result<OnnxValueInfo, String> {
    if depth > MAX_DEPTH {
        return Err(format!("protobuf nesting exceeds limit {MAX_DEPTH}"));
    }
    let mut cur = Cur::new(bytes);
    let mut info = OnnxValueInfo::default();
    while let Some((field, wire)) = cur.tag()? {
        match (field, wire) {
            (1, 2) => info.name = cur.string(MAX_STRING_BYTES)?,
            (2, 2) => {
                let tp = cur.bytes()?;
                parse_type_proto(tp, &mut info, depth + 1)?;
            }
            (_, w) => cur.skip(w, depth)?,
        }
    }
    Ok(info)
}

fn parse_type_proto(bytes: &[u8], info: &mut OnnxValueInfo, depth: usize) -> Result<(), String> {
    if depth > MAX_DEPTH {
        return Err(format!("protobuf nesting exceeds limit {MAX_DEPTH}"));
    }
    let mut cur = Cur::new(bytes);
    while let Some((field, wire)) = cur.tag()? {
        match (field, wire) {
            (1, 2) => {
                // TypeProto.Tensor
                let t = cur.bytes()?;
                let mut tc = Cur::new(t);
                while let Some((f, w)) = tc.tag()? {
                    match (f, w) {
                        (1, 0) => {
                            let v = tc.varint()?;
                            info.elem_type =
                                Some(i32::try_from(v).map_err(|_| "elem_type out of range")?);
                        }
                        (2, 2) => {
                            let shape = tc.bytes()?;
                            info.dims = parse_shape(shape, depth + 1)?;
                        }
                        (_, w) => tc.skip(w, depth + 1)?,
                    }
                }
            }
            (_, w) => cur.skip(w, depth)?,
        }
    }
    Ok(())
}

fn parse_shape(bytes: &[u8], depth: usize) -> Result<Vec<String>, String> {
    if depth > MAX_DEPTH {
        return Err(format!("protobuf nesting exceeds limit {MAX_DEPTH}"));
    }
    let mut cur = Cur::new(bytes);
    let mut dims = Vec::new();
    while let Some((field, wire)) = cur.tag()? {
        match (field, wire) {
            (1, 2) => {
                if dims.len() >= MAX_RANK {
                    return Err(format!("tensor shape rank exceeds limit {MAX_RANK}"));
                }
                let d = cur.bytes()?;
                let mut dc = Cur::new(d);
                let mut label: Option<String> = None;
                while let Some((f, w)) = dc.tag()? {
                    match (f, w) {
                        (1, 0) => {
                            let v = dc.varint()? as i64;
                            label = Some(v.to_string());
                        }
                        (2, 2) => {
                            let s = dc.string(MAX_STRING_BYTES)?;
                            label = Some(if s.is_empty() { "?".into() } else { s });
                        }
                        (_, w) => dc.skip(w, depth)?,
                    }
                }
                dims.push(label.unwrap_or_else(|| "?".into()));
            }
            (_, w) => cur.skip(w, depth)?,
        }
    }
    Ok(dims)
}

struct Cur<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cur<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn varint(&mut self) -> Result<u64, String> {
        let mut value: u64 = 0;
        for i in 0..10 {
            let b = *self
                .data
                .get(self.pos)
                .ok_or_else(|| "truncated varint".to_string())?;
            self.pos += 1;
            if i == 9 && b > 1 {
                return Err("varint overflows u64".into());
            }
            value |= ((b & 0x7f) as u64) << (7 * i);
            if b & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err("varint exceeds 10 bytes".into())
    }

    fn tag(&mut self) -> Result<Option<(u32, u8)>, String> {
        if self.pos >= self.data.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = (key >> 3) as u32;
        let wire = (key & 7) as u8;
        if field == 0 {
            return Err("protobuf field number 0 is invalid".into());
        }
        Ok(Some((field, wire)))
    }

    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let len = self.varint()?;
        let len =
            usize::try_from(len).map_err(|_| "length-delimited field too large".to_string())?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "length-delimited field overflow".to_string())?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| format!("truncated length-delimited field (needs {len} bytes)"))?;
        self.pos = end;
        Ok(slice)
    }

    fn string(&mut self, max: u64) -> Result<String, String> {
        let b = self.bytes()?;
        if b.len() as u64 > max {
            return Err(format!(
                "string field length {} exceeds limit {max}",
                b.len()
            ));
        }
        std::str::from_utf8(b)
            .map(str::to_string)
            .map_err(|_| "string field is not valid UTF-8".to_string())
    }

    fn skip(&mut self, wire: u8, depth: usize) -> Result<(), String> {
        match wire {
            0 => {
                self.varint()?;
            }
            1 => {
                let end = self
                    .pos
                    .checked_add(8)
                    .ok_or_else(|| "fixed64 field overflow".to_string())?;
                if end > self.data.len() {
                    return Err("truncated fixed64 field".into());
                }
                self.pos = end;
            }
            2 => {
                let _ = self.bytes()?;
            }
            5 => {
                let end = self
                    .pos
                    .checked_add(4)
                    .ok_or_else(|| "fixed32 field overflow".to_string())?;
                if end > self.data.len() {
                    return Err("truncated fixed32 field".into());
                }
                self.pos = end;
            }
            3 | 4 => {
                let _ = depth;
                return Err("deprecated protobuf group wire types are not supported".into());
            }
            other => return Err(format!("invalid protobuf wire type {other}")),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_truncated_and_bad_wire_types() {
        assert!(OnnxSummary::parse_bytes(&[]).is_err());
        // field 1 varint truncated
        assert!(OnnxSummary::parse_bytes(&[0x08, 0x80]).is_err());
        // group wire type 3
        assert!(OnnxSummary::parse_bytes(&[0x0b]).is_err());
        // missing graph
        let mut b = Vec::new();
        b.extend_from_slice(&[0x08, 0x07]);
        let err = OnnxSummary::parse_bytes(&b).unwrap_err();
        assert!(err.to_string().contains("graph"), "{err}");
    }
}
