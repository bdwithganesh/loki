//! GGUF v3 writer used by tests, tools and `loki` synthetic fixtures.

use std::path::Path;

use crate::quant::tensor_byte_len;
use crate::{GgmlType, GgufError, Value, GGUF_MAGIC};

#[derive(Debug, Clone)]
struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
}

/// Incremental GGUF file builder.
#[derive(Debug, Clone)]
pub struct GgufBuilder {
    version: u32,
    alignment: u64,
    metadata: Vec<(String, Value)>,
    tensors: Vec<TensorSpec>,
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self {
            version: 3,
            alignment: 32,
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn with_version(mut self, version: u32) -> Self {
        self.version = version;
        self
    }

    pub fn with_alignment(mut self, alignment: u64) -> Self {
        self.alignment = alignment.max(1).next_power_of_two();
        self
    }

    pub fn add_metadata(&mut self, key: impl Into<String>, value: Value) -> &mut Self {
        self.metadata.push((key.into(), value));
        self
    }

    /// Add a tensor. `dims` follows ggml order (`dims[0]` contiguous).
    /// `data` must already be encoded in `ty` (block-quantized bytes for quantized types).
    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        ty: GgmlType,
        data: impl Into<Vec<u8>>,
    ) -> &mut Self {
        self.tensors.push(TensorSpec {
            name: name.into(),
            dims: dims.to_vec(),
            ty,
            data: data.into(),
        });
        self
    }

    /// Add a tensor from f32 values, quantizing into `ty` when needed.
    pub fn add_f32_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        ty: GgmlType,
        values: &[f32],
    ) -> Result<&mut Self, GgufError> {
        let data = crate::quant_convert::encode_f32(values, ty)?;
        self.add_tensor(name, dims, ty, data);
        Ok(self)
    }

    fn write_string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_value(out: &mut Vec<u8>, v: &Value) {
        match v {
            Value::U8(x) => out.push(*x),
            Value::I8(x) => out.push(*x as u8),
            Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::Bool(x) => out.push(u8::from(*x)),
            Value::String(s) => Self::write_string(out, s),
            Value::Array { ty, values } => {
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&(values.len() as u64).to_le_bytes());
                for item in values {
                    if item.type_id() != *ty {
                        // Tolerate flexible integer/float arrays by coercing when needed.
                        Self::write_coerced(out, *ty, item);
                    } else {
                        Self::write_value(out, item);
                    }
                }
            }
            Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        }
    }

    fn write_coerced(out: &mut Vec<u8>, ty: u32, v: &Value) {
        // Used for typed arrays declared with a specific element type.
        match ty {
            0 => out.push(v.as_u64().unwrap_or(0) as u8),
            1 => out.push(v.as_i64().unwrap_or(0) as i8 as u8),
            2 => out.extend_from_slice(&(v.as_u64().unwrap_or(0) as u16).to_le_bytes()),
            3 => out.extend_from_slice(&(v.as_i64().unwrap_or(0) as i16).to_le_bytes()),
            4 => out.extend_from_slice(&(v.as_u64().unwrap_or(0) as u32).to_le_bytes()),
            5 => out.extend_from_slice(&(v.as_i64().unwrap_or(0) as i32).to_le_bytes()),
            6 => out.extend_from_slice(&(v.as_f32().unwrap_or(0.0)).to_le_bytes()),
            7 => out.push(u8::from(v.as_bool().unwrap_or(false))),
            8 => Self::write_string(out, v.as_str().unwrap_or_default()),
            10 => out.extend_from_slice(&v.as_u64().unwrap_or(0).to_le_bytes()),
            11 => out.extend_from_slice(&v.as_i64().unwrap_or(0).to_le_bytes()),
            12 => out.extend_from_slice(&v.as_f64().unwrap_or(0.0).to_le_bytes()),
            _ => {}
        }
    }

    /// Serialize the complete file to bytes.
    pub fn build(&self) -> Result<Vec<u8>, GgufError> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());

        for (key, value) in &self.metadata {
            Self::write_string(&mut out, key);
            out.extend_from_slice(&value.type_id().to_le_bytes());
            Self::write_value(&mut out, value);
        }

        let alignment = self.alignment as usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut running: u64 = 0;
        for t in &self.tensors {
            let numel: u64 = t.dims.iter().product();
            let expected = tensor_byte_len(t.ty, numel)? as usize;
            if t.data.len() != expected {
                return Err(GgufError::TensorSize {
                    expected,
                    name: t.name.clone(),
                    actual: t.data.len(),
                });
            }
            let aligned = (running as usize).div_ceil(alignment) * alignment;
            offsets.push(aligned as u64);
            running = aligned as u64 + expected as u64;
        }

        for (t, offset) in self.tensors.iter().zip(&offsets) {
            Self::write_string(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ty.id().to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }

        let pad = (alignment - (out.len() % alignment)) % alignment;
        out.resize(out.len() + pad, 0);

        // Tensor data, aligned relative to the data section start.
        let data_start = out.len();
        for (t, offset) in self.tensors.iter().zip(&offsets) {
            let target = data_start + *offset as usize;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(&t.data);
        }
        Ok(out)
    }

    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), GgufError> {
        let bytes = self.build()?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}
