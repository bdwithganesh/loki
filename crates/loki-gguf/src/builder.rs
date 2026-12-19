//! GGUF v3 writer used by tests, tools and `loki` synthetic fixtures.

use std::io::{BufWriter, Write};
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

    fn write_string<W: Write + ?Sized>(out: &mut W, s: &str) -> Result<(), GgufError> {
        out.write_all(&(s.len() as u64).to_le_bytes())?;
        out.write_all(s.as_bytes())?;
        Ok(())
    }

    fn write_value<W: Write + ?Sized>(out: &mut W, v: &Value) -> Result<(), GgufError> {
        match v {
            Value::U8(x) => out.write_all(&[*x])?,
            Value::I8(x) => out.write_all(&[*x as u8])?,
            Value::U16(x) => out.write_all(&x.to_le_bytes())?,
            Value::I16(x) => out.write_all(&x.to_le_bytes())?,
            Value::U32(x) => out.write_all(&x.to_le_bytes())?,
            Value::I32(x) => out.write_all(&x.to_le_bytes())?,
            Value::F32(x) => out.write_all(&x.to_le_bytes())?,
            Value::Bool(x) => out.write_all(&[u8::from(*x)])?,
            Value::String(s) => Self::write_string(out, s)?,
            Value::Array { ty, values } => {
                out.write_all(&ty.to_le_bytes())?;
                out.write_all(&(values.len() as u64).to_le_bytes())?;
                for item in values {
                    if item.type_id() != *ty {
                        // Tolerate flexible integer/float arrays by coercing when needed.
                        Self::write_coerced(out, *ty, item)?;
                    } else {
                        Self::write_value(out, item)?;
                    }
                }
            }
            Value::U64(x) => out.write_all(&x.to_le_bytes())?,
            Value::I64(x) => out.write_all(&x.to_le_bytes())?,
            Value::F64(x) => out.write_all(&x.to_le_bytes())?,
        }
        Ok(())
    }

    fn write_coerced<W: Write + ?Sized>(out: &mut W, ty: u32, v: &Value) -> Result<(), GgufError> {
        // Used for typed arrays declared with a specific element type.
        match ty {
            0 => out.write_all(&[v.as_u64().unwrap_or(0) as u8])?,
            1 => out.write_all(&[v.as_i64().unwrap_or(0) as i8 as u8])?,
            2 => out.write_all(&(v.as_u64().unwrap_or(0) as u16).to_le_bytes())?,
            3 => out.write_all(&(v.as_i64().unwrap_or(0) as i16).to_le_bytes())?,
            4 => out.write_all(&(v.as_u64().unwrap_or(0) as u32).to_le_bytes())?,
            5 => out.write_all(&(v.as_i64().unwrap_or(0) as i32).to_le_bytes())?,
            6 => out.write_all(&(v.as_f32().unwrap_or(0.0)).to_le_bytes())?,
            7 => out.write_all(&[u8::from(v.as_bool().unwrap_or(false))])?,
            8 => Self::write_string(out, v.as_str().unwrap_or_default())?,
            10 => out.write_all(&v.as_u64().unwrap_or(0).to_le_bytes())?,
            11 => out.write_all(&v.as_i64().unwrap_or(0).to_le_bytes())?,
            12 => out.write_all(&v.as_f64().unwrap_or(0.0).to_le_bytes())?,
            _ => {}
        }
        Ok(())
    }

    /// Stream the complete file to any writer without building the whole file in memory.
    pub fn write_to<W: Write + ?Sized>(&self, out: &mut W) -> Result<(), GgufError> {
        let mut header = Vec::new();
        header.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        header.extend_from_slice(&self.version.to_le_bytes());
        header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());

        for (key, value) in &self.metadata {
            Self::write_string(&mut header, key)?;
            header.extend_from_slice(&value.type_id().to_le_bytes());
            Self::write_value(&mut header, value)?;
        }

        let alignment = self.alignment.max(1) as u64;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut running: u64 = 0;
        for t in &self.tensors {
            let numel = t
                .dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| GgufError::BadTensorShape(t.name.clone()))?;
            let expected = tensor_byte_len(t.ty, numel)? as usize;
            if t.data.len() != expected {
                return Err(GgufError::TensorSize {
                    expected,
                    name: t.name.clone(),
                    actual: t.data.len(),
                });
            }
            let aligned = running.div_ceil(alignment) * alignment;
            offsets.push(aligned);
            running = aligned
                .checked_add(expected as u64)
                .ok_or_else(|| GgufError::BadTensorShape(t.name.clone()))?;
        }

        for (t, offset) in self.tensors.iter().zip(&offsets) {
            Self::write_string(&mut header, &t.name)?;
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ty.id().to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());
        }

        let alignment = alignment as usize;
        let pad = (alignment - (header.len() % alignment)) % alignment;
        header.resize(header.len() + pad, 0);
        out.write_all(&header)?;

        // Tensor data, aligned relative to the data section start.
        let mut data_written: u64 = 0;
        const ZEROS: [u8; 64] = [0u8; 64];
        for (t, &offset) in self.tensors.iter().zip(&offsets) {
            let mut remaining = offset.saturating_sub(data_written) as usize;
            while remaining > 0 {
                let n = remaining.min(ZEROS.len());
                out.write_all(&ZEROS[..n])?;
                remaining -= n;
            }
            out.write_all(&t.data)?;
            data_written = offset + t.data.len() as u64;
        }
        Ok(())
    }

    /// Serialize the complete file to bytes.
    pub fn build(&self) -> Result<Vec<u8>, GgufError> {
        let mut out = Vec::new();
        self.write_to(&mut out)?;
        Ok(out)
    }

    /// Write the complete file to disk, streaming tensor data.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), GgufError> {
        let file = std::fs::File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_to(&mut writer)?;
        writer.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Value;

    #[test]
    fn write_to_matches_build() {
        let mut b = GgufBuilder::new().with_alignment(64);
        b.add_metadata("general.alignment", Value::U32(64));
        b.add_metadata("test.key", Value::String("value".into()));
        b.add_metadata(
            "test.arr",
            Value::Array {
                ty: 8,
                values: vec![Value::String("x".into()), Value::String("y".into())],
            },
        );
        b.add_tensor("t", &[32], GgmlType::Q8_0, vec![0x5Au8; 34]);
        b.add_tensor("u", &[64], GgmlType::F32, vec![0u8; 256]);
        let built = b.build().unwrap();
        let mut streamed = Vec::new();
        b.write_to(&mut streamed).unwrap();
        assert_eq!(built, streamed);
        let parsed = crate::GgufFile::from_bytes(streamed).unwrap();
        assert_eq!(parsed.alignment(), 64);
        assert_eq!(parsed.tensor("t").unwrap().ty, GgmlType::Q8_0);
        assert_eq!(parsed.tensor("u").unwrap().dims, vec![64]);
    }
}
