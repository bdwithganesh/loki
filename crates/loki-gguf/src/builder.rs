//! GGUF v3 writer used by tests, tools and `loki` synthetic fixtures.

use std::io::{BufWriter, Write};
use std::path::Path;

use crate::quant::tensor_byte_len;
use crate::{
    valid_gguf_alignment, GgmlType, GgufError, Value, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC,
    GGUF_MAX_ALIGNMENT,
};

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
    /// Explicit alignment from [`GgufBuilder::with_alignment`], if any.
    alignment: Option<u64>,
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
            alignment: None,
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn with_version(mut self, version: u32) -> Self {
        self.version = version;
        self
    }

    /// Set an explicit tensor alignment (a power of two from 1 to 1 MiB).
    ///
    /// Alignment is validated and resolved when writing: if
    /// `general.alignment` metadata was added it must agree with this value,
    /// and if it is absent the writer emits it so readers decode the same
    /// data offset.
    pub fn with_alignment(mut self, alignment: u64) -> Self {
        self.alignment = Some(alignment);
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

    /// Resolve the single effective alignment from `with_alignment` and/or
    /// `general.alignment` metadata. Returns `(alignment, emit_metadata)`
    /// where `emit_metadata` is true when an explicit non-default alignment
    /// needs a synthetic `general.alignment` entry so readers agree with the
    /// header padding and tensor offsets.
    fn resolve_alignment(&self) -> Result<(u64, bool), GgufError> {
        let mut metadata_alignment: Option<u64> = None;
        for (key, value) in &self.metadata {
            if key != "general.alignment" {
                continue;
            }
            let Some(a) = value.as_u64() else {
                return Err(GgufError::InvalidAlignment(format!(
                    "general.alignment metadata must be a positive power-of-two integer, got {value:?}"
                )));
            };
            if !valid_gguf_alignment(a) {
                return Err(GgufError::InvalidAlignment(format!(
                    "general.alignment metadata {a} must be a power of two between 1 and {GGUF_MAX_ALIGNMENT}"
                )));
            }
            match metadata_alignment {
                Some(prev) if prev != a => {
                    return Err(GgufError::InvalidAlignment(format!(
                        "conflicting general.alignment metadata values: {prev} and {a}"
                    )));
                }
                _ => metadata_alignment = Some(a),
            }
        }
        if let Some(a) = self.alignment {
            if !valid_gguf_alignment(a) {
                return Err(GgufError::InvalidAlignment(format!(
                    "alignment {a} must be a power of two between 1 and {GGUF_MAX_ALIGNMENT}"
                )));
            }
        }
        let effective = match (self.alignment, metadata_alignment) {
            (Some(a), Some(m)) if a != m => {
                return Err(GgufError::InvalidAlignment(format!(
                    "conflicting alignments: with_alignment({a}) vs general.alignment metadata ({m})"
                )));
            }
            (Some(a), _) => a,
            (None, Some(m)) => m,
            (None, None) => GGUF_DEFAULT_ALIGNMENT,
        };
        let emit_metadata = metadata_alignment.is_none() && effective != GGUF_DEFAULT_ALIGNMENT;
        Ok((effective, emit_metadata))
    }

    /// Stream the complete file to any writer without building the whole file in memory.
    pub fn write_to<W: Write + ?Sized>(&self, out: &mut W) -> Result<(), GgufError> {
        let (alignment, emit_alignment_metadata) = self.resolve_alignment()?;
        let metadata_count = self.metadata.len() as u64 + u64::from(emit_alignment_metadata);
        let mut header = Vec::new();
        header.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        header.extend_from_slice(&self.version.to_le_bytes());
        header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&metadata_count.to_le_bytes());

        for (key, value) in &self.metadata {
            Self::write_string(&mut header, key)?;
            header.extend_from_slice(&value.type_id().to_le_bytes());
            Self::write_value(&mut header, value)?;
        }
        if emit_alignment_metadata {
            let align_value = Value::U32(alignment as u32);
            Self::write_string(&mut header, "general.alignment")?;
            header.extend_from_slice(&align_value.type_id().to_le_bytes());
            Self::write_value(&mut header, &align_value)?;
        }

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut running: u64 = 0;
        for t in &self.tensors {
            let numel = t
                .dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| GgufError::BadTensorShape(t.name.clone()))?;
            let expected = tensor_byte_len(t.ty, numel)?;
            let expected_usize =
                usize::try_from(expected).map_err(|_| GgufError::BadTensorShape(t.name.clone()))?;
            if t.data.len() != expected_usize {
                return Err(GgufError::TensorSize {
                    expected: expected_usize,
                    name: t.name.clone(),
                    actual: t.data.len(),
                });
            }
            let aligned = running
                .checked_next_multiple_of(alignment)
                .ok_or_else(|| GgufError::BadTensorShape(t.name.clone()))?;
            offsets.push(aligned);
            running = aligned
                .checked_add(expected)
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
        let header_len = header
            .len()
            .checked_add(pad)
            .ok_or_else(|| GgufError::BadTensorShape("<header>".to_string()))?;
        header.resize(header_len, 0);
        out.write_all(&header)?;

        // Tensor data, aligned relative to the data section start.
        let mut data_written: u64 = 0;
        const ZEROS: [u8; 64] = [0u8; 64];
        for (t, &offset) in self.tensors.iter().zip(&offsets) {
            let mut remaining = offset.saturating_sub(data_written);
            while remaining > 0 {
                let n = (remaining.min(ZEROS.len() as u64)) as usize;
                out.write_all(&ZEROS[..n])?;
                remaining -= n as u64;
            }
            out.write_all(&t.data)?;
            data_written = offset
                .checked_add(t.data.len() as u64)
                .ok_or_else(|| GgufError::BadTensorShape(t.name.clone()))?;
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

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn alignment_metadata_alone_controls_layout() {
        let mut b = GgufBuilder::new();
        b.add_metadata("general.alignment", Value::U32(64));
        b.add_tensor(
            "t",
            &[8],
            GgmlType::F32,
            f32_bytes(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        );
        b.add_tensor("u", &[4], GgmlType::F32, f32_bytes(&[8.0, 9.0, 10.0, 11.0]));
        let bytes = b.build().unwrap();
        let f = crate::GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(f.alignment(), 64);
        assert_eq!(f.data_offset() % 64, 0);
        assert_eq!(f.tensor("t").unwrap().offset, 0);
        assert_eq!(f.tensor("u").unwrap().offset, 64);
        assert_eq!(
            f.tensor_f32("t").unwrap(),
            (0..8).map(|i| i as f32).collect::<Vec<_>>()
        );
        assert_eq!(f.tensor_f32("u").unwrap(), vec![8.0, 9.0, 10.0, 11.0]);
    }

    #[test]
    fn with_alignment_alone_emits_metadata_and_controls_layout() {
        let mut b = GgufBuilder::new().with_alignment(64);
        b.add_tensor("t", &[8], GgmlType::F32, f32_bytes(&[1.0; 8]));
        b.add_tensor("u", &[4], GgmlType::F32, f32_bytes(&[2.0; 4]));
        let bytes = b.build().unwrap();
        let f = crate::GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(f.alignment(), 64);
        assert_eq!(f.get_u32("general.alignment"), Some(64));
        assert_eq!(f.data_offset() % 64, 0);
        assert_eq!(f.tensor("u").unwrap().offset, 64);
        assert_eq!(f.tensor_f32("t").unwrap(), vec![1.0; 8]);
        assert_eq!(f.tensor_f32("u").unwrap(), vec![2.0; 4]);
    }

    #[test]
    fn default_alignment_matches_parser_default() {
        let mut b = GgufBuilder::new();
        b.add_tensor("t", &[4], GgmlType::F32, f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
        let bytes = b.build().unwrap();
        let f = crate::GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(f.alignment() as u64, GGUF_DEFAULT_ALIGNMENT);
        assert!(f.get("general.alignment").is_none());
        assert_eq!(f.tensor_f32("t").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn conflicting_and_invalid_alignments_are_rejected() {
        let mut b = GgufBuilder::new().with_alignment(64);
        b.add_metadata("general.alignment", Value::U32(32));
        let err = b.build().unwrap_err();
        assert!(matches!(err, GgufError::InvalidAlignment(_)));
        assert!(err.to_string().contains("conflicting"));

        let mut b = GgufBuilder::new();
        b.add_metadata("general.alignment", Value::U32(48));
        assert!(matches!(b.build(), Err(GgufError::InvalidAlignment(_))));

        let mut b = GgufBuilder::new();
        b.add_metadata("general.alignment", Value::String("64".into()));
        assert!(matches!(b.build(), Err(GgufError::InvalidAlignment(_))));

        let mut b = GgufBuilder::new();
        b.add_metadata("general.alignment", Value::U32(32));
        b.add_metadata("general.alignment", Value::U32(64));
        assert!(matches!(b.build(), Err(GgufError::InvalidAlignment(_))));

        for bad in [0u64, 3, 48, GGUF_MAX_ALIGNMENT + 1] {
            let b = GgufBuilder::new().with_alignment(bad);
            assert!(
                matches!(b.build(), Err(GgufError::InvalidAlignment(_))),
                "alignment {bad} should be rejected"
            );
        }
    }
}
