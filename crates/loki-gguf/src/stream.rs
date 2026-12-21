//! Streaming GGUF v3 writer for bounded-memory conversion.
//!
//! [`GgufStreamBuilder`] computes deterministic tensor offsets up front, writes
//! the header through any [`Write`] sink, and then accepts tensor payloads one
//! at a time (optionally in chunks) while inserting the alignment padding
//! between tensors. The resulting bytes round-trip through
//! [`crate::GgufFile::from_bytes`] and [`crate::GgufFile::open`].

use std::io::Write;

use crate::quant::tensor_byte_len;
use crate::{valid_gguf_alignment, GgmlType, GgufError, Value, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC};

fn invalid_input(msg: impl Into<String>) -> GgufError {
    GgufError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        msg.into(),
    ))
}

#[derive(Debug, Clone)]
struct StreamTensor {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    byte_len: u64,
    offset: u64,
}

/// Incremental GGUF v3 writer. Metadata and tensor headers are declared first,
/// then [`GgufStreamBuilder::write_header`] fixes all offsets and writes the
/// header, and finally tensors are streamed in ascending offset order.
#[derive(Debug)]
pub struct GgufStreamBuilder {
    metadata: Vec<(String, Value)>,
    tensors: Vec<StreamTensor>,
    written: Vec<bool>,
    header_written: bool,
    data_offset: u64,
    data_written: u64,
    /// Set when any fallible operation fails. Once poisoned, every further
    /// fallible call returns an error so a partially written stream (padding,
    /// chunks, or a partial header) can never be retried or finished.
    failed: bool,
}

impl Default for GgufStreamBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufStreamBuilder {
    pub fn new() -> Self {
        Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
            written: Vec::new(),
            header_written: false,
            data_offset: 0,
            data_written: 0,
            failed: false,
        }
    }

    pub fn add_metadata(&mut self, key: impl Into<String>, value: Value) -> &mut Self {
        self.metadata.push((key.into(), value));
        self
    }

    fn check_usable(&self) -> Result<(), GgufError> {
        if self.failed {
            Err(invalid_input(
                "GGUF stream builder is in a failed state after an earlier error; discard it",
            ))
        } else {
            Ok(())
        }
    }

    /// Declare a tensor whose payload will be streamed later. `dims` follows
    /// ggml order (`dims[0]` is contiguous) and `byte_len` must equal
    /// `tensor_byte_len(ty, prod(dims))`.
    pub fn add_tensor_header(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        ty: GgmlType,
        byte_len: u64,
    ) -> Result<&mut Self, GgufError> {
        self.check_usable()?;
        match self.push_tensor_header(name, dims, ty, byte_len) {
            Ok(()) => Ok(self),
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }

    fn push_tensor_header(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        ty: GgmlType,
        byte_len: u64,
    ) -> Result<(), GgufError> {
        if self.header_written {
            return Err(invalid_input(
                "tensor headers cannot be added after write_header",
            ));
        }
        let name = name.into();
        if self.tensors.iter().any(|t| t.name == name) {
            return Err(GgufError::DuplicateTensor(name));
        }
        if dims.is_empty() || dims.len() > 8 || dims.iter().any(|&d| d == 0) {
            return Err(GgufError::BadTensorShape(name));
        }
        let mut numel: u64 = 1;
        for &d in dims {
            numel = numel
                .checked_mul(d)
                .ok_or_else(|| GgufError::BadTensorShape(name.clone()))?;
        }
        let expected = tensor_byte_len(ty, numel)?;
        if expected != byte_len {
            return Err(GgufError::VirtualSizeMismatch {
                name,
                expected,
                actual: byte_len,
            });
        }
        self.tensors.push(StreamTensor {
            name,
            dims: dims.to_vec(),
            ty,
            byte_len,
            offset: 0,
        });
        self.written.push(false);
        Ok(())
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Byte offset of tensor `index` relative to the data section start (only
    /// valid after [`GgufStreamBuilder::write_header`]).
    pub fn tensor_offset(&self, index: usize) -> Option<u64> {
        if !self.header_written {
            return None;
        }
        self.tensors.get(index).map(|t| t.offset)
    }

    /// Byte offset of the tensor data section from the start of the file.
    pub fn data_offset(&self) -> Option<u64> {
        self.header_written.then_some(self.data_offset)
    }

    fn resolve_alignment(&self) -> Result<u64, GgufError> {
        let mut alignment: Option<u64> = None;
        for (key, value) in &self.metadata {
            if key != "general.alignment" {
                continue;
            }
            let Some(a) = value.as_u64().filter(|a| valid_gguf_alignment(*a)) else {
                return Err(GgufError::InvalidAlignment(format!(
                    "general.alignment metadata must be a positive power-of-two integer, got {value:?}"
                )));
            };
            match alignment {
                Some(prev) if prev != a => {
                    return Err(GgufError::InvalidAlignment(format!(
                        "conflicting general.alignment metadata values: {prev} and {a}"
                    )));
                }
                _ => alignment = Some(a),
            }
        }
        Ok(alignment.unwrap_or(GGUF_DEFAULT_ALIGNMENT))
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
            12 => out.write_all(&(v.as_f64().unwrap_or(0.0)).to_le_bytes())?,
            _ => {}
        }
        Ok(())
    }

    /// Compute deterministic aligned offsets, write the complete GGUF v3
    /// header (including alignment padding to the data section), and return
    /// the data-section offset from the start of the file.
    ///
    /// Any error (including an I/O failure while writing the header) poisons
    /// the builder; discard it and start over.
    pub fn write_header<W: Write + ?Sized>(&mut self, out: &mut W) -> Result<u64, GgufError> {
        self.check_usable()?;
        match self.write_header_inner(out) {
            Ok(offset) => Ok(offset),
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }

    fn write_header_inner<W: Write + ?Sized>(&mut self, out: &mut W) -> Result<u64, GgufError> {
        if self.header_written {
            return Err(invalid_input("GGUF header has already been written"));
        }
        let alignment = self.resolve_alignment()?;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut running = 0u64;
        for t in &self.tensors {
            let aligned = running
                .checked_next_multiple_of(alignment)
                .ok_or_else(|| GgufError::BadTensorShape(t.name.clone()))?;
            offsets.push(aligned);
            running = aligned
                .checked_add(t.byte_len)
                .ok_or_else(|| GgufError::BadTensorShape(t.name.clone()))?;
        }

        let mut header = Vec::new();
        header.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            Self::write_string(&mut header, key)?;
            header.extend_from_slice(&value.type_id().to_le_bytes());
            Self::write_value(&mut header, value)?;
        }
        for (t, &offset) in self.tensors.iter().zip(&offsets) {
            Self::write_string(&mut header, &t.name)?;
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ty.id().to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());
        }
        let align = alignment as usize;
        let pad = (align - (header.len() % align)) % align;
        header
            .len()
            .checked_add(pad)
            .ok_or_else(|| GgufError::BadTensorShape("<header>".to_string()))?;
        header.resize(header.len() + pad, 0);
        out.write_all(&header)?;

        let data_offset = header.len() as u64;
        for (t, &offset) in self.tensors.iter_mut().zip(&offsets) {
            t.offset = offset;
        }
        self.data_offset = data_offset;
        self.data_written = 0;
        self.header_written = true;
        Ok(data_offset)
    }

    fn check_writable(&self, index: usize) -> Result<&StreamTensor, GgufError> {
        if !self.header_written {
            return Err(invalid_input("write_header must be called before tensors"));
        }
        let t = self
            .tensors
            .get(index)
            .ok_or_else(|| GgufError::TensorNotFound(format!("#{index}")))?;
        if self.written[index] {
            return Err(invalid_input(format!(
                "tensor #{index} ('{}') was already written",
                t.name
            )));
        }
        if self.written[..index].iter().any(|w| !*w) {
            return Err(invalid_input(format!(
                "tensor #{index} ('{}') must be written in header order",
                t.name
            )));
        }
        if t.offset < self.data_written {
            return Err(invalid_input(format!(
                "tensor #{index} ('{}') offset {} precedes the current data position {}; tensors must be written in header order",
                t.name, t.offset, self.data_written
            )));
        }
        Ok(t)
    }

    fn write_gap<W: Write + ?Sized>(&mut self, out: &mut W, index: usize) -> Result<(), GgufError> {
        let gap = self.tensors[index].offset - self.data_written;
        const ZEROS: [u8; 64] = [0u8; 64];
        let mut remaining = gap;
        while remaining > 0 {
            let n = remaining.min(ZEROS.len() as u64) as usize;
            out.write_all(&ZEROS[..n])?;
            remaining -= n as u64;
        }
        Ok(())
    }

    /// Stream one complete tensor payload. `bytes.len()` must equal the
    /// tensor's declared `byte_len`. Any error poisons the builder.
    pub fn write_tensor<W: Write + ?Sized>(
        &mut self,
        out: &mut W,
        index: usize,
        bytes: &[u8],
    ) -> Result<(), GgufError> {
        self.check_usable()?;
        match self.write_tensor_inner(out, index, bytes) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }

    fn write_tensor_inner<W: Write + ?Sized>(
        &mut self,
        out: &mut W,
        index: usize,
        bytes: &[u8],
    ) -> Result<(), GgufError> {
        let expected = {
            let t = self.check_writable(index)?;
            t.byte_len
        };
        if bytes.len() as u64 != expected {
            return Err(GgufError::VirtualSizeMismatch {
                name: self.tensors[index].name.clone(),
                expected,
                actual: bytes.len() as u64,
            });
        }
        self.write_gap(out, index)?;
        out.write_all(bytes)?;
        self.data_written = self.tensors[index].offset + expected;
        self.written[index] = true;
        Ok(())
    }

    /// Stream one tensor payload from chunks whose combined length must equal
    /// the declared `byte_len`. Any error (including a chunk or I/O error or a
    /// length mismatch after partial output) poisons the builder.
    pub fn write_tensor_chunks<W: Write + ?Sized, I>(
        &mut self,
        out: &mut W,
        index: usize,
        chunks: I,
    ) -> Result<(), GgufError>
    where
        I: IntoIterator<Item = Result<Vec<u8>, std::io::Error>>,
    {
        self.check_usable()?;
        match self.write_tensor_chunks_inner(out, index, chunks) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }

    fn write_tensor_chunks_inner<W: Write + ?Sized, I>(
        &mut self,
        out: &mut W,
        index: usize,
        chunks: I,
    ) -> Result<(), GgufError>
    where
        I: IntoIterator<Item = Result<Vec<u8>, std::io::Error>>,
    {
        let expected = {
            let t = self.check_writable(index)?;
            t.byte_len
        };
        let name = self.tensors[index].name.clone();
        self.write_gap(out, index)?;
        let mut total = 0u64;
        for chunk in chunks {
            let chunk = chunk?;
            total = total.saturating_add(chunk.len() as u64);
            if total > expected {
                return Err(GgufError::VirtualSizeMismatch {
                    name,
                    expected,
                    actual: total,
                });
            }
            out.write_all(&chunk)?;
        }
        if total != expected {
            return Err(GgufError::VirtualSizeMismatch {
                name,
                expected,
                actual: total,
            });
        }
        self.data_written = self.tensors[index].offset + expected;
        self.written[index] = true;
        Ok(())
    }

    /// Verify that every declared tensor was written. Failing here poisons the
    /// builder.
    pub fn finish(&mut self) -> Result<(), GgufError> {
        self.check_usable()?;
        match self.finish_inner() {
            Ok(()) => Ok(()),
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }

    fn finish_inner(&self) -> Result<(), GgufError> {
        if !self.header_written {
            return Err(invalid_input("write_header has not been called"));
        }
        if let Some((i, _)) = self.written.iter().enumerate().find(|(_, w)| !**w) {
            return Err(invalid_input(format!(
                "tensor #{i} ('{}') was not written",
                self.tensors[i].name
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GgufFile;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn stream_roundtrip_with_alignment_and_metadata() {
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("general.alignment", Value::U32(64));
        b.add_metadata(
            "tokenizer.ggml.tokens",
            Value::Array {
                ty: 8,
                values: vec![Value::String("a".into()), Value::String("b".into())],
            },
        );
        b.add_tensor_header("first", &[2, 3], GgmlType::F32, 6 * 4)
            .unwrap();
        b.add_tensor_header("second", &[4], GgmlType::F32, 4 * 4)
            .unwrap();

        let mut out = Vec::new();
        let data_offset = b.write_header(&mut out).unwrap();
        assert_eq!(data_offset % 64, 0);
        assert_eq!(b.data_offset(), Some(data_offset));
        assert_eq!(b.tensor_offset(0), Some(0));
        assert_eq!(b.tensor_offset(1), Some(64));

        let first = f32_bytes(&(0..6).map(|i| i as f32).collect::<Vec<_>>());
        let second = f32_bytes(&[10.0, 11.0, 12.0, 13.0]);
        b.write_tensor(&mut out, 0, &first).unwrap();
        let chunks = vec![Ok(second[..8].to_vec()), Ok(second[8..].to_vec())];
        b.write_tensor_chunks(&mut out, 1, chunks).unwrap();
        b.finish().unwrap();

        let f = GgufFile::from_bytes(out).unwrap();
        assert_eq!(f.alignment(), 64);
        assert_eq!(f.data_offset(), data_offset as usize);
        assert_eq!(f.architecture(), Some("llama"));
        assert_eq!(
            f.tensor_f32("first").unwrap(),
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        assert_eq!(
            f.tensor_f32("second").unwrap(),
            vec![10.0, 11.0, 12.0, 13.0]
        );
        assert_eq!(f.tensor("second").unwrap().offset, 64);
        assert_eq!(
            f.get("tokenizer.ggml.tokens")
                .unwrap()
                .as_string_array()
                .unwrap(),
            vec!["a", "b"]
        );
    }

    #[test]
    fn stream_default_alignment_matches_builder_layout() {
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_tensor_header("a", &[3], GgmlType::F32, 12).unwrap();
        b.add_tensor_header("b", &[5], GgmlType::F32, 20).unwrap();
        let mut out = Vec::new();
        let data_offset = b.write_header(&mut out).unwrap();
        b.write_tensor(&mut out, 0, &[1u8; 12]).unwrap();
        b.write_tensor(&mut out, 1, &[2u8; 20]).unwrap();
        b.finish().unwrap();
        let f = GgufFile::from_bytes(out).unwrap();
        assert_eq!(f.data_offset(), data_offset as usize);
        assert_eq!(f.alignment(), 32);
        assert_eq!(f.tensor("a").unwrap().offset, 0);
        assert_eq!(f.tensor("b").unwrap().offset, 32);
        assert_eq!(f.tensor_bytes("b").unwrap(), &[2u8; 20]);
    }

    #[test]
    fn stream_rejects_bad_usage_and_poisons_builder() {
        // Wrong byte_len at declaration poisons immediately.
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        assert!(matches!(
            b.add_tensor_header("t", &[4], GgmlType::F32, 15),
            Err(GgufError::VirtualSizeMismatch {
                expected: 16,
                actual: 15,
                ..
            })
        ));
        assert!(b.add_tensor_header("t", &[4], GgmlType::F32, 16).is_err());
        assert!(b.write_header(&mut Vec::new()).is_err());
        assert!(b.finish().is_err());

        // Duplicate name poisons.
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_tensor_header("t", &[4], GgmlType::F32, 16).unwrap();
        assert!(matches!(
            b.add_tensor_header("t", &[4], GgmlType::F32, 16),
            Err(GgufError::DuplicateTensor(_))
        ));
        assert!(b
            .add_tensor_header("other", &[4], GgmlType::F32, 16)
            .is_err());
        assert!(b.finish().is_err());

        // Zero dimension poisons.
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        assert!(matches!(
            b.add_tensor_header("z", &[0], GgmlType::F32, 0),
            Err(GgufError::BadTensorShape(_))
        ));
        assert!(b.add_tensor_header("ok", &[4], GgmlType::F32, 16).is_err());

        // Writing before header poisons.
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_tensor_header("t", &[4], GgmlType::F32, 16).unwrap();
        let mut out = Vec::new();
        assert!(b.write_tensor(&mut out, 0, &[0u8; 16]).is_err());
        assert!(b.write_header(&mut out).is_err());
        assert!(b.finish().is_err());

        // Wrong payload size after header poisons; retry must not append bytes.
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_tensor_header("t", &[4], GgmlType::F32, 16).unwrap();
        let mut out = Vec::new();
        b.write_header(&mut out).unwrap();
        let len_after_header = out.len();
        assert!(matches!(
            b.write_tensor(&mut out, 0, &[0u8; 15]),
            Err(GgufError::VirtualSizeMismatch { .. })
        ));
        assert!(b.write_tensor(&mut out, 0, &[0u8; 16]).is_err());
        assert_eq!(out.len(), len_after_header, "poisoned retry must not write");
        assert!(b.finish().is_err());

        // Double write poisons; a clean builder still finishes correctly.
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_tensor_header("t", &[4], GgmlType::F32, 16).unwrap();
        let mut out = Vec::new();
        b.write_header(&mut out).unwrap();
        b.write_tensor(&mut out, 0, &[0u8; 16]).unwrap();
        assert!(b.write_tensor(&mut out, 0, &[0u8; 16]).is_err());
        assert!(b.finish().is_err());

        // Duplicate header write poisons.
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_tensor_header("t", &[4], GgmlType::F32, 16).unwrap();
        let mut out = Vec::new();
        b.write_header(&mut out).unwrap();
        assert!(b.write_header(&mut out).is_err());
        assert!(b.write_tensor(&mut out, 0, &[0u8; 16]).is_err());
        assert!(b.finish().is_err());

        // finish() before all tensors are written fails and poisons.
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_tensor_header("t", &[4], GgmlType::F32, 16).unwrap();
        let mut out = Vec::new();
        b.write_header(&mut out).unwrap();
        assert!(b.finish().is_err());
        assert!(b.write_tensor(&mut out, 0, &[0u8; 16]).is_err());
    }

    #[test]
    fn stream_rejects_wrong_chunk_total_out_of_order_and_chunk_errors() {
        // Out-of-order write fails and poisons.
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_tensor_header("a", &[4], GgmlType::F32, 16).unwrap();
        b.add_tensor_header("b", &[4], GgmlType::F32, 16).unwrap();
        let mut out = Vec::new();
        b.write_header(&mut out).unwrap();
        assert!(b.write_tensor(&mut out, 1, &[0u8; 16]).is_err());
        assert!(b.write_tensor(&mut out, 0, &[0u8; 16]).is_err());
        assert!(b.finish().is_err());

        // Short chunks fail after writing available bytes; retry/finish are rejected.
        let mut b2 = GgufStreamBuilder::new();
        b2.add_metadata("general.architecture", Value::String("llama".into()));
        b2.add_tensor_header("a", &[4], GgmlType::F32, 16).unwrap();
        let mut out2 = Vec::new();
        b2.write_header(&mut out2).unwrap();
        let err = b2.write_tensor_chunks(&mut out2, 0, vec![Ok(vec![0u8; 8]), Ok(vec![0u8; 4])]);
        assert!(matches!(
            err,
            Err(GgufError::VirtualSizeMismatch {
                expected: 16,
                actual: 12,
                ..
            })
        ));
        let len_after_failure = out2.len();
        assert!(b2.finish().is_err());
        assert!(b2.write_tensor(&mut out2, 0, &[0u8; 16]).is_err());
        assert_eq!(out2.len(), len_after_failure);

        // Oversized chunks fail and poison.
        let mut b3 = GgufStreamBuilder::new();
        b3.add_metadata("general.architecture", Value::String("llama".into()));
        b3.add_tensor_header("a", &[4], GgmlType::F32, 16).unwrap();
        let mut out3 = Vec::new();
        b3.write_header(&mut out3).unwrap();
        let err = b3.write_tensor_chunks(&mut out3, 0, vec![Ok(vec![0u8; 20])]);
        assert!(matches!(
            err,
            Err(GgufError::VirtualSizeMismatch {
                expected: 16,
                actual: 20,
                ..
            })
        ));
        assert!(b3
            .write_tensor_chunks(&mut out3, 0, vec![Ok(vec![0u8; 16])])
            .is_err());
        assert!(b3.finish().is_err());

        // A chunk iterator error after partial output poisons; no retry.
        let mut b4 = GgufStreamBuilder::new();
        b4.add_metadata("general.architecture", Value::String("llama".into()));
        b4.add_tensor_header("a", &[4], GgmlType::F32, 16).unwrap();
        let mut out4 = Vec::new();
        b4.write_header(&mut out4).unwrap();
        let chunks = vec![
            Ok(vec![1u8; 8]),
            Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "injected chunk error",
            )),
            Ok(vec![2u8; 8]),
        ];
        let len_before = out4.len();
        assert!(b4.write_tensor_chunks(&mut out4, 0, chunks).is_err());
        assert_eq!(
            out4.len(),
            len_before + 8,
            "only the first chunk is emitted"
        );
        assert!(b4.write_tensor(&mut out4, 0, &[0u8; 16]).is_err());
        assert!(b4.finish().is_err());
        assert_eq!(out4.len(), len_before + 8);
    }

    struct FailingWriter {
        allow: usize,
        written: usize,
    }

    impl Write for FailingWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.written >= self.allow {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Other,
                    "injected header write failure",
                ));
            }
            let n = (self.allow - self.written).min(buf.len());
            self.written += n;
            if n < buf.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Other,
                    "injected partial header write failure",
                ));
            }
            Ok(n)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn stream_header_write_error_poisons_builder() {
        for allow in [0usize, 10] {
            let mut b = GgufStreamBuilder::new();
            b.add_metadata("general.architecture", Value::String("llama".into()));
            b.add_tensor_header("a", &[4], GgmlType::F32, 16).unwrap();
            let mut failing = FailingWriter { allow, written: 0 };
            assert!(b.write_header(&mut failing).is_err());
            // Retrying the header or writing tensors/finish must all fail and
            // must not emit a second (or complete) header.
            let mut out = Vec::new();
            assert!(b.write_header(&mut out).is_err());
            assert!(out.is_empty());
            assert!(b.write_tensor(&mut out, 0, &[0u8; 16]).is_err());
            assert!(b.add_tensor_header("b", &[4], GgmlType::F32, 16).is_err());
            assert!(b.finish().is_err());
            assert!(out.is_empty());
        }
    }

    #[test]
    fn stream_rejects_invalid_alignment_metadata() {
        let mut b = GgufStreamBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("general.alignment", Value::U32(48));
        let mut out = Vec::new();
        assert!(matches!(
            b.write_header(&mut out),
            Err(GgufError::InvalidAlignment(_))
        ));
        // Alignment failure poisons too.
        assert!(b.write_header(&mut out).is_err());
        assert!(b.write_tensor(&mut out, 0, &[]).is_err());
    }
}
