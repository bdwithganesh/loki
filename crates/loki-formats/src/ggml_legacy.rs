//! Bounded parser for legacy pre-GGUF GGML checkpoints (`ggml`, `ggmf`,
//! `ggjt`, `ggla`).
//!
//! Legacy files are inspect-only: this module validates and summarizes the
//! header, hyperparameters, vocabulary and tensor directory (names, dims, types
//! and byte sizes) without exposing weight loading. Both the on-disk magic byte
//! order used by historical tools (`lmgg`, `fmgg`, `tjgg`, `aglg`) and the
//! human-readable spelling (`ggml`, `ggmf`, `ggjt`, `ggla`) are recognized.
//!
//! Layout (all little-endian):
//! - magic (4 bytes); original `lmgg` files have no version field, other
//!   formats carry a `u32` version after the magic;
//! - 7 x `u32` hyperparameters: `n_vocab`, `n_embd`, `n_mult`, `n_head`,
//!   `n_layer`, `n_rot`, `ftype`;
//! - vocabulary: for `GGML` v1 `n_vocab` entries of `len: u32` + bytes; other
//!   formats add a `score: f32` per entry;
//! - tensors until EOF: `n_dims: u32` (1..=4), `name_len: u32`,
//!   `dtype: u32` (GGML type id), `dims: [u32; n_dims]`, name bytes, optional
//!   padding to a 32-byte absolute offset (GGJT/GGLA), then the tensor
//!   payload of `tensor_byte_len(dtype, numel)` bytes.

use std::collections::HashSet;
use std::path::Path;

use loki_gguf::{tensor_byte_len, Backing, GgmlType, GgufError};

use crate::error::{io_at, FormatError};

pub const MAX_VOCAB_ENTRIES: u32 = 2_000_000;
pub const MAX_TENSORS: usize = 100_000;
pub const MAX_TOKEN_LEN: u32 = 4096;
pub const MAX_NAME_LEN: u32 = 4096;
pub const MAX_DIMS: usize = 4;
/// Upper bound on a single tensor's element count (2^40).
pub const MAX_NUMEL: u64 = 1 << 40;

fn cerr(detail: impl Into<String>) -> FormatError {
    FormatError::Container {
        detail: format!("legacy GGML: {}", detail.into()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlFormat {
    Ggml,
    Ggmf,
    Ggjt,
    Ggla,
}

impl GgmlFormat {
    pub fn name(self) -> &'static str {
        match self {
            GgmlFormat::Ggml => "ggml",
            GgmlFormat::Ggmf => "ggmf",
            GgmlFormat::Ggjt => "ggjt",
            GgmlFormat::Ggla => "ggla",
        }
    }

    fn has_scores(self) -> bool {
        !matches!(self, GgmlFormat::Ggml)
    }

    fn has_padding(self) -> bool {
        matches!(self, GgmlFormat::Ggjt | GgmlFormat::Ggla)
    }
}

/// Name for legacy GGML `ftype` ids (0..=18; ids 5 and 6 were never assigned).
pub fn ftype_name(ftype: u32) -> Option<&'static str> {
    Some(match ftype {
        0 => "all_f32",
        1 => "mostly_f16",
        2 => "mostly_q4_0",
        3 => "mostly_q4_1",
        4 => "mostly_q4_1_some_f16",
        7 => "mostly_q8_0",
        8 => "mostly_q5_0",
        9 => "mostly_q5_1",
        10 => "mostly_q2_k",
        11 => "mostly_q3_k_s",
        12 => "mostly_q3_k_m",
        13 => "mostly_q3_k_l",
        14 => "mostly_q4_k_s",
        15 => "mostly_q4_k_m",
        16 => "mostly_q5_k_s",
        17 => "mostly_q5_k_m",
        18 => "mostly_q6_k",
        _ => return None,
    })
}

#[derive(Debug, Clone)]
pub struct GgmlTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub numel: u64,
    /// Absolute file offset of the tensor payload.
    pub offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone)]
pub struct GgmlHeader {
    pub format: GgmlFormat,
    pub version: u32,
    pub file_len: u64,
    pub n_vocab: u32,
    pub n_embd: u32,
    pub n_mult: u32,
    pub n_head: u32,
    pub n_layer: u32,
    pub n_rot: u32,
    pub n_ff: u32,
    pub ftype: u32,
    pub ftype_name: &'static str,
    pub vocab_has_scores: bool,
    pub tensors: Vec<GgmlTensor>,
}

impl GgmlHeader {
    /// Human-readable container label, e.g. `ggjt v3`.
    pub fn format_label(&self) -> String {
        format!("{} v{}", self.format.name(), self.version)
    }

    /// Hint shown for this inspect-only format.
    pub fn hint(&self) -> String {
        format!(
            "legacy pre-GGUF checkpoint ({} v{}, ftype {}); convert to GGUF with its original toolchain (inspect-only in this build)",
            self.format.name(),
            self.version,
            self.ftype_name
        )
    }

    pub fn not_loadable_error(&self) -> FormatError {
        FormatError::NotLoadable {
            format: "ggml_legacy".into(),
            reason: format!(
                "legacy pre-GGUF checkpoint ({} v{}, ftype {}); this format is inspect-only",
                self.format.name(),
                self.version,
                self.ftype_name
            ),
            hint: Some("convert to GGUF with its original toolchain".into()),
        }
    }

    /// Parse and validate the legacy header, vocabulary and tensor directory.
    pub fn parse(path: &Path) -> Result<Self, FormatError> {
        let backing = match Backing::open(path) {
            Ok(b) => b,
            Err(GgufError::Io(e)) => return Err(io_at(path, e)),
            Err(GgufError::UnexpectedEof(_)) => return Err(cerr("file is empty or truncated")),
            Err(e) => return Err(cerr(e.to_string())),
        };
        let bytes = backing.as_slice();
        let file_len = backing.len() as u64;
        Self::parse_bytes(bytes, file_len)
    }

    pub fn parse_bytes(bytes: &[u8], file_len: u64) -> Result<Self, FormatError> {
        let len = file_len.min(bytes.len() as u64) as usize;
        if len < 4 {
            return Err(cerr("file is too short for a legacy GGML magic"));
        }
        let magic = &bytes[..4];
        let (format, version, mut off) = match magic {
            b"lmgg" => (GgmlFormat::Ggml, 1u32, 4usize),
            b"ggml" => {
                if len < 8 {
                    return Err(cerr("truncated ggml version field"));
                }
                let v = rd_u32(bytes, 4);
                if v != 1 {
                    return Err(cerr(format!("unsupported ggml version {v} (expected 1)")));
                }
                (GgmlFormat::Ggml, v, 8)
            }
            b"fmgg" | b"ggmf" => {
                if len < 8 {
                    return Err(cerr("truncated ggmf version field"));
                }
                let v = rd_u32(bytes, 4);
                if v != 1 {
                    return Err(cerr(format!("unsupported ggmf version {v} (expected 1)")));
                }
                (GgmlFormat::Ggmf, v, 8)
            }
            b"tjgg" | b"ggjt" => {
                if len < 8 {
                    return Err(cerr("truncated ggjt version field"));
                }
                let v = rd_u32(bytes, 4);
                if !(1..=3).contains(&v) {
                    return Err(cerr(format!("unsupported ggjt version {v} (expected 1-3)")));
                }
                (GgmlFormat::Ggjt, v, 8)
            }
            b"aglg" | b"ggla" => {
                if len < 8 {
                    return Err(cerr("truncated ggla version field"));
                }
                let v = rd_u32(bytes, 4);
                if !(1..=3).contains(&v) {
                    return Err(cerr(format!("unsupported ggla version {v} (expected 1-3)")));
                }
                (GgmlFormat::Ggla, v, 8)
            }
            other => {
                return Err(cerr(format!(
                    "unrecognized magic {:02x?} (expected ggml/ggmf/ggjt/ggla)",
                    other
                )))
            }
        };

        if off + 28 > len {
            return Err(cerr("truncated hyperparameter block"));
        }
        let n_vocab = rd_u32(bytes, off);
        let n_embd = rd_u32(bytes, off + 4);
        let n_mult = rd_u32(bytes, off + 8);
        let n_head = rd_u32(bytes, off + 12);
        let n_layer = rd_u32(bytes, off + 16);
        let n_rot = rd_u32(bytes, off + 20);
        let ftype = rd_u32(bytes, off + 24);
        off += 28;
        if n_vocab == 0 || n_vocab > MAX_VOCAB_ENTRIES {
            return Err(cerr(format!(
                "invalid n_vocab {n_vocab} (supported 1..={MAX_VOCAB_ENTRIES})"
            )));
        }
        if n_embd == 0 || n_embd > (1 << 24) {
            return Err(cerr(format!("invalid n_embd {n_embd}")));
        }
        if n_head == 0 || n_head > (1 << 20) {
            return Err(cerr(format!("invalid n_head {n_head}")));
        }
        if n_layer == 0 || n_layer > 4096 {
            return Err(cerr(format!("invalid n_layer {n_layer}")));
        }
        if n_rot > (1 << 20) {
            return Err(cerr(format!("invalid n_rot {n_rot}")));
        }
        if n_mult > (1 << 20) {
            return Err(cerr(format!("invalid n_mult {n_mult}")));
        }
        let ftype_name = ftype_name(ftype)
            .ok_or_else(|| cerr(format!("unsupported legacy GGML ftype {ftype}")))?;

        // Vocabulary.
        let has_scores = format.has_scores();
        for i in 0..n_vocab {
            if off + 4 > len {
                return Err(cerr(format!("truncated vocabulary entry {i} length")));
            }
            let tlen = rd_u32(bytes, off);
            if tlen > MAX_TOKEN_LEN {
                return Err(cerr(format!(
                    "vocabulary entry {i} length {tlen} exceeds limit {MAX_TOKEN_LEN}"
                )));
            }
            off += 4;
            if off + tlen as usize > len {
                return Err(cerr(format!("truncated vocabulary entry {i} bytes")));
            }
            off += tlen as usize;
            if has_scores {
                if off + 4 > len {
                    return Err(cerr(format!("truncated vocabulary entry {i} score")));
                }
                off += 4;
            }
        }

        // Tensor directory.
        let mut tensors = Vec::new();
        let mut seen = HashSet::new();
        let mut n_ff = 0u32;
        while off < len {
            if tensors.len() >= MAX_TENSORS {
                return Err(FormatError::Limits {
                    what: "legacy GGML tensor count".into(),
                    limit: MAX_TENSORS as u64,
                });
            }
            let header_off = off;
            if off + 12 > len {
                return Err(cerr(format!(
                    "truncated tensor header at byte {header_off}"
                )));
            }
            let n_dims = rd_u32(bytes, off);
            let name_len = rd_u32(bytes, off + 4);
            let dtype_id = rd_u32(bytes, off + 8);
            if n_dims == 0 || n_dims as usize > MAX_DIMS {
                return Err(cerr(format!(
                    "tensor header at byte {header_off} has invalid dimension count {n_dims} (supported 1..={MAX_DIMS})"
                )));
            }
            if name_len == 0 || name_len > MAX_NAME_LEN {
                return Err(cerr(format!(
                    "tensor header at byte {header_off} has invalid name length {name_len}"
                )));
            }
            let ty = GgmlType::from_u32(dtype_id).map_err(|_| {
                cerr(format!(
                    "tensor header at byte {header_off} has unknown GGML type id {dtype_id}"
                ))
            })?;
            off += 12;
            let n_dims = n_dims as usize;
            if off + n_dims * 4 > len {
                return Err(cerr(format!("truncated tensor dimensions at byte {off}")));
            }
            let mut dims = Vec::with_capacity(n_dims);
            let mut numel: u64 = 1;
            for _ in 0..n_dims {
                let d = rd_u32(bytes, off) as u64;
                off += 4;
                if d == 0 {
                    return Err(cerr(format!(
                        "tensor header at byte {header_off} has a zero dimension"
                    )));
                }
                numel = numel.checked_mul(d).ok_or_else(|| {
                    cerr(format!(
                        "tensor header at byte {header_off} dimension product overflows u64"
                    ))
                })?;
                dims.push(d);
            }
            if numel > MAX_NUMEL {
                return Err(cerr(format!(
                    "tensor header at byte {header_off} element count {numel} exceeds limit {MAX_NUMEL}"
                )));
            }
            if off + name_len as usize > len {
                return Err(cerr(format!("truncated tensor name at byte {off}")));
            }
            let name = std::str::from_utf8(&bytes[off..off + name_len as usize])
                .map_err(|_| cerr(format!("tensor name at byte {off} is not valid UTF-8")))?
                .to_string();
            if !seen.insert(name.clone()) {
                return Err(cerr(format!("duplicate tensor name '{name}'")));
            }
            off += name_len as usize;
            if format.has_padding() {
                let aligned = off
                    .checked_add(31)
                    .map(|v| v & !31usize)
                    .ok_or_else(|| cerr("tensor alignment offset overflow"))?;
                if aligned > len {
                    return Err(cerr(format!(
                        "tensor '{name}' alignment padding extends past end of file"
                    )));
                }
                off = aligned;
            }
            let byte_len = tensor_byte_len(ty, numel)
                .map_err(|e| cerr(format!("tensor '{name}' byte size invalid: {e}")))?;
            let end = off
                .checked_add(usize::try_from(byte_len).map_err(|_| {
                    cerr(format!(
                        "tensor '{name}' byte length does not fit this platform"
                    ))
                })?)
                .ok_or_else(|| cerr(format!("tensor '{name}' data range overflow")))?;
            if end > len {
                return Err(cerr(format!(
                    "tensor '{name}' payload needs {byte_len} bytes at offset {off}, but only {} bytes remain",
                    len - off
                )));
            }
            if name == "layers.0.feed_forward.w1.weight" {
                if let Some(&d) = dims.get(1) {
                    n_ff = u32::try_from(d).unwrap_or(u32::MAX);
                }
            }
            tensors.push(GgmlTensor {
                name,
                dims,
                ty,
                numel,
                offset: off as u64,
                byte_len,
            });
            off = end;
        }
        if tensors.is_empty() {
            return Err(cerr("file contains no tensors"));
        }

        Ok(Self {
            format,
            version,
            file_len: bytes.len() as u64,
            n_vocab,
            n_embd,
            n_mult,
            n_head,
            n_layer,
            n_rot,
            n_ff,
            ftype,
            ftype_name,
            vocab_has_scores: has_scores,
            tensors,
        })
    }
}

fn rd_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}
