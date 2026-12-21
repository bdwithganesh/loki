//! Error type for multi-format model loading, inspection and synthesis.

use std::path::{Path, PathBuf};

use thiserror::Error;

fn hint_suffix(hint: &Option<String>) -> String {
    match hint {
        Some(h) if !h.is_empty() => format!(" ({h})"),
        _ => String::new(),
    }
}

/// Wrap an I/O error with the path that caused it.
pub fn io_at(path: &Path, err: std::io::Error) -> FormatError {
    FormatError::Io(std::io::Error::new(
        err.kind(),
        format!("{}: {err}", path.display()),
    ))
}

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("unsupported format: {detail}{}", hint_suffix(.hint))]
    UnsupportedFormat {
        detail: String,
        hint: Option<String>,
    },
    #[error("model is not loadable ({format}): {reason}{}", hint_suffix(.hint))]
    NotLoadable {
        format: String,
        reason: String,
        hint: Option<String>,
    },
    #[error("unsupported model architecture '{model_type}': {hint}")]
    UnsupportedArchitecture { model_type: String, hint: String },
    #[error("missing config.json in {}", .dir.display())]
    MissingConfig { dir: PathBuf },
    #[error(
        "missing tokenizer files in {}: expected tokenizer.json or tokenizer.model",
        .dir.display()
    )]
    MissingTokenizer { dir: PathBuf },
    #[error("invalid config {}: {detail}", .path.display())]
    InvalidConfig { path: PathBuf, detail: String },
    #[error("invalid tokenizer {}: {detail}", .path.display())]
    InvalidTokenizer { path: PathBuf, detail: String },
    #[error("invalid SafeTensors header {}: {detail}", .path.display())]
    InvalidHeader { path: PathBuf, detail: String },
    #[error("invalid shard index {}: {detail}", .path.display())]
    InvalidIndex { path: PathBuf, detail: String },
    #[error("corrupt tensor '{name}': {detail}")]
    CorruptTensor { name: String, detail: String },
    #[error("tensor '{tensor}' uses unsupported dtype {dtype}")]
    UnsupportedDType { tensor: String, dtype: String },
    #[error("pre-quantized checkpoint cannot be loaded directly: {reason}")]
    PreQuantized { reason: String },
    #[error("shard {}: {detail}", .file.display())]
    Shard { file: PathBuf, detail: String },
    #[error("invalid PyTorch zip archive ({member}): {detail}")]
    Zip { member: String, detail: String },
    #[error("invalid pickle at byte {offset}: {detail}")]
    Pickle { offset: usize, detail: String },
    #[error("invalid container: {detail}")]
    Container { detail: String },
    #[error("output file already exists: {} (pass --force to overwrite)", .path.display())]
    OutputExists { path: PathBuf },
    #[error("unsupported model layout: {detail}")]
    UnsupportedLayout { detail: String },
    #[error("missing required tensor '{0}'")]
    MissingTensor(String),
    #[error(
        "materialization of {needed} bytes exceeds the maximum of {budget} bytes; \
         increase --max-materialize-mib (or LOKI_MAX_MATERIALIZE_MIB) for direct loading, \
         or run `loki convert <src> -o model.gguf` to write a GGUF first"
    )]
    MaterializationRequired { needed: u64, budget: u64 },
    #[error("limit exceeded: {what} (limit {limit})")]
    Limits { what: String, limit: u64 },
    #[error(transparent)]
    Gguf(#[from] loki_gguf::GgufError),
}
