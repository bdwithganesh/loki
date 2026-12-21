//! Model format detection (file magic, extension, Hugging Face directory).

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{io_at, FormatError};
use crate::safetensors::MAX_HEADER_BYTES;

/// Recognized model container formats.
///
/// Direct loading is implemented for GGUF, SafeTensors and PyTorch `.bin`
/// (including Hugging Face directories) and canonical Qwen4-35B-A3B legacy v3
/// containers (`.ninfer`); legacy GGML, ONNX and other legacy v3 architectures
/// are inspect-only. See `docs/MODEL_FORMATS.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    Gguf,
    SafeTensors,
    TorchBin,
    LegacyV3,
    GgmlLegacy,
    Onnx,
    Unknown,
}

impl ModelFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelFormat::Gguf => "gguf",
            ModelFormat::SafeTensors => "safetensors",
            ModelFormat::TorchBin => "torch_bin",
            ModelFormat::LegacyV3 => "legacy_v3",
            ModelFormat::GgmlLegacy => "ggml_legacy",
            ModelFormat::Onnx => "onnx",
            ModelFormat::Unknown => "unknown",
        }
    }

    /// True for formats that are supported by `loki inspect` only.
    pub fn is_inspect_only(self) -> bool {
        matches!(self, ModelFormat::GgmlLegacy | ModelFormat::Onnx)
    }
}

impl fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of [`detect_format`]. `entry` is the file path for standalone files,
/// or the directory path for Hugging Face model directories (`is_dir = true`).
#[derive(Debug, Clone)]
pub struct Detection {
    pub format: ModelFormat,
    pub entry: PathBuf,
    pub is_dir: bool,
    pub notes: Vec<String>,
}

/// Detect a model container format without loading weights.
pub fn detect_format(path: &Path) -> Result<Detection, FormatError> {
    let metadata = std::fs::metadata(path).map_err(|e| io_at(path, e))?;
    if metadata.is_dir() {
        return detect_dir(path);
    }
    detect_file(path, metadata.len())
}

fn detect_dir(dir: &Path) -> Result<Detection, FormatError> {
    let mut notes = Vec::new();
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        notes.push("indexed SafeTensors shards".to_string());
        return Ok(Detection {
            format: ModelFormat::SafeTensors,
            entry: dir.to_path_buf(),
            is_dir: true,
            notes,
        });
    }
    if dir.join("model.safetensors").is_file() {
        notes.push("single model.safetensors".to_string());
        return Ok(Detection {
            format: ModelFormat::SafeTensors,
            entry: dir.to_path_buf(),
            is_dir: true,
            notes,
        });
    }
    let mut safetensors = Vec::new();
    let mut torch_bins = Vec::new();
    let mut has_index_bin = false;
    for entry in std::fs::read_dir(dir).map_err(|e| io_at(dir, e))? {
        let entry = entry.map_err(|e| io_at(dir, e))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".safetensors") {
            safetensors.push(name.to_string());
        } else if lower == "pytorch_model.bin.index.json" {
            has_index_bin = true;
        } else if lower.ends_with(".bin") || lower.ends_with(".pt") || lower.ends_with(".pth") {
            torch_bins.push(name.to_string());
        }
    }
    safetensors.sort();
    torch_bins.sort();
    if safetensors.len() == 1 {
        notes.push(format!("single shard {}", safetensors[0]));
        return Ok(Detection {
            format: ModelFormat::SafeTensors,
            entry: dir.to_path_buf(),
            is_dir: true,
            notes,
        });
    }
    if safetensors.len() > 1 {
        return Err(FormatError::UnsupportedFormat {
            detail: format!(
                "multiple SafeTensors files in {} without model.safetensors or model.safetensors.index.json: {}",
                dir.display(),
                safetensors.join(", ")
            ),
            hint: Some(
                "add a model.safetensors.index.json or name the weights model.safetensors".into(),
            ),
        });
    }
    if has_index_bin || !torch_bins.is_empty() {
        if has_index_bin {
            notes.push("indexed PyTorch .bin shards".to_string());
        } else if torch_bins.iter().any(|n| n == "pytorch_model.bin") {
            notes.push("pytorch_model.bin".to_string());
        } else {
            notes.push(format!("PyTorch weight files: {}", torch_bins.join(", ")));
        }
        return Ok(Detection {
            format: ModelFormat::TorchBin,
            entry: dir.to_path_buf(),
            is_dir: true,
            notes,
        });
    }
    // Split GGUF shard directories: standard `<prefix>-NNNNN-of-MMMMM.gguf`
    // names at the top level. Companion files (for example mmproj-*.gguf),
    // download caches and `*.incomplete` files are ignored.
    if let Some(note) = split_gguf_dir_note(dir) {
        notes.push(note);
        return Ok(Detection {
            format: ModelFormat::Gguf,
            entry: dir.to_path_buf(),
            is_dir: true,
            notes,
        });
    }
    if dir.join("config.json").is_file() {
        return Err(FormatError::UnsupportedFormat {
            detail: format!(
                "{} has config.json but no supported weights (expected model.safetensors(.index.json), pytorch_model.bin(.index.json), or a single *.safetensors / *.bin / *.pt / *.pth file)",
                dir.display()
            ),
            hint: Some(
                "SafeTensors and PyTorch .bin checkpoints are loadable; legacy v3 containers, old GGML and ONNX are detected separately"
                    .into(),
            ),
        });
    }
    Err(FormatError::MissingConfig {
        dir: dir.to_path_buf(),
    })
}

/// Describe a directory containing split GGUF shards, or `None` when no
/// top-level file follows the split naming convention.
fn split_gguf_dir_note(dir: &Path) -> Option<String> {
    let mut sets: std::collections::BTreeMap<(String, u32), std::collections::BTreeSet<u32>> =
        std::collections::BTreeMap::new();
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(parsed) = loki_gguf::parse_split_file_name(name) else {
            continue;
        };
        sets.entry((parsed.prefix, parsed.total))
            .or_default()
            .insert(parsed.index);
    }
    if sets.is_empty() {
        return None;
    }
    if sets.len() == 1 {
        let ((prefix, total), present) = sets.iter().next().unwrap();
        let present = present.len();
        Some(format!(
            "split GGUF shards: {prefix}-NNNNN-of-{total:05}.gguf ({present} of {total} shards present)"
        ))
    } else {
        Some(format!("split GGUF shard sets: {} sets", sets.len()))
    }
}

fn read_magic(path: &Path, buf: &mut [u8]) -> Result<usize, FormatError> {
    let mut file = File::open(path).map_err(|e| io_at(path, e))?;
    let mut read = 0usize;
    while read < buf.len() {
        match file.read(&mut buf[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(io_at(path, e)),
        }
    }
    Ok(read)
}

fn detect_file(path: &Path, file_len: u64) -> Result<Detection, FormatError> {
    let mut notes = Vec::new();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();

    // A `GGUF` magic always wins over the extension (a GGUF file may be named
    // `.bin`), while explicit `.gguf` files always take the existing GGUF path
    // so malformed-GGUF errors stay identical.
    let mut head = [0u8; 16];
    let n = read_magic(path, &mut head)?;
    let has_gguf_magic = n >= 4 && &head[..4] == b"GGUF";
    if ext == "gguf" || has_gguf_magic {
        return Ok(Detection {
            format: ModelFormat::Gguf,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    // Magic markers for legacy containers win over ambiguous extensions (e.g.
    // old GGML `.bin` files or a legacy v3 container named `.dat`). Historical
    // tools wrote the legacy GGML magic in reversed byte order (`lmgg`, `fmgg`,
    // `tjgg`, `aglg`); both orientations are recognized.
    if n >= 4
        && matches!(
            &head[..4],
            b"ggml" | b"ggjt" | b"ggmf" | b"ggla" | b"lmgg" | b"tjgg" | b"fmgg" | b"aglg"
        )
    {
        notes.push("legacy GGML checkpoint (inspect-only)".into());
        return Ok(Detection {
            format: ModelFormat::GgmlLegacy,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    if n >= 8 && &head[..8] == b"NINFER\0\x03" {
        notes.push(
            "legacy v3 container (.ninfer): Qwen4-35B-A3B containers load directly; other architectures are inspect-only"
                .into(),
        );
        return Ok(Detection {
            format: ModelFormat::LegacyV3,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    // Recognized non-loadable containers with distinctive magic.
    if n >= 8 && &head[..8] == b"\x89HDF\r\n\x1a\n" {
        notes.push(
            "unrecognized non-loadable model container (HDF5); inspect reports file metadata only"
                .into(),
        );
        return Ok(Detection {
            format: ModelFormat::Unknown,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    if n >= 8 && &head[4..8] == b"TFL3" {
        notes.push("unrecognized non-loadable model container (TFLite); inspect reports file metadata only".into());
        return Ok(Detection {
            format: ModelFormat::Unknown,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    if ext == "safetensors" {
        return Ok(Detection {
            format: ModelFormat::SafeTensors,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    if ext == "ninfer" {
        notes.push(
            "legacy v3 container (.ninfer): Qwen4-35B-A3B containers load directly; other architectures are inspect-only"
                .to_string(),
        );
        return Ok(Detection {
            format: ModelFormat::LegacyV3,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    if ext == "onnx" {
        notes.push("ONNX model (inspect-only)".to_string());
        return Ok(Detection {
            format: ModelFormat::Onnx,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    if ext == "ggml" {
        notes.push("legacy GGML checkpoint (inspect-only)".to_string());
        return Ok(Detection {
            format: ModelFormat::GgmlLegacy,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    if matches!(
        ext.as_str(),
        "tflite" | "pb" | "h5" | "hdf5" | "npz" | "msgpack" | "paddle" | "pdparams" | "ptl"
    ) {
        notes.push(format!(
            "unrecognized non-loadable model container (*.{ext}); inspect reports file metadata only"
        ));
        return Ok(Detection {
            format: ModelFormat::Unknown,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    if matches!(ext.as_str(), "bin" | "pt" | "pth") {
        if n >= 4 && &head[..4] == b"PK\x03\x04" {
            notes.push("PyTorch zip archive (torch.save state_dict)".into());
        } else {
            notes.push(
                "non-zip PyTorch file (legacy pickle checkpoints must be re-saved with torch>=1.6 zip serialization)"
                    .into(),
            );
        }
        return Ok(Detection {
            format: ModelFormat::TorchBin,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }

    // Sniff magic bytes for files without a recognizable extension.
    if n >= 4 {
        let magic = &head[..4];
        if magic == b"PK\x03\x04" {
            notes.push("PyTorch zip archive (torch.save state_dict)".into());
            return Ok(Detection {
                format: ModelFormat::TorchBin,
                entry: path.to_path_buf(),
                is_dir: false,
                notes,
            });
        }
        if &head[..8] == b"NINFER\0\x03" {
            notes.push(
                "legacy v3 container (.ninfer): Qwen4-35B-A3B containers load directly; other architectures are inspect-only"
                    .into(),
            );
            return Ok(Detection {
                format: ModelFormat::LegacyV3,
                entry: path.to_path_buf(),
                is_dir: false,
                notes,
            });
        }
        if matches!(
            magic,
            b"ggml" | b"ggjt" | b"ggmf" | b"ggla" | b"lmgg" | b"tjgg" | b"fmgg" | b"aglg"
        ) {
            notes.push("legacy GGML checkpoint (inspect-only)".into());
            return Ok(Detection {
                format: ModelFormat::GgmlLegacy,
                entry: path.to_path_buf(),
                is_dir: false,
                notes,
            });
        }
    }
    if looks_like_safetensors(path, file_len) {
        return Ok(Detection {
            format: ModelFormat::SafeTensors,
            entry: path.to_path_buf(),
            is_dir: false,
            notes,
        });
    }
    Ok(Detection {
        format: ModelFormat::Unknown,
        entry: path.to_path_buf(),
        is_dir: false,
        notes,
    })
}

fn looks_like_safetensors(path: &Path, file_len: u64) -> bool {
    if file_len < 10 {
        return false;
    }
    let mut head = [0u8; 9];
    match read_magic(path, &mut head) {
        Ok(9) => {
            let n = u64::from_le_bytes([
                head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
            ]);
            n >= 2
                && n <= MAX_HEADER_BYTES
                && 8u64.checked_add(n).is_some_and(|end| end <= file_len)
                && head[8] == b'{'
        }
        _ => false,
    }
}
