//! Common read interface for Hugging Face weight containers.
//!
//! SafeTensors files/directories and PyTorch zip `.bin` files/directories both
//! expose a flat list of named tensors whose bytes live in one of a set of
//! mmap/owned backing buffers. Hugging Face config, tokenizer and tensor-name
//! synthesis is written against [`HfWeights`] so both containers share the
//! exact same mapping and virtual GGUF synthesis path.

use std::path::Path;

use loki_gguf::Backing;

use crate::error::FormatError;
use crate::safetensors::{SafeTensorInfo, SafeTensorsModel};
use crate::torch_bin::TorchBinModel;
use crate::ModelFormat;

/// File-level shard summary used by `loki inspect`.
#[derive(Debug, Clone, Copy)]
pub struct WeightShardRef<'a> {
    pub path: &'a Path,
    pub file_len: u64,
    pub tensor_bytes: u64,
    pub tensors: usize,
}

/// Read-only view of a Hugging Face weight container.
///
/// `tensors()` yields `(buffer_index, info)` pairs. `info.data_offsets` for
/// SafeTensors tensors are relative to the shard data section and resolved by
/// `abs_range`; for PyTorch `.bin` tensors they are already absolute ranges in
/// the backing buffer `buffer_index` (the mmap of a shard or an owned buffer
/// holding a deflated member or gathered non-contiguous view).
pub trait HfWeights {
    fn format(&self) -> ModelFormat;
    fn dir(&self) -> &Path;
    fn tensor_count(&self) -> usize;
    fn tensors(&self) -> Vec<(usize, &SafeTensorInfo)>;
    fn abs_range(&self, buffer: usize, info: &SafeTensorInfo) -> Result<(u64, u64), FormatError>;
    fn shards(&self) -> Vec<WeightShardRef<'_>>;
    fn index_path(&self) -> Option<&Path>;
    fn warnings(&self) -> &[String];
    /// Bytes already materialized while opening the container (for example
    /// decompressed PyTorch deflated storage and gathered non-contiguous
    /// tensor views). For metadata-only views this reports the bytes that
    /// loading would need to materialize.
    fn extra_materialized_bytes(&self) -> u64;
    /// True for metadata-only inspection views that hold no payload buffers.
    fn is_metadata_only(&self) -> bool {
        false
    }
    /// Consume the model and return `(backings, source_file_bytes, warnings,
    /// extra_materialized_bytes)`.
    fn into_backings(self: Box<Self>) -> (Vec<Backing>, u64, Vec<String>, u64);
}

impl HfWeights for SafeTensorsModel {
    fn format(&self) -> ModelFormat {
        ModelFormat::SafeTensors
    }

    fn dir(&self) -> &Path {
        SafeTensorsModel::dir(self)
    }

    fn tensor_count(&self) -> usize {
        SafeTensorsModel::tensor_count(self)
    }

    fn tensors(&self) -> Vec<(usize, &SafeTensorInfo)> {
        SafeTensorsModel::tensors(self).collect()
    }

    fn abs_range(&self, buffer: usize, info: &SafeTensorInfo) -> Result<(u64, u64), FormatError> {
        let shard = self
            .shards()
            .get(buffer)
            .ok_or_else(|| FormatError::Shard {
                file: self.dir().to_path_buf(),
                detail: format!("internal shard index {buffer} out of range"),
            })?;
        shard.abs_range(info)
    }

    fn shards(&self) -> Vec<WeightShardRef<'_>> {
        self.shards()
            .iter()
            .map(|s| WeightShardRef {
                path: s.path(),
                file_len: s.file_len(),
                tensor_bytes: s.data_len(),
                tensors: s.tensors().len(),
            })
            .collect()
    }

    fn index_path(&self) -> Option<&Path> {
        SafeTensorsModel::index_path(self)
    }

    fn warnings(&self) -> &[String] {
        SafeTensorsModel::warnings(self)
    }

    fn extra_materialized_bytes(&self) -> u64 {
        0
    }

    fn into_backings(self: Box<Self>) -> (Vec<Backing>, u64, Vec<String>, u64) {
        let (backings, source_bytes, warnings) = (*self).into_backings();
        (backings, source_bytes, warnings, 0)
    }
}

/// Detect and open a SafeTensors or PyTorch `.bin` checkpoint (file or
/// Hugging Face directory) for loading/conversion. `max_materialize_bytes`
/// bounds PyTorch deflated-storage decompression and non-contiguous gathers
/// before each allocation; SafeTensors opens zero-copy (its planned gathers
/// are budgeted later during synthesis). Returns the detected format, whether
/// the input was a directory, and the weight view.
pub fn open_hf_weights(
    path: &Path,
    max_materialize_bytes: u64,
) -> Result<(ModelFormat, bool, Box<dyn HfWeights>), FormatError> {
    let detection = crate::detect::detect_format(path)?;
    let model: Box<dyn HfWeights> = match detection.format {
        ModelFormat::SafeTensors => Box::new(SafeTensorsModel::open(&detection.entry)?),
        ModelFormat::TorchBin => Box::new(TorchBinModel::open_with_budget(
            &detection.entry,
            max_materialize_bytes,
        )?),
        other => {
            return Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "format '{}' has no Hugging Face weight reader",
                    other.as_str()
                ),
                hint: Some(
                    "supported weight containers: SafeTensors and PyTorch zip .bin checkpoints"
                        .into(),
                ),
            })
        }
    };
    Ok((detection.format, detection.is_dir, model))
}

/// Open a SafeTensors or PyTorch `.bin` checkpoint for `loki inspect`:
/// SafeTensors is header/mmap-only; PyTorch uses the metadata-only view (ZIP
/// headers + pickle metadata, no storage decompression or tensor gathers).
pub fn open_hf_weights_metadata(
    path: &Path,
) -> Result<(ModelFormat, bool, Box<dyn HfWeights>), FormatError> {
    let detection = crate::detect::detect_format(path)?;
    let model: Box<dyn HfWeights> = match detection.format {
        ModelFormat::SafeTensors => Box::new(SafeTensorsModel::open(&detection.entry)?),
        ModelFormat::TorchBin => Box::new(TorchBinModel::open_metadata(&detection.entry)?),
        other => {
            return Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "format '{}' has no Hugging Face weight reader",
                    other.as_str()
                ),
                hint: Some(
                    "supported weight containers: SafeTensors and PyTorch zip .bin checkpoints"
                        .into(),
                ),
            })
        }
    };
    Ok((detection.format, detection.is_dir, model))
}
