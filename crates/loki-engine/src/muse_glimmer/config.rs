//! Metadata and tensor-layout validation for the Muse-Glimmer
//! (`muse-glimmer`) dense text checkpoint geometry.

use std::collections::{BTreeMap, BTreeSet};

use loki_gguf::{GgmlType, GgufFile, TensorInfo, Value};
use serde::{Deserialize, Serialize};

use crate::config::{ModelConfig, RopeScaling};
use crate::EngineError;

pub const ARCH: &str = "muse-glimmer";
/// Epsilon used between the attention / FFN sublayer output and the residual.
pub const POST_NORM_EPS: f32 = 1e-8;
/// Default chat turn-end token id (`<|eot|>`) added to the stop ids.
pub const DEFAULT_EOT_TOKEN_ID: u32 = 200_008;
/// Positions that sliding layers keep beyond their window, at least and at most: they can
/// go back by that many tokens, or store as many of a prompt at once.
const RING_MARGIN: [usize; 2] = [64, 256];

/// Conservative geometry ceilings applied before any tensor inventory or
/// state allocation is built from checkpoint metadata.
pub const MAX_LAYERS: usize = 512;
pub const MAX_HIDDEN: usize = 1 << 20;
pub const MAX_INTERMEDIATE: usize = 1 << 24;
pub const MAX_HEADS: usize = 4096;
pub const MAX_HEAD_DIM: usize = 4096;
pub const MAX_PROJECTION: usize = 1 << 24;
pub const MAX_VOCAB: usize = 1 << 24;
pub const MAX_CONTEXT: usize = 1 << 24;

/// Metadata keys required for the implemented checkpoint layout (architecture
/// keys, `general.architecture` / `general.type`, and the tokenizer keys the
/// runner relies on).
const REQUIRED_METADATA_KEYS: &[&str] = &[
    "general.architecture",
    "general.type",
    "muse-glimmer.block_count",
    "muse-glimmer.context_length",
    "muse-glimmer.embedding_length",
    "muse-glimmer.feed_forward_length",
    "muse-glimmer.attention.head_count",
    "muse-glimmer.attention.head_count_kv",
    "muse-glimmer.attention.key_length",
    "muse-glimmer.attention.value_length",
    "muse-glimmer.attention.layer_norm_rms_epsilon",
    "muse-glimmer.attention.sliding_window",
    "muse-glimmer.attention.sliding_window_pattern",
    "muse-glimmer.rope.freq_base",
    "muse-glimmer.final_logit_softcapping",
    "muse-glimmer.logit_scale",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
];

fn invalid(key: &str, reason: impl Into<String>) -> EngineError {
    EngineError::InvalidMetadata {
        key: key.to_string(),
        reason: reason.into(),
    }
}

fn unsupported(msg: impl Into<String>) -> EngineError {
    EngineError::UnsupportedFeature(msg.into())
}

fn req_key<'a>(gguf: &'a GgufFile, key: &str) -> Result<&'a Value, EngineError> {
    gguf.get(key)
        .ok_or_else(|| EngineError::MissingMetadata(key.to_string()))
}

fn req_usize(gguf: &GgufFile, key: &str) -> Result<usize, EngineError> {
    let value = req_key(gguf, key)?
        .as_u64()
        .ok_or_else(|| invalid(key, "expected a non-negative integer"))?;
    usize::try_from(value).map_err(|_| invalid(key, "value does not fit in usize"))
}

fn req_positive_usize(gguf: &GgufFile, key: &str) -> Result<usize, EngineError> {
    let value = req_usize(gguf, key)?;
    if value == 0 {
        return Err(invalid(key, "must be positive"));
    }
    Ok(value)
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32, EngineError> {
    req_key(gguf, key)?
        .as_f32()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(key, "expected a finite number"))
}

fn req_bool_array(gguf: &GgufFile, key: &str) -> Result<Vec<bool>, EngineError> {
    let arr = req_key(gguf, key)?
        .as_array()
        .ok_or_else(|| invalid(key, "expected a boolean array"))?;
    arr.iter()
        .map(|v| {
            v.as_bool()
                .ok_or_else(|| invalid(key, "expected a boolean array"))
        })
        .collect()
}

fn req_string_array<'a>(gguf: &'a GgufFile, key: &str) -> Result<&'a [Value], EngineError> {
    let arr = req_key(gguf, key)?
        .as_array()
        .ok_or_else(|| invalid(key, "expected a string array"))?;
    for value in arr {
        if value.as_str().is_none() {
            return Err(invalid(key, "expected a string array"));
        }
    }
    Ok(arr)
}

/// Parse an optional token id stored either as one integer or an integer list
/// (the first entry is used).
fn opt_token_id(gguf: &GgufFile, key: &str) -> Result<Option<u32>, EngineError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    let raw = match value {
        Value::Array { values, .. } => values.first().ok_or_else(|| {
            invalid(
                key,
                "expected a token id integer or a non-empty integer array",
            )
        })?,
        other => other,
    };
    let id = raw
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| invalid(key, "expected an unsigned 32-bit token id"))?;
    Ok(Some(id))
}

/// One parsed and validated `muse-glimmer` model configuration.
#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    pub name: String,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub context_length: usize,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub sliding_window: usize,
    /// One flag per layer: `true` = sliding-window attention with RoPE,
    /// `false` = full causal attention without positional encoding (NoPE).
    pub sliding: Vec<bool>,
    pub logit_scale: Option<f32>,
    pub final_logit_softcap: Option<f32>,
    pub eos_token_id: Option<u32>,
    pub eot_token_id: Option<u32>,
    pub file_type: Option<u32>,
    /// Optional virtual-view layout marker: Q/K projection rows in the
    /// checkpoint are stored in HF split-half `rotate_half` order, so the
    /// engine interleaves the projection outputs before Q/K norm + RoPE.
    /// Converted canonical GGUF files leave this false (rows already
    /// interleaved in the file).
    pub source_rotary_split_half: bool,
}

/// Optional metadata accepted by the loader alongside the required keys.
const OPTIONAL_METADATA_KEYS: &[&str] = &["muse-glimmer.source_rotary_split_half"];

/// Whether the Q/K rows still have the split-half order of the Hugging Face
/// checkpoint they are read from.
pub(crate) fn source_rotary_split_half(gguf: &GgufFile) -> Result<bool, EngineError> {
    let key = "muse-glimmer.source_rotary_split_half";
    gguf.get(key).map_or(Ok(false), |value| {
        value
            .as_bool()
            .ok_or_else(|| invalid(key, "expected a boolean"))
    })
}

/// Reported GPU/hybrid memory layout of the Muse-Glimmer wgpu runner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuseGlimmerGpuSummary {
    /// `"gpu"` (all layers + head on GPU) or `"hybrid"` (GPU prefix + CPU tail).
    pub backend: String,
    pub adapter: String,
    pub api: String,
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    pub slots: usize,
    /// Bytes of GPU-resident weights (embedding, GPU-prefix layers, and the
    /// untied output head only for full-GPU runs).
    pub dense_weight_bytes: u64,
    /// Per-slot GPU KV bytes (f32 full rows + bounded sliding rings for the
    /// GPU-owned layers).
    pub kv_bytes_gpu: usize,
    /// Total GPU KV bytes across all slots (`kv_bytes_gpu * slots`).
    pub kv_bytes_gpu_total: usize,
    /// Per-slot CPU-tail KV bytes for hybrid runs (0 for full GPU).
    pub kv_bytes_cpu: usize,
    /// Per-slot total KV bytes (`kv_bytes_gpu + kv_bytes_cpu`), matching the
    /// CPU runner formula and `Engine::kv_cache_bytes_at`.
    pub kv_bytes_total_per_slot: usize,
    /// Per-slot GPU scratch (activations, attention scores, uniform arena,
    /// readback buffers).
    pub scratch_vram_bytes_per_slot: u64,
    /// Aux f32 table bytes on the GPU (norms + RoPE inverse frequencies).
    pub aux_bytes: u64,
    pub configured_capacity: usize,
    pub vram_budget_mib: u64,
    pub embedding_on_gpu: bool,
    pub output_head_on_gpu: bool,
    pub gpu_ops: Vec<String>,
    pub cpu_ops: Vec<String>,
}

/// Condensed architecture summary included in engine model info.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuseGlimmerSummary {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub layers: usize,
    pub sliding_layers: usize,
    pub full_attention_layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub sliding_window: usize,
    pub context_length: usize,
    /// GPU/hybrid layout when the wgpu backend is active (absent on CPU).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<MuseGlimmerGpuSummary>,
}

/// Expected storage rule for one tensor.
#[derive(Debug, Clone, Copy)]
enum TypeRule {
    /// Direct RMSNorm gain vectors must be stored as f32.
    NormF32,
    /// Matrix weights may use any supported floating/quantized storage type.
    Matrix,
}

fn matrix_type_supported(ty: GgmlType) -> bool {
    ty.is_supported()
        && !matches!(
            ty,
            GgmlType::I8 | GgmlType::I16 | GgmlType::I32 | GgmlType::I64 | GgmlType::F64
        )
}

/// Verify one tensor's full byte range lies inside the file using checked
/// arithmetic; errors name the tensor and the needed/available byte counts.
fn validate_tensor_range(
    name: &str,
    data_offset: u64,
    tensor_offset: u64,
    byte_len: u64,
    file_len: u64,
) -> Result<(), EngineError> {
    let key = format!("tensor '{name}'");
    let start = data_offset
        .checked_add(tensor_offset)
        .ok_or_else(|| invalid(&key, "tensor offset overflow"))?;
    let end = start
        .checked_add(byte_len)
        .ok_or_else(|| invalid(&key, "tensor byte range overflow"))?;
    if end > file_len {
        let available = file_len.saturating_sub(start);
        return Err(invalid(
            &key,
            format!(
                "truncated tensor data: needs {byte_len} bytes at file offset {start} (ends at {end}), only {available} bytes available in the {file_len}-byte file"
            ),
        ));
    }
    Ok(())
}

fn validate_tensor_in_file(gguf: &GgufFile, info: &TensorInfo) -> Result<(), EngineError> {
    validate_tensor_range(
        &info.name,
        gguf.data_offset() as u64,
        info.offset,
        info.byte_len,
        gguf.file_len(),
    )
}

fn dims_string(dims: &[u64]) -> String {
    dims.iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x")
}

/// Compare tensor dimensions ignoring trailing singleton (`1`) padding, as
/// GGUF checkpoint writers commonly store 2-D matrices as `[ne0, ne1, 1, 1]`
/// and 1-D norms as `[ne0, 1, 1, 1]`.
fn dims_equal_ignoring_trailing_ones(actual: &[u64], expected: &[u64]) -> bool {
    let max = actual.len().max(expected.len());
    (0..max).all(|i| actual.get(i).copied().unwrap_or(1) == expected.get(i).copied().unwrap_or(1))
}

/// Trim trailing singleton dimensions for deriving matrix extents.
fn trimmed_dims(dims: &[u64]) -> &[u64] {
    let mut end = dims.len();
    while end > 1 && dims[end - 1] == 1 {
        end -= 1;
    }
    &dims[..end]
}

impl MuseGlimmerConfig {
    /// Parse and strictly validate the model metadata.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        let arch = gguf
            .architecture()
            .ok_or_else(|| EngineError::MissingMetadata("general.architecture".into()))?;
        if arch != ARCH {
            return Err(unsupported(format!(
                "architecture '{arch}' is not the implemented '{ARCH}' geometry"
            )));
        }

        for key in REQUIRED_METADATA_KEYS {
            if !gguf.metadata().contains_key(*key) {
                return Err(EngineError::MissingMetadata((*key).to_string()));
            }
        }
        for key in gguf.metadata().keys() {
            if key.starts_with("muse-glimmer.")
                && !REQUIRED_METADATA_KEYS.contains(&key.as_str())
                && !OPTIONAL_METADATA_KEYS.contains(&key.as_str())
            {
                return Err(unsupported(format!(
                    "unknown metadata key '{key}': refusing an unrecognized architecture key that may affect geometry or semantics"
                )));
            }
        }
        let source_rotary_split_half = source_rotary_split_half(gguf)?;

        if gguf.get_str("general.type") != Some("model") {
            return Err(invalid("general.type", "expected \"model\""));
        }
        let name = match gguf.get("general.name") {
            Some(value) => value
                .as_str()
                .ok_or_else(|| invalid("general.name", "expected a string"))?
                .to_string(),
            None => ARCH.to_string(),
        };
        let file_type = match gguf.get("general.file_type") {
            Some(value) => Some(
                value
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| {
                        invalid("general.file_type", "expected an unsigned 32-bit integer")
                    })?,
            ),
            None => None,
        };
        if let Some(value) = gguf.get("general.quantization_version") {
            let qv = value
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| {
                    invalid(
                        "general.quantization_version",
                        "expected an unsigned 32-bit integer",
                    )
                })?;
            if qv != 2 {
                return Err(unsupported(format!(
                    "general.quantization_version = {qv}; only 2 is supported"
                )));
            }
        }

        let n_layer = req_positive_usize(gguf, "muse-glimmer.block_count")?;
        let n_embd = req_positive_usize(gguf, "muse-glimmer.embedding_length")?;
        let n_ff = req_positive_usize(gguf, "muse-glimmer.feed_forward_length")?;
        let context_length = req_positive_usize(gguf, "muse-glimmer.context_length")?;
        let n_head = req_positive_usize(gguf, "muse-glimmer.attention.head_count")?;
        let n_head_kv = req_positive_usize(gguf, "muse-glimmer.attention.head_count_kv")?;
        let key_length = req_positive_usize(gguf, "muse-glimmer.attention.key_length")?;
        let value_length = req_positive_usize(gguf, "muse-glimmer.attention.value_length")?;
        if key_length != value_length {
            return Err(invalid(
                "muse-glimmer.attention.value_length",
                format!("must equal attention.key_length ({key_length}); found {value_length}"),
            ));
        }
        if n_head % n_head_kv != 0 {
            return Err(invalid(
                "muse-glimmer.attention.head_count",
                format!("head_count ({n_head}) must be divisible by head_count_kv ({n_head_kv})"),
            ));
        }
        if key_length % 2 != 0 {
            return Err(invalid(
                "muse-glimmer.attention.key_length",
                format!("head dimension ({key_length}) must be even for rotary pairs"),
            ));
        }
        let head_dim = key_length;
        let rope_dim = head_dim;

        // Reject out-of-range or overflowing geometry before tokenizer/tensor
        // validation or any inventory/state allocation.
        for (key, value, max) in [
            ("muse-glimmer.block_count", n_layer, MAX_LAYERS),
            ("muse-glimmer.embedding_length", n_embd, MAX_HIDDEN),
            ("muse-glimmer.feed_forward_length", n_ff, MAX_INTERMEDIATE),
            ("muse-glimmer.context_length", context_length, MAX_CONTEXT),
            ("muse-glimmer.attention.head_count", n_head, MAX_HEADS),
            ("muse-glimmer.attention.head_count_kv", n_head_kv, MAX_HEADS),
            ("muse-glimmer.attention.key_length", head_dim, MAX_HEAD_DIM),
        ] {
            if value > max {
                return Err(invalid(
                    key,
                    format!("{value} exceeds the supported maximum {max}"),
                ));
            }
        }
        let q_dim = n_head.checked_mul(head_dim).ok_or_else(|| {
            invalid(
                "muse-glimmer.attention.head_count",
                format!("head_count ({n_head}) * key_length ({head_dim}) overflows usize"),
            )
        })?;
        if q_dim > MAX_PROJECTION {
            return Err(invalid(
                "muse-glimmer.attention.head_count",
                format!("head_count * key_length ({q_dim}) exceeds the supported maximum {MAX_PROJECTION}"),
            ));
        }
        let kv_dim = n_head_kv.checked_mul(head_dim).ok_or_else(|| {
            invalid(
                "muse-glimmer.attention.head_count_kv",
                format!("head_count_kv ({n_head_kv}) * key_length ({head_dim}) overflows usize"),
            )
        })?;
        if kv_dim > MAX_PROJECTION {
            return Err(invalid(
                "muse-glimmer.attention.head_count_kv",
                format!("head_count_kv * key_length ({kv_dim}) exceeds the supported maximum {MAX_PROJECTION}"),
            ));
        }

        let rms_eps = req_f32(gguf, "muse-glimmer.attention.layer_norm_rms_epsilon")?;
        if rms_eps <= 0.0 {
            return Err(invalid(
                "muse-glimmer.attention.layer_norm_rms_epsilon",
                "must be positive",
            ));
        }
        let rope_theta = req_f32(gguf, "muse-glimmer.rope.freq_base")?;
        if rope_theta <= 0.0 {
            return Err(invalid("muse-glimmer.rope.freq_base", "must be positive"));
        }
        let sliding_window = req_usize(gguf, "muse-glimmer.attention.sliding_window")?;

        let sliding = req_bool_array(gguf, "muse-glimmer.attention.sliding_window_pattern")?;
        if sliding.len() != n_layer {
            return Err(invalid(
                "muse-glimmer.attention.sliding_window_pattern",
                format!(
                    "has {} entries; expected block_count ({n_layer})",
                    sliding.len()
                ),
            ));
        }
        if sliding.len() == 52 {
            for (layer, &actual) in sliding.iter().enumerate() {
                let expected = layer % 4 != 3;
                if actual != expected {
                    return Err(invalid(
                        "muse-glimmer.attention.sliding_window_pattern",
                        format!(
                            "layer {layer} is {}; expected {} for the 52-layer schedule (full-attention NoPE at 3, 7, ..., 51)",
                            if actual { "sliding" } else { "full" },
                            if expected { "sliding" } else { "full" }
                        ),
                    ));
                }
            }
        }
        if sliding.iter().any(|&s| s) && sliding_window == 0 {
            return Err(invalid(
                "muse-glimmer.attention.sliding_window",
                "must be positive when any layer uses sliding-window attention",
            ));
        }

        let logit_scale = req_f32(gguf, "muse-glimmer.logit_scale")?;
        if logit_scale <= 0.0 {
            return Err(invalid("muse-glimmer.logit_scale", "must be positive"));
        }
        let final_logit_softcap = req_f32(gguf, "muse-glimmer.final_logit_softcapping")?;
        if final_logit_softcap <= 0.0 {
            return Err(invalid(
                "muse-glimmer.final_logit_softcapping",
                "must be positive",
            ));
        }

        let emb = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::MissingTensor("token_embd.weight".into()))?;
        let emb_dims = trimmed_dims(&emb.dims);
        if emb_dims.len() != 2 || emb_dims[0] != n_embd as u64 || emb_dims[1] == 0 {
            return Err(EngineError::TensorShape {
                name: "token_embd.weight".into(),
                actual: dims_string(&emb.dims),
                expected: format!("{n_embd}x<vocab>"),
            });
        }
        let n_vocab = usize::try_from(emb_dims[1])
            .map_err(|_| invalid("token_embd.weight", "vocab dimension too large"))?;

        // Tokenizer metadata required by the runner. Special ids are optional
        // in the metadata but validated against the vocabulary when present.
        if gguf.get_str("tokenizer.ggml.model") != Some("gpt2") {
            return Err(unsupported(
                "tokenizer.ggml.model: only gpt2 byte-level BPE is supported",
            ));
        }
        if gguf.get_str("tokenizer.ggml.pre") != Some("llama4") {
            return Err(unsupported(
                "tokenizer.ggml.pre: only the llama4 pre-tokenizer is supported",
            ));
        }
        let tokens = req_string_array(gguf, "tokenizer.ggml.tokens")?;
        if tokens.len() != n_vocab {
            return Err(invalid(
                "tokenizer.ggml.tokens",
                format!(
                    "has {} tokens but token_embd.weight has {n_vocab} rows",
                    tokens.len()
                ),
            ));
        }
        let eos_token_id = opt_token_id(gguf, "tokenizer.ggml.eos_token_id")?;
        if let Some(id) = eos_token_id {
            if id as usize >= n_vocab {
                return Err(invalid(
                    "tokenizer.ggml.eos_token_id",
                    format!("id {id} is outside the vocabulary (size {n_vocab})"),
                ));
            }
        }
        let eot_token_id = opt_token_id(gguf, "tokenizer.ggml.eot_token_id")?;
        if let Some(id) = eot_token_id {
            if id as usize >= n_vocab {
                return Err(invalid(
                    "tokenizer.ggml.eot_token_id",
                    format!("id {id} is outside the vocabulary (size {n_vocab})"),
                ));
            }
        }

        let cfg = Self {
            name,
            n_vocab,
            n_embd,
            n_layer,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            context_length,
            rms_eps,
            post_norm_eps: POST_NORM_EPS,
            rope_theta,
            rope_dim,
            sliding_window,
            sliding,
            logit_scale: Some(logit_scale),
            final_logit_softcap: Some(final_logit_softcap),
            eos_token_id,
            eot_token_id,
            file_type,
            source_rotary_split_half,
        };
        cfg.validate_geometry()?;
        Ok(cfg)
    }

    /// Validate dimensions, ceilings and checked projection arithmetic.
    ///
    /// Called by `from_gguf` and again before tensor validation/allocation so
    /// malformed or hand-constructed configs cannot wrap `head_count *
    /// head_dim` or build an unbounded tensor inventory.
    pub fn validate_geometry(&self) -> Result<(), EngineError> {
        let bad = |key: &str, reason: String| EngineError::InvalidMetadata {
            key: key.to_string(),
            reason,
        };
        let check_range = |key: &str, value: usize, max: usize| -> Result<(), EngineError> {
            if value == 0 || value > max {
                return Err(bad(
                    key,
                    format!("{value} is outside the supported range 1..={max}"),
                ));
            }
            Ok(())
        };
        check_range("muse-glimmer.block_count", self.n_layer, MAX_LAYERS)?;
        check_range("muse-glimmer.embedding_length", self.n_embd, MAX_HIDDEN)?;
        check_range(
            "muse-glimmer.feed_forward_length",
            self.n_ff,
            MAX_INTERMEDIATE,
        )?;
        check_range(
            "muse-glimmer.context_length",
            self.context_length,
            MAX_CONTEXT,
        )?;
        check_range("token_embd.weight", self.n_vocab, MAX_VOCAB)?;
        check_range("muse-glimmer.attention.head_count", self.n_head, MAX_HEADS)?;
        check_range(
            "muse-glimmer.attention.head_count_kv",
            self.n_head_kv,
            MAX_HEADS,
        )?;
        check_range(
            "muse-glimmer.attention.key_length",
            self.head_dim,
            MAX_HEAD_DIM,
        )?;
        if self.n_head % self.n_head_kv != 0 {
            return Err(bad(
                "muse-glimmer.attention.head_count",
                format!(
                    "head_count ({}) must be divisible by head_count_kv ({})",
                    self.n_head, self.n_head_kv
                ),
            ));
        }
        let q_dim = self.n_head.checked_mul(self.head_dim).ok_or_else(|| {
            bad(
                "muse-glimmer.attention.head_count",
                format!(
                    "head_count ({}) * key_length ({}) overflows usize",
                    self.n_head, self.head_dim
                ),
            )
        })?;
        if q_dim > MAX_PROJECTION {
            return Err(bad(
                "muse-glimmer.attention.head_count",
                format!(
                    "head_count * key_length ({q_dim}) exceeds supported maximum {MAX_PROJECTION}"
                ),
            ));
        }
        let kv_dim = self.n_head_kv.checked_mul(self.head_dim).ok_or_else(|| {
            bad(
                "muse-glimmer.attention.head_count_kv",
                format!(
                    "head_count_kv ({}) * key_length ({}) overflows usize",
                    self.n_head_kv, self.head_dim
                ),
            )
        })?;
        if kv_dim > MAX_PROJECTION {
            return Err(bad(
                "muse-glimmer.attention.head_count_kv",
                format!("head_count_kv * key_length ({kv_dim}) exceeds supported maximum {MAX_PROJECTION}"),
            ));
        }
        if self.sliding.len() != self.n_layer {
            return Err(bad(
                "muse-glimmer.attention.sliding_window_pattern",
                format!(
                    "has {} entries; expected block_count ({})",
                    self.sliding.len(),
                    self.n_layer
                ),
            ));
        }
        if self.sliding.iter().any(|&s| s) && self.sliding_window == 0 {
            return Err(bad(
                "muse-glimmer.attention.sliding_window",
                "must be positive when any layer uses sliding-window attention".into(),
            ));
        }
        if self.rope_dim == 0 || self.rope_dim % 2 != 0 || self.rope_dim > self.head_dim {
            return Err(bad(
                "muse-glimmer.attention.key_length",
                format!(
                    "rope_dim {} must be even, positive and <= head_dim {}",
                    self.rope_dim, self.head_dim
                ),
            ));
        }
        if !(self.rms_eps > 0.0 && self.rms_eps.is_finite()) {
            return Err(bad(
                "muse-glimmer.attention.layer_norm_rms_epsilon",
                "must be finite and positive".into(),
            ));
        }
        if !(self.rope_theta > 0.0 && self.rope_theta.is_finite()) {
            return Err(bad(
                "muse-glimmer.rope.freq_base",
                "must be finite and positive".into(),
            ));
        }
        if let Some(scale) = self.logit_scale {
            if !(scale > 0.0 && scale.is_finite()) {
                return Err(bad(
                    "muse-glimmer.logit_scale",
                    "must be finite and positive".into(),
                ));
            }
        }
        if let Some(cap) = self.final_logit_softcap {
            if !(cap > 0.0 && cap.is_finite()) {
                return Err(bad(
                    "muse-glimmer.final_logit_softcapping",
                    "must be finite and positive".into(),
                ));
            }
        }
        if self
            .n_layer
            .checked_mul(14)
            .and_then(|v| v.checked_add(3))
            .is_none()
        {
            return Err(bad(
                "muse-glimmer.block_count",
                "tensor inventory size overflow".into(),
            ));
        }
        Ok(())
    }

    /// Positions that a sliding layer keeps beyond its window.
    pub fn ring_margin(&self) -> usize {
        let [least, most] = RING_MARGIN;
        self.sliding_window.clamp(least, most)
    }

    /// Rows of the cache of a sliding layer.
    pub fn ring_rows(&self, capacity: usize) -> usize {
        capacity.min(self.sliding_window.saturating_add(self.ring_margin()))
    }

    pub fn q_dim(&self) -> usize {
        self.n_head.saturating_mul(self.head_dim)
    }

    pub fn kv_dim(&self) -> usize {
        self.n_head_kv.saturating_mul(self.head_dim)
    }

    pub fn sliding_layers(&self) -> usize {
        self.sliding.iter().filter(|&&s| s).count()
    }

    pub fn full_attention_layers(&self) -> usize {
        self.n_layer.saturating_sub(self.sliding_layers())
    }

    pub fn summary(&self) -> MuseGlimmerSummary {
        MuseGlimmerSummary {
            hidden_size: self.n_embd,
            vocab_size: self.n_vocab,
            layers: self.n_layer,
            sliding_layers: self.sliding_layers(),
            full_attention_layers: self.full_attention_layers(),
            heads: self.n_head,
            kv_heads: self.n_head_kv,
            head_dim: self.head_dim,
            intermediate_size: self.n_ff,
            sliding_window: self.sliding_window,
            context_length: self.context_length,
            gpu: None,
        }
    }

    /// Build the generic engine configuration view used by shared code paths
    /// (context limits, vocabulary bounds, fingerprints and model-info fields).
    pub fn to_model_config(&self) -> ModelConfig {
        ModelConfig {
            arch: ARCH.to_string(),
            name: self.name.clone(),
            n_vocab: self.n_vocab,
            n_embd: self.n_embd,
            n_layer: self.n_layer,
            n_ff: self.n_ff,
            n_head: self.n_head,
            n_head_kv: self.n_head_kv,
            key_len: self.head_dim,
            value_len: self.head_dim,
            rms_eps: self.rms_eps,
            context_length: self.context_length,
            rope_freq_base: self.rope_theta,
            rope_dim: self.rope_dim,
            rope_adjacent_pairs: false,
            rope_scaling: RopeScaling::None,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_expert: 0,
            logit_scale: self.logit_scale,
            final_logit_softcap: self.final_logit_softcap,
            file_type: self.file_type,
        }
    }

    /// Validate every expected tensor name, shape, storage type and byte range.
    pub fn validate_tensors(&self, gguf: &GgufFile) -> Result<(), EngineError> {
        self.validate_geometry()?;
        let expected = self.expected_tensors();
        let expected_count = 3usize
            .checked_add(self.n_layer.checked_mul(14).ok_or_else(|| {
                EngineError::Inference("muse-glimmer tensor inventory overflow".into())
            })?)
            .ok_or_else(|| {
                EngineError::Inference("muse-glimmer tensor inventory overflow".into())
            })?;
        let mut seen = BTreeSet::new();
        for info in gguf.tensors() {
            let Some((dims, rule)) = expected.get(&info.name) else {
                return Err(unsupported(format!(
                    "unexpected tensor '{}': only the implemented Muse-Glimmer text layout is supported",
                    info.name
                )));
            };
            if !dims_equal_ignoring_trailing_ones(&info.dims, dims) {
                return Err(EngineError::TensorShape {
                    name: info.name.clone(),
                    actual: dims_string(&info.dims),
                    expected: dims_string(dims),
                });
            }
            let type_ok = match rule {
                TypeRule::NormF32 => info.ty == GgmlType::F32,
                TypeRule::Matrix => matrix_type_supported(info.ty),
            };
            if !type_ok {
                return Err(EngineError::UnsupportedTensorType {
                    name: info.name.clone(),
                    ty: format!("{:?}", info.ty),
                });
            }
            validate_tensor_in_file(gguf, info)?;
            if !seen.insert(info.name.clone()) {
                return Err(unsupported(format!(
                    "duplicate tensor '{}' in the checkpoint inventory",
                    info.name
                )));
            }
        }
        for name in expected.keys() {
            if !seen.contains(name) {
                return Err(EngineError::MissingTensor(name.clone()));
            }
        }
        if seen.len() != expected_count {
            return Err(unsupported(format!(
                "validated {} tensors; expected {expected_count} for the implemented layout",
                seen.len()
            )));
        }
        Ok(())
    }

    fn expected_tensors(&self) -> BTreeMap<String, (Vec<u64>, TypeRule)> {
        let mut out = BTreeMap::new();
        let hidden = self.n_embd as u64;
        let vocab = self.n_vocab as u64;
        let q_rows = self.q_dim() as u64;
        let kv_rows = self.kv_dim() as u64;
        let ff = self.n_ff as u64;
        let hd = self.head_dim as u64;
        let add = |out: &mut BTreeMap<String, (Vec<u64>, TypeRule)>,
                   name: String,
                   dims: Vec<u64>,
                   rule: TypeRule| {
            out.insert(name, (dims, rule));
        };

        add(
            &mut out,
            "token_embd.weight".into(),
            vec![hidden, vocab],
            TypeRule::Matrix,
        );
        add(
            &mut out,
            "output_norm.weight".into(),
            vec![hidden],
            TypeRule::NormF32,
        );
        add(
            &mut out,
            "output.weight".into(),
            vec![hidden, vocab],
            TypeRule::Matrix,
        );

        for layer in 0..self.n_layer {
            let p = |suffix: &str| format!("blk.{layer}.{suffix}");
            add(
                &mut out,
                p("attn_norm.weight"),
                vec![hidden],
                TypeRule::NormF32,
            );
            add(
                &mut out,
                p("attn_q.weight"),
                vec![hidden, q_rows],
                TypeRule::Matrix,
            );
            add(
                &mut out,
                p("attn_k.weight"),
                vec![hidden, kv_rows],
                TypeRule::Matrix,
            );
            add(
                &mut out,
                p("attn_v.weight"),
                vec![hidden, kv_rows],
                TypeRule::Matrix,
            );
            add(
                &mut out,
                p("attn_output.weight"),
                vec![q_rows, hidden],
                TypeRule::Matrix,
            );
            add(
                &mut out,
                p("attn_gate.weight"),
                vec![hidden, q_rows],
                TypeRule::Matrix,
            );
            add(
                &mut out,
                p("attn_q_norm.weight"),
                vec![hd],
                TypeRule::NormF32,
            );
            add(
                &mut out,
                p("attn_k_norm.weight"),
                vec![hd],
                TypeRule::NormF32,
            );
            add(
                &mut out,
                p("post_attention_norm.weight"),
                vec![hidden],
                TypeRule::NormF32,
            );
            add(
                &mut out,
                p("ffn_norm.weight"),
                vec![hidden],
                TypeRule::NormF32,
            );
            add(
                &mut out,
                p("ffn_gate.weight"),
                vec![hidden, ff],
                TypeRule::Matrix,
            );
            add(
                &mut out,
                p("ffn_up.weight"),
                vec![hidden, ff],
                TypeRule::Matrix,
            );
            add(
                &mut out,
                p("ffn_down.weight"),
                vec![ff, hidden],
                TypeRule::Matrix,
            );
            add(
                &mut out,
                p("post_ffw_norm.weight"),
                vec![hidden],
                TypeRule::NormF32,
            );
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use loki_gguf::GgufBuilder;

    pub(crate) const TEST_NAME: &str = "tiny-muse-glimmer";

    pub(crate) fn tiny_config() -> MuseGlimmerConfig {
        MuseGlimmerConfig {
            name: TEST_NAME.into(),
            n_vocab: 64,
            n_embd: 32,
            n_layer: 8,
            n_ff: 48,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 8,
            context_length: 64,
            rms_eps: 1e-5,
            post_norm_eps: POST_NORM_EPS,
            rope_theta: 500_000.0,
            rope_dim: 8,
            sliding_window: 4,
            sliding: vec![true, true, true, false, true, true, true, false],
            logit_scale: Some(0.196_116_13),
            final_logit_softcap: Some(20.0),
            eos_token_id: Some(1),
            eot_token_id: Some(3),
            file_type: Some(30),
            source_rotary_split_half: false,
        }
    }

    pub(crate) fn value_string(s: &str) -> Value {
        Value::String(s.to_string())
    }

    pub(crate) fn str_array(items: &[&str]) -> Value {
        Value::Array {
            ty: 8,
            values: items.iter().map(|s| Value::String(s.to_string())).collect(),
        }
    }

    pub(crate) fn bool_array(items: &[bool]) -> Value {
        Value::Array {
            ty: 7,
            values: items.iter().map(|&b| Value::Bool(b)).collect(),
        }
    }

    pub(crate) fn u32_array(items: &[u32]) -> Value {
        Value::Array {
            ty: 4,
            values: items.iter().map(|&v| Value::U32(v)).collect(),
        }
    }

    /// Metadata for a tiny synthetic model, with override/omit helpers for
    /// validation tests.
    pub(crate) fn tiny_metadata(
        cfg: &MuseGlimmerConfig,
        extra: &[(&str, Value)],
        omit: Option<&str>,
        override_kv: Option<(&str, Value)>,
    ) -> Vec<(String, Value)> {
        let mut out: Vec<(String, Value)> = Vec::new();
        let override_kv = override_kv.as_ref();
        let mut add = |k: &str, v: Value| {
            if omit == Some(k) {
                return;
            }
            let v = match override_kv {
                Some((key, value)) if *key == k => value.clone(),
                _ => v,
            };
            out.push((k.to_string(), v));
        };
        add("general.architecture", value_string(ARCH));
        add("general.type", value_string("model"));
        add("general.name", value_string(&cfg.name));
        add("general.license", value_string("apache-2.0"));
        add("general.file_type", Value::U32(cfg.file_type.unwrap_or(0)));
        add("general.quantization_version", Value::U32(2));
        add("muse-glimmer.block_count", Value::U32(cfg.n_layer as u32));
        add(
            "muse-glimmer.context_length",
            Value::U32(cfg.context_length as u32),
        );
        add(
            "muse-glimmer.embedding_length",
            Value::U32(cfg.n_embd as u32),
        );
        add(
            "muse-glimmer.feed_forward_length",
            Value::U32(cfg.n_ff as u32),
        );
        add(
            "muse-glimmer.attention.head_count",
            Value::U32(cfg.n_head as u32),
        );
        add(
            "muse-glimmer.attention.head_count_kv",
            Value::U32(cfg.n_head_kv as u32),
        );
        add(
            "muse-glimmer.attention.key_length",
            Value::U32(cfg.head_dim as u32),
        );
        add(
            "muse-glimmer.attention.value_length",
            Value::U32(cfg.head_dim as u32),
        );
        add(
            "muse-glimmer.attention.layer_norm_rms_epsilon",
            Value::F32(cfg.rms_eps),
        );
        add(
            "muse-glimmer.attention.sliding_window",
            Value::U32(cfg.sliding_window as u32),
        );
        add(
            "muse-glimmer.attention.sliding_window_pattern",
            bool_array(&cfg.sliding),
        );
        add("muse-glimmer.rope.freq_base", Value::F32(cfg.rope_theta));
        add(
            "muse-glimmer.final_logit_softcapping",
            Value::F32(cfg.final_logit_softcap.unwrap_or(20.0)),
        );
        add(
            "muse-glimmer.logit_scale",
            Value::F32(cfg.logit_scale.unwrap_or(0.196_116_13)),
        );
        add("tokenizer.ggml.model", value_string("gpt2"));
        add("tokenizer.ggml.pre", value_string("llama4"));
        let tokens: Vec<String> = (0..cfg.n_vocab).map(|i| format!("tok{i}")).collect();
        add(
            "tokenizer.ggml.tokens",
            Value::Array {
                ty: 8,
                values: tokens.into_iter().map(Value::String).collect(),
            },
        );
        add(
            "tokenizer.ggml.token_type",
            u32_array(&vec![1u32; cfg.n_vocab]),
        );
        add("tokenizer.ggml.merges", str_array(&[]));
        if let Some(id) = cfg.eos_token_id {
            add("tokenizer.ggml.eos_token_id", Value::U32(id));
        }
        if let Some(id) = cfg.eot_token_id {
            add("tokenizer.ggml.eot_token_id", Value::U32(id));
        }
        for (k, v) in extra {
            out.push((k.to_string(), v.clone()));
        }
        out
    }

    /// Metadata-only GGUF (no tensors) for metadata validation tests.
    pub(crate) fn metadata_only_gguf(
        cfg: &MuseGlimmerConfig,
        extra: &[(&str, Value)],
        omit: Option<&str>,
        override_kv: Option<(&str, Value)>,
    ) -> GgufFile {
        let mut b = GgufBuilder::new();
        for (k, v) in tiny_metadata(cfg, extra, omit, override_kv) {
            b.add_metadata(k, v);
        }
        GgufFile::from_bytes(b.build().unwrap()).unwrap()
    }

    #[test]
    fn rejects_wrong_or_missing_architecture() {
        let cfg = tiny_config();
        let gguf = metadata_only_gguf(&cfg, &[], Some("general.architecture"), None);
        assert!(matches!(
            MuseGlimmerConfig::from_gguf(&gguf),
            Err(EngineError::MissingMetadata(_))
        ));
        let gguf = metadata_only_gguf(
            &cfg,
            &[],
            None,
            Some(("general.architecture", Value::String("llama".into()))),
        );
        assert!(matches!(
            MuseGlimmerConfig::from_gguf(&gguf),
            Err(EngineError::UnsupportedFeature(_))
        ));
    }

    #[test]
    fn accepts_metadata_and_rejects_missing_unknown_and_bad_fields() {
        let cfg = tiny_config();
        let gguf = metadata_only_gguf(&cfg, &[], None, None);
        // Metadata parses; only the token_embd tensor is missing to derive vocab.
        let err = MuseGlimmerConfig::from_gguf(&gguf).err().expect("err");
        assert!(
            matches!(err, EngineError::MissingTensor(ref n) if n == "token_embd.weight"),
            "{err:?}"
        );

        for key in REQUIRED_METADATA_KEYS {
            let gguf = metadata_only_gguf(&cfg, &[], Some(key), None);
            assert!(
                matches!(
                    MuseGlimmerConfig::from_gguf(&gguf),
                    Err(EngineError::MissingMetadata(ref k)) if k == key
                ),
                "missing {key}"
            );
        }
        let gguf = metadata_only_gguf(&cfg, &[("muse-glimmer.mystery", Value::U32(1))], None, None);
        assert!(matches!(
            MuseGlimmerConfig::from_gguf(&gguf),
            Err(EngineError::UnsupportedFeature(_))
        ));

        // Ignored namespaces do not affect parsing.
        for (key, value) in [
            ("general.sampling.top_k", Value::I32(64)),
            ("atomic.abliterate.sets", Value::U32(0)),
            ("quantize.imatrix.entries_count", Value::U32(1)),
            ("split.no", Value::U32(0)),
        ] {
            let gguf = metadata_only_gguf(&cfg, &[(key, value)], None, None);
            assert!(matches!(
                MuseGlimmerConfig::from_gguf(&gguf),
                Err(EngineError::MissingTensor(_))
            ));
        }

        // Bad geometry.
        for (key, value) in [
            ("muse-glimmer.block_count", Value::U32(0)),
            ("muse-glimmer.embedding_length", Value::U32(0)),
            ("muse-glimmer.feed_forward_length", Value::U32(0)),
            ("muse-glimmer.context_length", Value::U32(0)),
            ("muse-glimmer.attention.head_count", Value::U32(0)),
            ("muse-glimmer.attention.head_count_kv", Value::U32(0)),
            ("muse-glimmer.attention.key_length", Value::U32(7)),
            ("muse-glimmer.attention.value_length", Value::U32(16)),
            (
                "muse-glimmer.attention.layer_norm_rms_epsilon",
                Value::F32(0.0),
            ),
            ("muse-glimmer.rope.freq_base", Value::F32(0.0)),
            ("muse-glimmer.logit_scale", Value::F32(-1.0)),
            ("muse-glimmer.final_logit_softcapping", Value::F32(0.0)),
            ("general.type", Value::String("adapter".into())),
            ("tokenizer.ggml.model", Value::String("llama".into())),
            ("tokenizer.ggml.pre", Value::String("llama3".into())),
        ] {
            let gguf = metadata_only_gguf(&cfg, &[], None, Some((key, value)));
            assert!(
                MuseGlimmerConfig::from_gguf(&gguf).is_err(),
                "should reject {key}"
            );
        }

        // GQA divisibility.
        let gguf = metadata_only_gguf(
            &cfg,
            &[],
            None,
            Some(("muse-glimmer.attention.head_count", Value::U32(5))),
        );
        assert!(MuseGlimmerConfig::from_gguf(&gguf).is_err());

        // Sliding pattern length / zero window / wrong 52-layer schedule.
        let mut bad = cfg.clone();
        bad.sliding.pop();
        let gguf = metadata_only_gguf(&bad, &[], None, None);
        assert!(MuseGlimmerConfig::from_gguf(&gguf).is_err());
        let mut zero_window = cfg.clone();
        zero_window.sliding_window = 0;
        let gguf = metadata_only_gguf(&zero_window, &[], None, None);
        assert!(MuseGlimmerConfig::from_gguf(&gguf).is_err());
        let mut big = cfg.clone();
        big.n_layer = 52;
        big.sliding = vec![true; 52];
        let gguf = metadata_only_gguf(&big, &[], None, None);
        assert!(MuseGlimmerConfig::from_gguf(&gguf).is_err());
        big.sliding = (0..52).map(|i| i % 4 != 3).collect();
        let gguf = metadata_only_gguf(&big, &[], None, None);
        assert!(matches!(
            MuseGlimmerConfig::from_gguf(&gguf),
            Err(EngineError::MissingTensor(_))
        ));

        // Special ids outside vocabulary.
        let gguf = metadata_only_gguf(
            &cfg,
            &[("tokenizer.ggml.eos_token_id", Value::U32(9999))],
            None,
            None,
        );
        assert!(MuseGlimmerConfig::from_gguf(&gguf).is_err());
    }

    #[test]
    fn missing_tensor_is_reported_when_vocab_cannot_be_derived() {
        // `token_embd.weight` is required to derive the vocabulary dimension.
        let cfg = tiny_config();
        let mut b = GgufBuilder::new();
        for (k, v) in tiny_metadata(&cfg, &[], None, None) {
            b.add_metadata(k, v);
        }
        let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
        assert!(matches!(
            MuseGlimmerConfig::from_gguf(&gguf),
            Err(EngineError::MissingTensor(ref name)) if name == "token_embd.weight"
        ));
    }

    #[test]
    fn rejects_geometry_overflow_and_out_of_range_bounds() {
        let cfg = tiny_config();
        for (key, value) in [
            ("muse-glimmer.block_count", Value::U32(513)),
            ("muse-glimmer.block_count", Value::U32(u32::MAX)),
            ("muse-glimmer.feed_forward_length", Value::U32(u32::MAX)),
            ("muse-glimmer.embedding_length", Value::U32(u32::MAX)),
            ("muse-glimmer.context_length", Value::U32(u32::MAX)),
            (
                "muse-glimmer.attention.head_count",
                Value::U32(u32::MAX - 1),
            ),
            (
                "muse-glimmer.attention.head_count",
                Value::U32(MAX_HEADS as u32 + 2),
            ),
        ] {
            let gguf = metadata_only_gguf(&cfg, &[], None, Some((key, value)));
            match MuseGlimmerConfig::from_gguf(&gguf) {
                Err(EngineError::InvalidMetadata { .. }) => {}
                other => panic!("{key}: expected InvalidMetadata, got {other:?}"),
            }
        }

        // Hand-built overflow: q_dim()/kv_dim() saturate instead of wrapping,
        // and geometry validation rejects the config before any inventory or
        // state allocation.
        let mut bad = tiny_config();
        bad.n_head = (1usize << 63) + 16;
        bad.head_dim = 2;
        bad.rope_dim = 2;
        bad.n_head_kv = 2;
        assert_eq!(bad.q_dim(), usize::MAX);
        assert_eq!(bad.kv_dim(), 4);
        assert!(matches!(
            bad.validate_geometry(),
            Err(EngineError::InvalidMetadata { .. })
        ));
        let mut zero_heads = tiny_config();
        zero_heads.n_head = 0;
        assert!(matches!(
            zero_heads.validate_geometry(),
            Err(EngineError::InvalidMetadata { .. })
        ));
        let mut too_deep = tiny_config();
        too_deep.n_layer = MAX_LAYERS + 1;
        too_deep.sliding = vec![true; MAX_LAYERS + 1];
        assert!(matches!(
            too_deep.validate_geometry(),
            Err(EngineError::InvalidMetadata { .. })
        ));
    }
}
