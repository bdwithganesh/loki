//! Metadata and tensor-layout validation for the MiMo-V2.6-Flash (`mimo2`)
//! checkpoint geometry implemented on the CPU backend.

use std::collections::{BTreeMap, BTreeSet};

use loki_gguf::{GgmlType, GgufFile, TensorInfo, Value};
use serde::{Deserialize, Serialize};

use crate::config::{ModelConfig, RopeScaling};
use crate::EngineError;

pub const ARCH: &str = "mimo2";
pub const BLOCK_COUNT: usize = 51;
pub const TEXT_LAYERS: usize = 48;
pub const NEXTN_LAYERS: usize = 3;
pub const HIDDEN_SIZE: usize = 4096;
pub const VOCAB_SIZE: usize = 152_576;
pub const HEAD_COUNT: usize = 64;
pub const HEAD_DIM: usize = 192;
pub const V_HEAD_DIM: usize = 128;
pub const ROTARY_DIM: usize = 64;
pub const ROPE_THETA: f32 = 1.0e7;
pub const ROPE_THETA_SWA: f32 = 1.0e4;
pub const RMS_EPS: f32 = 1e-6;
pub const KV_FULL: usize = 4;
pub const KV_SWA: usize = 8;
pub const EXPERT_COUNT: usize = 256;
pub const EXPERT_USED: usize = 8;
pub const EXPERT_FF: usize = 2048;
pub const DENSE_FF: usize = 16_384;
pub const GATING_FUNC_SIGMOID: usize = 2;
/// Previous tokens visible to a sliding-window query (`sliding_window` in the
/// GGUF metadata); the attended span is `swa_prev + 1` positions including
/// the query itself.
pub const SWA_PREV: usize = 128;
pub const SWA_SPAN: usize = SWA_PREV + 1;
pub const VALUE_SCALE: f32 = 0.707;
pub const CONTEXT: usize = 1_048_576;
pub const EOS_TOKEN: u32 = 151_645;
pub const PAD_TOKEN: u32 = 151_643;
pub const IM_START_TOKEN: u32 = 151_644;
pub const TOOL_CALL_TOKEN: u32 = 151_657;
pub const TOOL_CALL_END_TOKEN: u32 = 151_658;
pub const THINK_TOKEN: u32 = 151_667;
pub const THINK_END_TOKEN: u32 = 151_668;
pub const MERGE_COUNT: usize = 151_387;

/// Full-attention block indices (layers 5k and 0; NextN blocks are sliding).
pub const FULL_ATTENTION_LAYERS: [usize; 9] = [0, 5, 11, 17, 23, 29, 35, 41, 47];
/// Dense-FFN block indices (block 0 and the three NextN blocks).
pub const DENSE_LAYERS: [usize; 4] = [0, 48, 49, 50];

/// Mixer used by one decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Full causal attention (4 KV heads, no sinks).
    Full,
    /// Sliding-window attention (8 KV heads, attention sinks).
    Sliding,
}

/// Derived validation rule for one expected tensor.
#[derive(Debug, Clone, Copy)]
enum TypeRule {
    /// Must be stored as F32.
    F32,
    /// Any supported matrix storage type with a block-aligned row length.
    Matrix,
}

fn invalid(key: &str, reason: impl Into<String>) -> EngineError {
    EngineError::InvalidMetadata {
        key: key.to_string(),
        reason: reason.into(),
    }
}

fn unsupported(msg: impl Into<String>) -> EngineError {
    EngineError::UnsupportedFeature(msg.into())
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

fn req_key<'a>(gguf: &'a GgufFile, key: &str) -> Result<&'a Value, EngineError> {
    gguf.get(key)
        .ok_or_else(|| EngineError::MissingMetadata(key.to_string()))
}

fn req_u64(gguf: &GgufFile, key: &str) -> Result<u64, EngineError> {
    req_key(gguf, key)?
        .as_u64()
        .ok_or_else(|| invalid(key, "expected a non-negative integer"))
}

fn req_usize_exact(gguf: &GgufFile, key: &str, expected: usize) -> Result<usize, EngineError> {
    let value = req_u64(gguf, key)?;
    let got = usize::try_from(value).unwrap_or(usize::MAX);
    if got != expected {
        return Err(unsupported(format!(
            "{key} = {value}; only the implemented geometry ({expected}) is supported"
        )));
    }
    Ok(expected)
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32, EngineError> {
    req_key(gguf, key)?
        .as_f32()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(key, "expected a finite number"))
}

fn req_u64_array(gguf: &GgufFile, key: &str) -> Result<Vec<u64>, EngineError> {
    let arr = req_key(gguf, key)?
        .as_array()
        .ok_or_else(|| invalid(key, "expected an integer array"))?;
    arr.iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| invalid(key, "expected non-negative integers"))
        })
        .collect()
}

/// One parsed and validated `mimo2` model configuration.
#[derive(Debug, Clone)]
pub struct Mimo2Config {
    pub name: String,
    pub n_vocab: usize,
    pub n_embd: usize,
    /// Text decoder layers (excluding the NextN/MTP blocks).
    pub text_layers: usize,
    /// Total blocks in the file, including the NextN/MTP blocks.
    pub block_count: usize,
    pub nextn_layers: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub v_head_dim: usize,
    pub kv_full: usize,
    pub kv_swa: usize,
    pub n_ff_dense: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_expert: usize,
    pub context_length: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_theta_swa: f32,
    pub rope_dim: usize,
    /// Previous positions visible to a sliding-window query.
    pub swa_prev: usize,
    /// Sliding-window span including the query (`swa_prev + 1`).
    pub swa_span: usize,
    pub value_scale: f32,
    pub gating_func: usize,
    /// Mixer kind per block (`block_count` entries).
    pub layer_kinds: Vec<LayerKind>,
    /// Whether each block uses routed MoE (`block_count` entries).
    pub moe_layers: Vec<bool>,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub file_type: Option<u32>,
    pub quantization_version: Option<u32>,
}

/// Condensed architecture summary included in engine model info.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mimo2Summary {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub text_layers: usize,
    pub nextn_blocks: usize,
    pub dense_layers: usize,
    pub moe_layers: usize,
    pub full_attention_layers: usize,
    pub sliding_attention_layers: usize,
    pub kv_heads_full: usize,
    pub kv_heads_swa: usize,
    pub head_dim: usize,
    pub v_head_dim: usize,
    pub rotary_dim: usize,
    pub experts: usize,
    pub experts_per_token: usize,
    pub expert_ff: usize,
    pub dense_ff: usize,
    pub shared_expert: bool,
    pub sliding_window_prev: usize,
    pub gating: String,
    pub value_scale: f32,
    pub context_length: usize,
    pub rope_theta_full: f32,
    pub rope_theta_swa: f32,
}

/// Metadata keys required and validated for the implemented checkpoint layout
/// (22 `mimo2.*` architecture keys, 8 tokenizer keys, and the architecture /
/// type keys). Optional `tokenizer.ggml.add_bos_token` and
/// `tokenizer.ggml.add_eos_token` default to false when absent. Optional
/// general/quantizer metadata and keys from other namespaces (for example
/// `caliper.*`, sampling or split-file keys) are ignored; unknown `mimo2.*`
/// keys are rejected because they may affect geometry or semantics (the
/// reference checkpoint header carries exactly the 22 keys below and no
/// vision/audio architecture keys).
///
/// Note on reference-config divergences: the GGUF metadata is authoritative
/// for this checkpoint, so RMS epsilon is validated as 1e-6 (not the 1e-5
/// value in an older published model config) and RoPE theta as 1e7 on full
/// layers (not the older 5e6 config default); sliding-window RoPE theta is 1e4.
const REQUIRED_METADATA_KEYS: &[&str] = &[
    "general.architecture",
    "general.type",
    "mimo2.block_count",
    "mimo2.context_length",
    "mimo2.embedding_length",
    "mimo2.feed_forward_length",
    "mimo2.attention.head_count",
    "mimo2.attention.head_count_kv",
    "mimo2.rope.freq_base",
    "mimo2.rope.freq_base_swa",
    "mimo2.expert_count",
    "mimo2.expert_used_count",
    "mimo2.expert_group_count",
    "mimo2.expert_group_used_count",
    "mimo2.expert_gating_func",
    "mimo2.attention.key_length",
    "mimo2.attention.value_length",
    "mimo2.attention.sliding_window",
    "mimo2.attention.sliding_window_pattern",
    "mimo2.expert_feed_forward_length",
    "mimo2.rope.dimension_count",
    "mimo2.attention.layer_norm_rms_epsilon",
    "mimo2.attention.value_scale",
    "mimo2.nextn_predict_layers",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.chat_template",
];

impl Mimo2Config {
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

        let required_keys: BTreeSet<&str> = REQUIRED_METADATA_KEYS.iter().copied().collect();
        if required_keys.len() != 32 {
            return Err(EngineError::Inference(
                "mimo2 metadata validation table is inconsistent".into(),
            ));
        }
        for key in &required_keys {
            if !gguf.metadata().contains_key(*key) {
                return Err(EngineError::MissingMetadata((*key).to_string()));
            }
        }
        for key in gguf.metadata().keys() {
            if key.starts_with("mimo2.") && !required_keys.contains(key.as_str()) {
                return Err(unsupported(format!(
                    "unknown metadata key '{key}': refusing an unrecognized architecture key that may affect geometry or semantics"
                )));
            }
        }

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

        let block_count = req_usize_exact(gguf, "mimo2.block_count", BLOCK_COUNT)?;
        let nextn_layers = req_usize_exact(gguf, "mimo2.nextn_predict_layers", NEXTN_LAYERS)?;
        let text_layers = TEXT_LAYERS;
        let n_embd = req_usize_exact(gguf, "mimo2.embedding_length", HIDDEN_SIZE)?;
        let context_length = req_usize_exact(gguf, "mimo2.context_length", CONTEXT)?;
        let n_ff_dense = req_usize_exact(gguf, "mimo2.feed_forward_length", DENSE_FF)?;
        let n_head = req_usize_exact(gguf, "mimo2.attention.head_count", HEAD_COUNT)?;
        let _ = req_usize_exact(gguf, "mimo2.attention.key_length", HEAD_DIM)?;
        let _ = req_usize_exact(gguf, "mimo2.attention.value_length", V_HEAD_DIM)?;
        let rope_dim = req_usize_exact(gguf, "mimo2.rope.dimension_count", ROTARY_DIM)?;

        // RMS epsilon and RoPE theta are GGUF-authoritative: the checkpoint
        // stores 1e-6 and 1e7/1e4 even where older published model configs
        // used 1e-5 or 5e6 (see the module metadata note above).
        let rms_eps = req_f32(gguf, "mimo2.attention.layer_norm_rms_epsilon")?;
        if (rms_eps - RMS_EPS).abs() > 1e-9 {
            return Err(unsupported(format!(
                "mimo2.attention.layer_norm_rms_epsilon = {rms_eps}; only 1e-6 is supported"
            )));
        }
        let rope_theta = req_f32(gguf, "mimo2.rope.freq_base")?;
        if (rope_theta - ROPE_THETA).abs() > 1.0 {
            return Err(unsupported(format!(
                "mimo2.rope.freq_base = {rope_theta}; only 1e7 is supported"
            )));
        }
        let rope_theta_swa = req_f32(gguf, "mimo2.rope.freq_base_swa")?;
        if (rope_theta_swa - ROPE_THETA_SWA).abs() > 1.0 {
            return Err(unsupported(format!(
                "mimo2.rope.freq_base_swa = {rope_theta_swa}; only 1e4 is supported"
            )));
        }
        let value_scale = req_f32(gguf, "mimo2.attention.value_scale")?;
        if (value_scale - VALUE_SCALE).abs() > 1e-4 {
            return Err(unsupported(format!(
                "mimo2.attention.value_scale = {value_scale}; only the reference value 0.707 is supported"
            )));
        }
        let swa_window = req_usize_exact(gguf, "mimo2.attention.sliding_window", SWA_PREV)?;
        let swa_prev = swa_window;
        let swa_span = swa_prev + 1;

        let pattern_raw = req_u64_array(gguf, "mimo2.attention.sliding_window_pattern")?;
        if pattern_raw.len() != block_count {
            return Err(unsupported(format!(
                "mimo2.attention.sliding_window_pattern has {} entries; expected {block_count}",
                pattern_raw.len()
            )));
        }
        let mut layer_kinds = Vec::with_capacity(block_count);
        for (i, &v) in pattern_raw.iter().enumerate() {
            let expected_full = FULL_ATTENTION_LAYERS.contains(&i);
            let expected = if expected_full { 0u64 } else { 1u64 };
            if v != expected {
                return Err(unsupported(format!(
                    "mimo2.attention.sliding_window_pattern[{i}] = {v}; expected {expected} ({})",
                    if expected_full {
                        "full attention"
                    } else {
                        "sliding window"
                    }
                )));
            }
            layer_kinds.push(if expected_full {
                LayerKind::Full
            } else {
                LayerKind::Sliding
            });
        }

        let kv_raw = req_u64_array(gguf, "mimo2.attention.head_count_kv")?;
        if kv_raw.len() != block_count {
            return Err(unsupported(format!(
                "mimo2.attention.head_count_kv has {} entries; expected {block_count}",
                kv_raw.len()
            )));
        }
        for (i, &v) in kv_raw.iter().enumerate() {
            let expected = if layer_kinds[i] == LayerKind::Full {
                KV_FULL
            } else {
                KV_SWA
            };
            if v != expected as u64 {
                return Err(unsupported(format!(
                    "mimo2.attention.head_count_kv[{i}] = {v}; expected {expected} for {:?} attention",
                    layer_kinds[i]
                )));
            }
        }

        let n_expert = req_usize_exact(gguf, "mimo2.expert_count", EXPERT_COUNT)?;
        let n_expert_used = req_usize_exact(gguf, "mimo2.expert_used_count", EXPERT_USED)?;
        let _ = req_usize_exact(gguf, "mimo2.expert_group_count", 1)?;
        let _ = req_usize_exact(gguf, "mimo2.expert_group_used_count", 1)?;
        let gating_func = req_usize_exact(gguf, "mimo2.expert_gating_func", GATING_FUNC_SIGMOID)?;
        let n_ff_expert = req_usize_exact(gguf, "mimo2.expert_feed_forward_length", EXPERT_FF)?;

        let moe_layers: Vec<bool> = (0..block_count)
            .map(|i| !DENSE_LAYERS.contains(&i))
            .collect();

        // Tokenizer metadata (validated strictly here; encode/decode logic lives
        // in the tokenizer crate).
        if gguf.get_str("tokenizer.ggml.model") != Some("gpt2") {
            return Err(unsupported("tokenizer.ggml.model: only gpt2 is supported"));
        }
        if gguf.get_str("tokenizer.ggml.pre") != Some("qwen2") {
            return Err(unsupported("tokenizer.ggml.pre: only qwen2 is supported"));
        }
        let tokens = req_key(gguf, "tokenizer.ggml.tokens")?
            .as_array()
            .ok_or_else(|| invalid("tokenizer.ggml.tokens", "expected a string array"))?;
        let token_types = req_key(gguf, "tokenizer.ggml.token_type")?
            .as_array()
            .ok_or_else(|| invalid("tokenizer.ggml.token_type", "expected an integer array"))?;
        let merges = req_key(gguf, "tokenizer.ggml.merges")?
            .as_array()
            .ok_or_else(|| invalid("tokenizer.ggml.merges", "expected a string array"))?;
        if tokens.len() != VOCAB_SIZE {
            return Err(unsupported(format!(
                "tokenizer vocabulary has {} tokens; expected {VOCAB_SIZE}",
                tokens.len()
            )));
        }
        if token_types.len() != VOCAB_SIZE {
            return Err(invalid(
                "tokenizer.ggml.token_type",
                format!("has {} entries; expected {VOCAB_SIZE}", token_types.len()),
            ));
        }
        if merges.len() != MERGE_COUNT {
            return Err(unsupported(format!(
                "tokenizer.ggml.merges has {} entries; expected {MERGE_COUNT}",
                merges.len()
            )));
        }
        let eos_token_id =
            req_usize_exact(gguf, "tokenizer.ggml.eos_token_id", EOS_TOKEN as usize)? as u32;
        let pad_token_id =
            req_usize_exact(gguf, "tokenizer.ggml.padding_token_id", PAD_TOKEN as usize)? as u32;
        // add_bos_token / add_eos_token are optional tokenizer keys: missing
        // means false (matching the tokenizer loader); true is rejected.
        let opt_bool = |key: &str| -> Result<bool, EngineError> {
            match gguf.get(key) {
                Some(value) => value
                    .as_bool()
                    .ok_or_else(|| invalid(key, "expected a boolean")),
                None => Ok(false),
            }
        };
        if opt_bool("tokenizer.ggml.add_bos_token")? || opt_bool("tokenizer.ggml.add_eos_token")? {
            return Err(unsupported(
                "tokenizer.ggml.add_bos_token/add_eos_token: only false/false is supported",
            ));
        }
        let template = gguf
            .get_str("tokenizer.chat_template")
            .ok_or_else(|| invalid("tokenizer.chat_template", "expected a string"))?;
        if template.is_empty() {
            return Err(invalid("tokenizer.chat_template", "must not be empty"));
        }
        let token_at = |id: usize| -> Result<&str, EngineError> {
            tokens
                .get(id)
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid("tokenizer.ggml.tokens", "expected strings"))
        };
        for (id, expected) in [
            (PAD_TOKEN as usize, "<|endoftext|>"),
            (IM_START_TOKEN as usize, "<|im_start|>"),
            (EOS_TOKEN as usize, "<|im_end|>"),
            (TOOL_CALL_TOKEN as usize, "<tool_call>"),
            (TOOL_CALL_END_TOKEN as usize, "</tool_call>"),
            (THINK_TOKEN as usize, "<think>"),
            (THINK_END_TOKEN as usize, "</think>"),
        ] {
            if token_at(id)? != expected {
                return Err(invalid(
                    "tokenizer.ggml.tokens",
                    format!(
                        "token id {id} is {:?}; expected {expected:?}",
                        token_at(id)?
                    ),
                ));
            }
        }

        Ok(Self {
            name,
            n_vocab: VOCAB_SIZE,
            n_embd,
            text_layers,
            block_count,
            nextn_layers,
            n_head,
            head_dim: HEAD_DIM,
            v_head_dim: V_HEAD_DIM,
            kv_full: KV_FULL,
            kv_swa: KV_SWA,
            n_ff_dense,
            n_expert,
            n_expert_used,
            n_ff_expert,
            context_length,
            rms_eps,
            rope_theta,
            rope_theta_swa,
            rope_dim,
            swa_prev,
            swa_span,
            value_scale,
            gating_func,
            layer_kinds,
            moe_layers,
            eos_token_id,
            pad_token_id,
            file_type,
            quantization_version: gguf.get_u32("general.quantization_version"),
        })
    }

    pub fn is_full(&self, layer: usize) -> bool {
        self.layer_kinds.get(layer) == Some(&LayerKind::Full)
    }

    pub fn is_swa(&self, layer: usize) -> bool {
        self.layer_kinds.get(layer) == Some(&LayerKind::Sliding)
    }

    pub fn is_moe(&self, layer: usize) -> bool {
        self.moe_layers.get(layer).copied().unwrap_or(false)
    }

    pub fn is_nextn(&self, layer: usize) -> bool {
        layer >= self.text_layers && layer < self.block_count
    }

    /// KV head count of `layer` (4 full, 8 sliding).
    pub fn kv_heads(&self, layer: usize) -> usize {
        if self.is_swa(layer) {
            self.kv_swa
        } else {
            self.kv_full
        }
    }

    pub fn q_rows(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn k_rows(&self, layer: usize) -> usize {
        self.kv_heads(layer) * self.head_dim
    }

    pub fn v_rows(&self, layer: usize) -> usize {
        self.kv_heads(layer) * self.v_head_dim
    }

    /// Total rows of the fused `attn_qkv` projection for `layer`.
    pub fn qkv_rows(&self, layer: usize) -> usize {
        self.q_rows() + self.k_rows(layer) + self.v_rows(layer)
    }

    /// Row layout of the fused `attn_qkv` matrix: `(Q rows, K rows, V rows)`.
    pub fn qkv_layout(&self, layer: usize) -> (usize, usize, usize) {
        (self.q_rows(), self.k_rows(layer), self.v_rows(layer))
    }

    pub fn summary(&self) -> Mimo2Summary {
        Mimo2Summary {
            hidden_size: self.n_embd,
            vocab_size: self.n_vocab,
            text_layers: self.text_layers,
            nextn_blocks: self.nextn_layers,
            dense_layers: self.moe_layers.iter().filter(|&&m| !m).count(),
            moe_layers: self.moe_layers.iter().filter(|&&m| m).count(),
            full_attention_layers: self
                .layer_kinds
                .iter()
                .filter(|&&k| k == LayerKind::Full)
                .count(),
            sliding_attention_layers: self
                .layer_kinds
                .iter()
                .filter(|&&k| k == LayerKind::Sliding)
                .count(),
            kv_heads_full: self.kv_full,
            kv_heads_swa: self.kv_swa,
            head_dim: self.head_dim,
            v_head_dim: self.v_head_dim,
            rotary_dim: self.rope_dim,
            experts: self.n_expert,
            experts_per_token: self.n_expert_used,
            expert_ff: self.n_ff_expert,
            dense_ff: self.n_ff_dense,
            shared_expert: false,
            sliding_window_prev: self.swa_prev,
            gating: "sigmoid".to_string(),
            value_scale: self.value_scale,
            context_length: self.context_length,
            rope_theta_full: self.rope_theta,
            rope_theta_swa: self.rope_theta_swa,
        }
    }

    /// Build the generic engine configuration view used by shared code paths.
    pub fn to_model_config(&self) -> ModelConfig {
        ModelConfig {
            arch: ARCH.to_string(),
            name: self.name.clone(),
            n_vocab: self.n_vocab,
            n_embd: self.n_embd,
            n_layer: self.text_layers,
            n_ff: self.n_ff_expert,
            n_head: self.n_head,
            n_head_kv: self.kv_full,
            key_len: self.head_dim,
            value_len: self.v_head_dim,
            rms_eps: self.rms_eps,
            context_length: self.context_length,
            rope_freq_base: self.rope_theta,
            rope_dim: self.rope_dim,
            rope_adjacent_pairs: false,
            rope_scaling: RopeScaling::None,
            n_expert: self.n_expert,
            n_expert_used: self.n_expert_used,
            n_ff_expert: self.n_ff_expert,
            logit_scale: None,
            final_logit_softcap: None,
            file_type: self.file_type,
        }
    }

    /// Validate every expected tensor name, shape and storage type against
    /// the parsed tensor directory without checking payload byte ranges.
    ///
    /// This is the header-only counterpart of [`Self::validate_tensors`],
    /// usable on an in-progress checkpoint whose tensor payload is not yet
    /// fully present (for example via `GgufFile::open_header_only`). It still
    /// requires the exact expected tensor inventory, shapes, storage rules
    /// and expert gate/up type equality.
    pub fn validate_tensor_directory(&self, gguf: &GgufFile) -> Result<(), EngineError> {
        let expected = self.expected_tensors();
        let mut seen = BTreeSet::new();
        for info in gguf.tensors() {
            let Some((dims, rule)) = expected.get(&info.name) else {
                return Err(unsupported(format!(
                    "unexpected tensor '{}': only the implemented MiMo-V2.6-Flash layout is supported",
                    info.name
                )));
            };
            if info.dims != *dims {
                return Err(EngineError::TensorShape {
                    name: info.name.clone(),
                    actual: info
                        .dims
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join("x"),
                    expected: dims
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join("x"),
                });
            }
            match rule {
                TypeRule::F32 => {
                    if info.ty != GgmlType::F32 {
                        return Err(EngineError::UnsupportedTensorType {
                            name: info.name.clone(),
                            ty: format!("{:?}", info.ty),
                        });
                    }
                }
                TypeRule::Matrix => {
                    if !info.ty.is_supported() {
                        return Err(EngineError::UnsupportedTensorType {
                            name: info.name.clone(),
                            ty: format!("{:?}", info.ty),
                        });
                    }
                    let bs = info.ty.block_size() as u64;
                    let cols = info.dims.first().copied().unwrap_or(0);
                    if cols % bs != 0 {
                        return Err(invalid(
                            &format!("tensor '{}'", info.name),
                            format!(
                                "row length {cols} is not a multiple of the {} block size {bs}",
                                info.ty.name()
                            ),
                        ));
                    }
                }
            }
            if !info.ty.is_supported() {
                return Err(EngineError::UnsupportedTensorType {
                    name: info.name.clone(),
                    ty: format!("{:?}", info.ty),
                });
            }
            seen.insert(info.name.clone());
        }
        for name in expected.keys() {
            if !seen.contains(name) {
                return Err(EngineError::MissingTensor(name.clone()));
            }
        }
        if seen.len() != expected.len() {
            return Err(unsupported(format!(
                "validated {} tensors; expected {} for the implemented layout",
                seen.len(),
                expected.len()
            )));
        }
        // Routed gate and up projections share one storage type per MoE block.
        for layer in 0..self.block_count {
            if !self.is_moe(layer) {
                continue;
            }
            let gate = format!("blk.{layer}.ffn_gate_exps.weight");
            let up = format!("blk.{layer}.ffn_up_exps.weight");
            let gt = gguf
                .tensor(&gate)
                .ok_or_else(|| EngineError::MissingTensor(gate.clone()))?
                .ty;
            let ut = gguf
                .tensor(&up)
                .ok_or_else(|| EngineError::MissingTensor(up.clone()))?
                .ty;
            if gt != ut {
                return Err(unsupported(format!(
                    "blk.{layer}: expert gate type {:?} differs from up type {:?}",
                    gt, ut
                )));
            }
        }
        Ok(())
    }

    /// Validate every expected tensor name, shape, storage type and payload
    /// byte range against the file length.
    pub fn validate_tensors(&self, gguf: &GgufFile) -> Result<(), EngineError> {
        self.validate_tensor_directory(gguf)?;
        for info in gguf.tensors() {
            validate_tensor_in_file(gguf, info)?;
        }
        Ok(())
    }

    /// Derived tensor inventory `(name -> (dims, type rule))`.
    fn expected_tensors(&self) -> BTreeMap<String, (Vec<u64>, TypeRule)> {
        let mut out = BTreeMap::new();
        let hidden = self.n_embd as u64;
        let vocab = self.n_vocab as u64;
        let n_head = self.n_head as u64;
        let v_head_dim = self.v_head_dim as u64;
        let dense_ff = self.n_ff_dense as u64;
        let expert_ff = self.n_ff_expert as u64;
        let experts = self.n_expert as u64;
        let mut add = |name: String, dims: Vec<u64>, rule: TypeRule| {
            out.insert(name, (dims, rule));
        };

        add(
            "token_embd.weight".into(),
            vec![hidden, vocab],
            TypeRule::Matrix,
        );
        add(
            "output.weight".into(),
            vec![hidden, vocab],
            TypeRule::Matrix,
        );
        add("output_norm.weight".into(), vec![hidden], TypeRule::F32);

        for layer in 0..self.block_count {
            let p = |s: &str| format!("blk.{layer}.{s}");
            add(p("attn_norm.weight"), vec![hidden], TypeRule::F32);
            add(p("ffn_norm.weight"), vec![hidden], TypeRule::F32);
            add(
                p("attn_output.weight"),
                vec![n_head * v_head_dim, hidden],
                TypeRule::Matrix,
            );
            add(
                p("attn_qkv.weight"),
                vec![hidden, self.qkv_rows(layer) as u64],
                TypeRule::Matrix,
            );
            if self.is_swa(layer) {
                add(p("attn_sinks.weight"), vec![n_head], TypeRule::F32);
            }
            if self.is_moe(layer) {
                add(
                    p("ffn_gate_inp.weight"),
                    vec![hidden, experts],
                    TypeRule::F32,
                );
                add(p("exp_probs_b.bias"), vec![experts], TypeRule::F32);
                add(
                    p("ffn_gate_exps.weight"),
                    vec![hidden, expert_ff, experts],
                    TypeRule::Matrix,
                );
                add(
                    p("ffn_up_exps.weight"),
                    vec![hidden, expert_ff, experts],
                    TypeRule::Matrix,
                );
                add(
                    p("ffn_down_exps.weight"),
                    vec![expert_ff, hidden, experts],
                    TypeRule::Matrix,
                );
            } else {
                add(
                    p("ffn_gate.weight"),
                    vec![hidden, dense_ff],
                    TypeRule::Matrix,
                );
                add(p("ffn_up.weight"), vec![hidden, dense_ff], TypeRule::Matrix);
                add(
                    p("ffn_down.weight"),
                    vec![dense_ff, hidden],
                    TypeRule::Matrix,
                );
            }
            if self.is_nextn(layer) {
                add(p("layer_output_norm.weight"), vec![hidden], TypeRule::F32);
                add(
                    p("nextn.eh_proj.weight"),
                    vec![2 * hidden, hidden],
                    TypeRule::Matrix,
                );
                add(p("nextn.enorm.weight"), vec![hidden], TypeRule::F32);
                add(p("nextn.hnorm.weight"), vec![hidden], TypeRule::F32);
            }
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use loki_gguf::GgufBuilder;

    /// Tiny 2-layer geometry matching the committed reference golden fixture
    /// (full dense block 0, sliding MoE block 1, 5-token sliding span).
    pub(crate) fn synthetic_tiny_config() -> Mimo2Config {
        Mimo2Config {
            name: "tiny-mimo2".into(),
            n_vocab: 48,
            n_embd: 16,
            text_layers: 2,
            block_count: 2,
            nextn_layers: 0,
            n_head: 2,
            head_dim: 16,
            v_head_dim: 8,
            kv_full: 1,
            kv_swa: 2,
            n_ff_dense: 24,
            n_expert: 4,
            n_expert_used: 2,
            n_ff_expert: 12,
            context_length: 64,
            rms_eps: 1e-6,
            rope_theta: 1.0e7,
            rope_theta_swa: 1.0e4,
            rope_dim: 8,
            swa_prev: 4,
            swa_span: 5,
            value_scale: 0.707,
            gating_func: 2,
            layer_kinds: vec![LayerKind::Full, LayerKind::Sliding],
            moe_layers: vec![false, true],
            eos_token_id: 47,
            pad_token_id: 46,
            file_type: None,
            quantization_version: None,
        }
    }

    fn synthetic_gguf(
        extra: &[(&str, Value)],
        omit: Option<&str>,
        override_kv: Option<(&str, Value)>,
    ) -> GgufFile {
        let mut b = GgufBuilder::new();
        {
            let mut add = |k: &str, v: Value| {
                if omit == Some(k) {
                    return;
                }
                let v = match &override_kv {
                    Some((key, value)) if *key == k => value.clone(),
                    _ => v,
                };
                b.add_metadata(k, v);
            };
            add("general.architecture", Value::String(ARCH.into()));
            add("general.type", Value::String("model".into()));
            add("general.name", Value::String("MiMo V2.6 Flash MOPD".into()));
            add("general.file_type", Value::U32(12));
            add("general.quantization_version", Value::U32(2));
            add("general.sampling.top_p", Value::F32(0.95));
            add("general.sampling.temp", Value::F32(1.0));
            add("caliper.ablation", Value::String("ignored".into()));
            add("mimo2.block_count", Value::U32(BLOCK_COUNT as u32));
            add("mimo2.context_length", Value::U32(CONTEXT as u32));
            add("mimo2.embedding_length", Value::U32(HIDDEN_SIZE as u32));
            add("mimo2.feed_forward_length", Value::U32(DENSE_FF as u32));
            add("mimo2.attention.head_count", Value::U32(HEAD_COUNT as u32));
            add(
                "mimo2.attention.head_count_kv",
                Value::Array {
                    ty: 5,
                    values: (0..BLOCK_COUNT)
                        .map(|i| {
                            Value::I32(if FULL_ATTENTION_LAYERS.contains(&i) {
                                KV_FULL as i32
                            } else {
                                KV_SWA as i32
                            })
                        })
                        .collect(),
                },
            );
            add("mimo2.rope.freq_base", Value::F32(ROPE_THETA));
            add("mimo2.rope.freq_base_swa", Value::F32(ROPE_THETA_SWA));
            add("mimo2.expert_count", Value::U32(EXPERT_COUNT as u32));
            add("mimo2.expert_used_count", Value::U32(EXPERT_USED as u32));
            add("mimo2.expert_group_count", Value::U32(1));
            add("mimo2.expert_group_used_count", Value::U32(1));
            add(
                "mimo2.expert_gating_func",
                Value::U32(GATING_FUNC_SIGMOID as u32),
            );
            add("mimo2.attention.key_length", Value::U32(HEAD_DIM as u32));
            add(
                "mimo2.attention.value_length",
                Value::U32(V_HEAD_DIM as u32),
            );
            add(
                "mimo2.attention.sliding_window",
                Value::U32(SWA_PREV as u32),
            );
            add(
                "mimo2.attention.sliding_window_pattern",
                Value::Array {
                    ty: 4,
                    values: (0..BLOCK_COUNT)
                        .map(|i| {
                            Value::U32(if FULL_ATTENTION_LAYERS.contains(&i) {
                                0
                            } else {
                                1
                            })
                        })
                        .collect(),
                },
            );
            add(
                "mimo2.expert_feed_forward_length",
                Value::U32(EXPERT_FF as u32),
            );
            add("mimo2.rope.dimension_count", Value::U32(ROTARY_DIM as u32));
            add(
                "mimo2.attention.layer_norm_rms_epsilon",
                Value::F32(RMS_EPS),
            );
            add(
                "mimo2.attention.value_scale",
                Value::F32(0.7070000171661377),
            );
            add(
                "mimo2.nextn_predict_layers",
                Value::U32(NEXTN_LAYERS as u32),
            );
            add("tokenizer.ggml.model", Value::String("gpt2".into()));
            add("tokenizer.ggml.pre", Value::String("qwen2".into()));
            let mut tokens: Vec<Value> =
                (0..VOCAB_SIZE).map(|_| Value::String("x".into())).collect();
            tokens[PAD_TOKEN as usize] = Value::String("<|endoftext|>".into());
            tokens[IM_START_TOKEN as usize] = Value::String("<|im_start|>".into());
            tokens[EOS_TOKEN as usize] = Value::String("<|im_end|>".into());
            tokens[TOOL_CALL_TOKEN as usize] = Value::String("<tool_call>".into());
            tokens[TOOL_CALL_END_TOKEN as usize] = Value::String("</tool_call>".into());
            tokens[THINK_TOKEN as usize] = Value::String("<think>".into());
            tokens[THINK_END_TOKEN as usize] = Value::String("</think>".into());
            add(
                "tokenizer.ggml.tokens",
                Value::Array {
                    ty: 8,
                    values: tokens,
                },
            );
            add(
                "tokenizer.ggml.token_type",
                Value::Array {
                    ty: 5,
                    values: (0..VOCAB_SIZE)
                        .map(|i| {
                            Value::I32(if i >= 151_675 {
                                5
                            } else if i >= 151_669 {
                                4
                            } else if i >= 151_643 {
                                3
                            } else {
                                1
                            })
                        })
                        .collect(),
                },
            );
            add(
                "tokenizer.ggml.merges",
                Value::Array {
                    ty: 8,
                    values: (0..MERGE_COUNT)
                        .map(|_| Value::String("a b".into()))
                        .collect(),
                },
            );
            add("tokenizer.ggml.eos_token_id", Value::U32(EOS_TOKEN));
            add("tokenizer.ggml.padding_token_id", Value::U32(PAD_TOKEN));
            add("tokenizer.ggml.add_bos_token", Value::Bool(false));
            add("tokenizer.ggml.add_eos_token", Value::Bool(false));
            add("tokenizer.chat_template", Value::String("x".into()));
        }
        for (k, v) in extra {
            b.add_metadata(*k, v.clone());
        }
        let bytes = b.build().unwrap();
        GgufFile::from_bytes(bytes).unwrap()
    }

    /// Build synthetic metadata matching the implemented geometry and parse it.
    pub(crate) fn synthetic_config() -> Mimo2Config {
        let gguf = synthetic_gguf(&[], None, None);
        Mimo2Config::from_gguf(&gguf).unwrap()
    }

    #[test]
    fn rejects_non_model_metadata_and_other_architectures() {
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String(ARCH.into()));
        let bytes = b.build().unwrap();
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        match Mimo2Config::from_gguf(&gguf) {
            Err(EngineError::MissingMetadata(_)) => {}
            other => panic!("expected missing metadata, got {other:?}"),
        }
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("general.type", Value::String("model".into()));
        let bytes = b.build().unwrap();
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        assert!(matches!(
            Mimo2Config::from_gguf(&gguf),
            Err(EngineError::UnsupportedFeature(_))
        ));
    }

    #[test]
    fn accepts_benign_extra_metadata_and_missing_optional_metadata() {
        let gguf = synthetic_gguf(
            &[
                ("split.no", Value::U32(0)),
                ("split.count", Value::U32(2)),
                ("general.description", Value::String("split shard".into())),
                ("general.license", Value::String("mit".into())),
                (
                    "general.tags",
                    Value::Array {
                        ty: 8,
                        values: vec![],
                    },
                ),
                ("quantize.custom", Value::U32(1)),
            ],
            None,
            None,
        );
        let cfg = Mimo2Config::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.name, "MiMo V2.6 Flash MOPD");
        assert_eq!(cfg.file_type, Some(12));
        // Optional general/quantizer/tokenizer metadata may be absent.
        for key in [
            "general.name",
            "general.file_type",
            "general.quantization_version",
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_eos_token",
        ] {
            let gguf = synthetic_gguf(&[], Some(key), None);
            let cfg = Mimo2Config::from_gguf(&gguf).unwrap();
            if key == "general.name" {
                assert_eq!(cfg.name, ARCH);
            }
            if key == "general.file_type" {
                assert_eq!(cfg.file_type, None);
            }
            if key == "general.quantization_version" {
                assert_eq!(cfg.quantization_version, None);
            }
        }
        // A present non-boolean add_bos_token/add_eos_token value is invalid.
        let gguf = synthetic_gguf(
            &[],
            None,
            Some((
                "tokenizer.ggml.add_bos_token",
                Value::String("false".into()),
            )),
        );
        assert!(matches!(
            Mimo2Config::from_gguf(&gguf),
            Err(EngineError::InvalidMetadata { key, .. }) if key == "tokenizer.ggml.add_bos_token"
        ));
    }

    #[test]
    fn rejects_missing_required_and_corrupt_geometry_metadata() {
        for key in [
            "mimo2.block_count",
            "mimo2.expert_gating_func",
            "mimo2.attention.sliding_window_pattern",
            "mimo2.expert_feed_forward_length",
            "mimo2.attention.value_scale",
            "tokenizer.ggml.padding_token_id",
            "tokenizer.chat_template",
        ] {
            let gguf = synthetic_gguf(&[], Some(key), None);
            match Mimo2Config::from_gguf(&gguf) {
                Err(EngineError::MissingMetadata(k)) => assert_eq!(k, key),
                other => panic!("expected missing {key}, got {other:?}"),
            }
        }
        let gguf = synthetic_gguf(
            &[],
            None,
            Some(("general.type", Value::String("adapter".into()))),
        );
        assert!(matches!(
            Mimo2Config::from_gguf(&gguf),
            Err(EngineError::InvalidMetadata { .. })
        ));

        let wrong = |key: &str, value: Value| {
            let gguf = synthetic_gguf(&[], None, Some((key, value)));
            Mimo2Config::from_gguf(&gguf)
        };
        for (key, value) in [
            ("mimo2.block_count", Value::U32(50)),
            ("mimo2.nextn_predict_layers", Value::U32(2)),
            ("mimo2.embedding_length", Value::U32(2048)),
            ("mimo2.feed_forward_length", Value::U32(8192)),
            ("mimo2.attention.head_count", Value::U32(32)),
            ("mimo2.attention.key_length", Value::U32(128)),
            ("mimo2.attention.value_length", Value::U32(192)),
            ("mimo2.rope.freq_base", Value::F32(5.0e6)),
            ("mimo2.rope.freq_base_swa", Value::F32(1.0e6)),
            ("mimo2.rope.dimension_count", Value::U32(32)),
            // GGUF metadata stores 1e-6; the older published reference config
            // value 1e-5 is intentionally rejected.
            ("mimo2.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("mimo2.attention.value_scale", Value::F32(0.8)),
            ("mimo2.attention.sliding_window", Value::U32(64)),
            ("mimo2.expert_count", Value::U32(128)),
            ("mimo2.expert_used_count", Value::U32(4)),
            ("mimo2.expert_group_count", Value::U32(2)),
            ("mimo2.expert_group_used_count", Value::U32(2)),
            ("mimo2.expert_gating_func", Value::U32(1)),
            ("mimo2.expert_feed_forward_length", Value::U32(1024)),
            ("mimo2.context_length", Value::U32(262_144)),
            ("general.quantization_version", Value::U32(3)),
            ("tokenizer.ggml.model", Value::String("llama".into())),
            ("tokenizer.ggml.pre", Value::String("qwen4".into())),
            ("tokenizer.ggml.eos_token_id", Value::U32(151_643)),
            ("tokenizer.ggml.padding_token_id", Value::U32(151_645)),
            ("tokenizer.ggml.add_bos_token", Value::Bool(true)),
            ("tokenizer.ggml.add_eos_token", Value::Bool(true)),
        ] {
            match wrong(key, value) {
                Err(EngineError::UnsupportedFeature(msg)) => assert!(
                    msg.contains("mimo2")
                        || msg.contains("tokenizer")
                        || msg.contains("quantization"),
                    "unexpected rejection message for {key}: {msg}"
                ),
                other => panic!("expected geometry/tokenizer rejection for {key}, got {other:?}"),
            }
        }
        assert!(matches!(
            wrong("tokenizer.chat_template", Value::String(String::new())),
            Err(EngineError::InvalidMetadata { .. })
        ));
        match wrong("mimo2.embedding_length", Value::String("4096".into())) {
            Err(EngineError::InvalidMetadata { key, .. }) => {
                assert_eq!(key, "mimo2.embedding_length")
            }
            other => panic!("expected invalid metadata type, got {other:?}"),
        }

        // Schedule arrays: wrong length, wrong pattern, wrong KV heads.
        let gguf = synthetic_gguf(
            &[],
            None,
            Some((
                "mimo2.attention.sliding_window_pattern",
                Value::Array {
                    ty: 4,
                    values: (0..50).map(|_| Value::U32(1)).collect(),
                },
            )),
        );
        assert!(matches!(
            Mimo2Config::from_gguf(&gguf),
            Err(EngineError::UnsupportedFeature(_))
        ));
        let mut pattern: Vec<Value> = (0..BLOCK_COUNT)
            .map(|i| {
                Value::U32(if FULL_ATTENTION_LAYERS.contains(&i) {
                    0
                } else {
                    1
                })
            })
            .collect();
        pattern[6] = Value::U32(0);
        let gguf = synthetic_gguf(
            &[],
            None,
            Some((
                "mimo2.attention.sliding_window_pattern",
                Value::Array {
                    ty: 4,
                    values: pattern,
                },
            )),
        );
        assert!(matches!(
            Mimo2Config::from_gguf(&gguf),
            Err(EngineError::UnsupportedFeature(_))
        ));
        let mut kv: Vec<Value> = (0..BLOCK_COUNT)
            .map(|i| {
                Value::I32(if FULL_ATTENTION_LAYERS.contains(&i) {
                    KV_FULL as i32
                } else {
                    KV_SWA as i32
                })
            })
            .collect();
        kv[1] = Value::I32(KV_FULL as i32);
        let gguf = synthetic_gguf(
            &[],
            None,
            Some((
                "mimo2.attention.head_count_kv",
                Value::Array { ty: 5, values: kv },
            )),
        );
        assert!(matches!(
            Mimo2Config::from_gguf(&gguf),
            Err(EngineError::UnsupportedFeature(_))
        ));

        // Tokenizer inventory sizes and special token strings.
        let gguf = synthetic_gguf(
            &[],
            None,
            Some((
                "tokenizer.ggml.tokens",
                Value::Array {
                    ty: 8,
                    values: vec![Value::String("x".into()); VOCAB_SIZE - 1],
                },
            )),
        );
        assert!(matches!(
            Mimo2Config::from_gguf(&gguf),
            Err(EngineError::UnsupportedFeature(_))
        ));
        let gguf = synthetic_gguf(
            &[],
            None,
            Some((
                "tokenizer.ggml.merges",
                Value::Array {
                    ty: 8,
                    values: vec![Value::String("a b".into()); MERGE_COUNT - 1],
                },
            )),
        );
        assert!(matches!(
            Mimo2Config::from_gguf(&gguf),
            Err(EngineError::UnsupportedFeature(_))
        ));
        let mut tokens: Vec<Value> = (0..VOCAB_SIZE).map(|_| Value::String("x".into())).collect();
        tokens[THINK_END_TOKEN as usize] = Value::String("wrong".into());
        let gguf = synthetic_gguf(
            &[],
            None,
            Some((
                "tokenizer.ggml.tokens",
                Value::Array {
                    ty: 8,
                    values: tokens,
                },
            )),
        );
        assert!(matches!(
            Mimo2Config::from_gguf(&gguf),
            Err(EngineError::InvalidMetadata { .. })
        ));
    }

    #[test]
    fn rejects_unknown_architecture_namespaced_metadata() {
        // The GGUF header is authoritative and carries exactly the 22 keys in
        // REQUIRED_METADATA_KEYS (no `mimo2.vision.*` or other optional
        // architecture namespace keys); unknown `mimo2.*` keys are rejected.
        for key in ["mimo2.future_geometry_flag", "mimo2.vision.head_count"] {
            let gguf = synthetic_gguf(&[(key, Value::Bool(true))], None, None);
            match Mimo2Config::from_gguf(&gguf) {
                Err(EngineError::UnsupportedFeature(msg)) => assert!(msg.contains(key)),
                other => panic!("expected unknown architecture key rejection, got {other:?}"),
            }
        }
    }

    #[test]
    fn tensor_range_validation_rejects_truncated_and_overflowing_ranges() {
        assert!(validate_tensor_range("w", 100, 50, 200, 400).is_ok());
        assert!(validate_tensor_range("w", 100, 50, 250, 400).is_ok());
        match validate_tensor_range("truncated", 100, 50, 251, 400) {
            Err(EngineError::InvalidMetadata { key, reason }) => {
                assert_eq!(key, "tensor 'truncated'");
                assert!(reason.contains("needs 251 bytes"));
                assert!(reason.contains("only 250 bytes available"));
                assert!(reason.contains("400-byte file"));
            }
            other => panic!("expected truncated range error, got {other:?}"),
        }
        assert!(matches!(
            validate_tensor_range("before_data", 100, 0, 10, 50),
            Err(EngineError::InvalidMetadata { .. })
        ));
        assert!(matches!(
            validate_tensor_range("overflow_offset", u64::MAX, 1, 1, u64::MAX),
            Err(EngineError::InvalidMetadata { .. })
        ));
        assert!(matches!(
            validate_tensor_range("overflow_end", 0, u64::MAX, 1, u64::MAX),
            Err(EngineError::InvalidMetadata { .. })
        ));
    }

    #[test]
    fn expected_tensor_table_has_the_validated_inventory() {
        let cfg = synthetic_config();
        assert_eq!(cfg.block_count, 51);
        assert_eq!(cfg.text_layers, 48);
        assert_eq!(cfg.kv_heads(0), 4);
        assert_eq!(cfg.kv_heads(1), 8);
        assert_eq!(cfg.kv_heads(47), 4);
        assert_eq!(cfg.kv_heads(48), 8);
        assert_eq!(cfg.qkv_layout(0), (12288, 768, 512));
        assert_eq!(cfg.qkv_rows(0), 13568);
        assert_eq!(cfg.qkv_layout(1), (12288, 1536, 1024));
        assert_eq!(cfg.qkv_rows(1), 14848);
        assert!(cfg.is_full(0) && cfg.is_full(5) && !cfg.is_full(1));
        assert!(cfg.is_swa(46) && cfg.is_swa(48) && cfg.is_swa(50));
        assert!(!cfg.is_moe(0) && cfg.is_moe(1) && cfg.is_moe(47));
        assert!(!cfg.is_moe(48) && !cfg.is_moe(49) && !cfg.is_moe(50));
        assert!(cfg.is_nextn(48) && cfg.is_nextn(50) && !cfg.is_nextn(47));
        assert_eq!(cfg.swa_prev, 128);
        assert_eq!(cfg.swa_span, 129);
        assert_eq!(cfg.eos_token_id, 151_645);
        assert_eq!(cfg.pad_token_id, 151_643);

        let table = cfg.expected_tensors();
        assert_eq!(table.len(), 508);
        let summary = cfg.summary();
        assert_eq!(summary.hidden_size, 4096);
        assert_eq!(summary.vocab_size, 152_576);
        assert_eq!(summary.text_layers, 48);
        assert_eq!(summary.nextn_blocks, 3);
        assert_eq!(summary.dense_layers, 4);
        assert_eq!(summary.moe_layers, 47);
        assert_eq!(summary.full_attention_layers, 9);
        assert_eq!(summary.sliding_attention_layers, 42);
        assert_eq!(summary.kv_heads_full, 4);
        assert_eq!(summary.kv_heads_swa, 8);
        assert_eq!(summary.head_dim, 192);
        assert_eq!(summary.v_head_dim, 128);
        assert_eq!(summary.rotary_dim, 64);
        assert_eq!(summary.experts, 256);
        assert_eq!(summary.experts_per_token, 8);
        assert_eq!(summary.expert_ff, 2048);
        assert_eq!(summary.dense_ff, 16_384);
        assert!(!summary.shared_expert);
        assert_eq!(summary.sliding_window_prev, 128);
        assert_eq!(summary.gating, "sigmoid");
        assert!((summary.value_scale - 0.707).abs() < 1e-6);
        assert_eq!(summary.context_length, 1_048_576);

        let mc = cfg.to_model_config();
        assert_eq!(mc.arch, "mimo2");
        assert_eq!(mc.n_layer, 48);
        assert_eq!(mc.n_head, 64);
        assert_eq!(mc.n_head_kv, 4);
        assert_eq!(mc.key_len, 192);
        assert_eq!(mc.value_len, 128);
        assert_eq!(mc.n_ff, 2048);
        assert_eq!(mc.n_expert, 256);
        assert_eq!(mc.n_expert_used, 8);
        assert_eq!(mc.rope_dim, 64);
        assert_eq!(mc.context_length, 1_048_576);

        // Tiny layout: 2 text layers (full dense + sliding MoE), no NextN.
        let tiny = synthetic_tiny_config();
        assert_eq!(tiny.expected_tensors().len(), 20);
        assert_eq!(tiny.qkv_layout(0), (32, 16, 8));
        assert_eq!(tiny.qkv_rows(0), 56);
        assert_eq!(tiny.qkv_layout(1), (32, 32, 16));
        assert_eq!(tiny.qkv_rows(1), 80);
    }
}
