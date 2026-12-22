//! Metadata and tensor-layout validation for the MiniMax-M3.1-Flash
//! (`minimaxm31_sakura`) architecture implemented on the CPU backend.

use std::collections::{BTreeMap, BTreeSet};

use loki_gguf::{GgmlType, GgufFile, TensorInfo, Value};
use serde::{Deserialize, Serialize};

use crate::config::{ModelConfig, RopeScaling};
use crate::EngineError;

pub const ARCH: &str = "minimaxm31_sakura";
pub const METADATA_PREFIX: &str = "minimax-m3.";
/// Default context capacity when the caller does not request one.
pub const DEFAULT_CONTEXT_CAP: usize = 8192;
/// Default CPU raw-expert cache budget in MiB (32 GiB).
pub const DEFAULT_EXPERT_CACHE_MIB: u64 = 32 * 1024;
/// Upper bound accepted for `--moe-expert-cache-mib` (256 GiB).
pub const MAX_EXPERT_CACHE_MIB: u64 = 256 * 1024;
/// Maximum state bytes per sequence slot (64 GiB).
pub const MAX_STATE_BYTES: u64 = 64 * 1024 * 1024 * 1024;
/// Maximum supported per-slot context capacity for the CPU runner (32K tokens).
pub const MAX_CONTEXT_CAP: usize = 32768;
/// Routed-expert normalization sum clamp (2^-14).
pub const MOE_NORM_MIN_SUM: f32 = 6.103_515_625e-5;
/// SwiGLU-OAI clamp and sigmoid slope.
pub const SWIGLU_LIMIT: f32 = 7.0;
pub const SWIGLU_ALPHA: f32 = 1.702;

/// Required `minimax-m3.*` metadata keys (25).
const REQUIRED_ARCH_KEYS: &[&str] = &[
    "minimax-m3.block_count",
    "minimax-m3.context_length",
    "minimax-m3.embedding_length",
    "minimax-m3.feed_forward_length",
    "minimax-m3.attention.head_count",
    "minimax-m3.attention.head_count_kv",
    "minimax-m3.attention.key_length",
    "minimax-m3.attention.value_length",
    "minimax-m3.attention.layer_norm_rms_epsilon",
    "minimax-m3.rope.freq_base",
    "minimax-m3.rope.dimension_count",
    "minimax-m3.expert_count",
    "minimax-m3.expert_used_count",
    "minimax-m3.expert_gating_func",
    "minimax-m3.expert_feed_forward_length",
    "minimax-m3.expert_shared_count",
    "minimax-m3.expert_weights_scale",
    "minimax-m3.expert_weights_norm",
    "minimax-m3.leading_dense_block_count",
    "minimax-m3.attention.indexer.head_count",
    "minimax-m3.attention.indexer.key_length",
    "minimax-m3.attention.indexer.top_k",
    "minimax-m3.attention.indexer.block_size",
    "minimax-m3.attention.indexer.local_blocks",
    "minimax-m3.attention.indexer.first_layer",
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

fn req_u64(gguf: &GgufFile, key: &str) -> Result<u64, EngineError> {
    req_key(gguf, key)?
        .as_u64()
        .ok_or_else(|| invalid(key, "expected a non-negative integer"))
}

fn req_usize(gguf: &GgufFile, key: &str) -> Result<usize, EngineError> {
    let value = req_u64(gguf, key)?;
    usize::try_from(value).map_err(|_| invalid(key, "value does not fit in usize"))
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32, EngineError> {
    req_key(gguf, key)?
        .as_f32()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(key, "expected a finite number"))
}

fn req_bool(gguf: &GgufFile, key: &str) -> Result<bool, EngineError> {
    req_key(gguf, key)?
        .as_bool()
        .ok_or_else(|| invalid(key, "expected a boolean"))
}

/// Checked product of two GGUF-derived dimensions; overflow is reported as
/// invalid metadata instead of panicking or wrapping.
fn checked_dim_product(key: &str, a: usize, b: usize) -> Result<usize, EngineError> {
    a.checked_mul(b).ok_or_else(|| {
        invalid(
            key,
            format!("derived dimension overflow ({a} * {b} does not fit in usize)"),
        )
    })
}

fn dim_to_u64(key: &str, value: usize) -> Result<u64, EngineError> {
    u64::try_from(value).map_err(|_| invalid(key, format!("dimension {value} does not fit in u64")))
}

/// One parsed and validated MiniMax-M3 configuration.
#[derive(Debug, Clone)]
pub struct MinimaxM3Config {
    pub name: String,
    pub n_vocab: usize,
    pub n_layer: usize,
    pub context_length: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_gating_func: u32,
    pub n_ff_expert: usize,
    pub n_expert_shared: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub leading_dense_blocks: usize,
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub indexer_block_size: usize,
    pub indexer_local_blocks: usize,
    pub indexer_first_layer: usize,
    pub file_type: Option<u32>,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub unk_token_id: u32,
    pub sharded: bool,
}

/// Condensed architecture summary included in engine model info.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinimaxM3Summary {
    pub dense_layers: usize,
    pub sparse_layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub experts: usize,
    pub experts_per_token: usize,
    pub shared_expert: bool,
    pub indexer_heads: usize,
    pub indexer_block_size: usize,
    pub indexer_topk_blocks: usize,
    pub indexer_local_blocks: usize,
    pub rope_dim: usize,
    pub context_length: usize,
    pub kv_state_bytes_per_token: usize,
    pub expert_cache_mib: u64,
    pub sharded: bool,
}

impl MinimaxM3Config {
    /// Parse and strictly validate the architecture metadata and tokenizer
    /// descriptors. Geometry is parameterized (used by tiny synthetic fixtures);
    /// semantic invariants and unsupported feature flags are rejected.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        let arch = gguf
            .architecture()
            .ok_or_else(|| EngineError::MissingMetadata("general.architecture".into()))?;
        if arch != ARCH {
            return Err(unsupported(format!(
                "architecture '{arch}' is not the implemented '{ARCH}' geometry"
            )));
        }
        if gguf.get_str("general.type") != Some("model") {
            return Err(invalid("general.type", "expected \"model\""));
        }
        let required: BTreeSet<&str> = REQUIRED_ARCH_KEYS.iter().copied().collect();
        if required.len() != 25 {
            return Err(EngineError::Inference(
                "minimaxm3 metadata validation table is inconsistent".into(),
            ));
        }
        for key in &required {
            if !gguf.metadata().contains_key(*key) {
                return Err(EngineError::MissingMetadata((*key).to_string()));
            }
        }
        for key in gguf.metadata().keys() {
            if key.starts_with(METADATA_PREFIX) && !required.contains(key.as_str()) {
                return Err(unsupported(format!(
                    "unknown metadata key '{key}': refusing an unrecognized architecture key that may affect geometry or semantics"
                )));
            }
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

        let n_layer = req_usize(gguf, "minimax-m3.block_count")?;
        if n_layer == 0 {
            return Err(invalid("minimax-m3.block_count", "must be positive"));
        }
        let context_length = req_usize(gguf, "minimax-m3.context_length")?;
        if context_length == 0 {
            return Err(invalid("minimax-m3.context_length", "must be positive"));
        }
        let n_embd = req_usize(gguf, "minimax-m3.embedding_length")?;
        if n_embd == 0 {
            return Err(invalid("minimax-m3.embedding_length", "must be positive"));
        }
        let n_ff = req_usize(gguf, "minimax-m3.feed_forward_length")?;
        if n_ff == 0 {
            return Err(invalid(
                "minimax-m3.feed_forward_length",
                "must be positive",
            ));
        }
        let n_head = req_usize(gguf, "minimax-m3.attention.head_count")?;
        let n_head_kv = req_usize(gguf, "minimax-m3.attention.head_count_kv")?;
        if n_head == 0 || n_head_kv == 0 {
            return Err(invalid(
                "minimax-m3.attention.head_count",
                "head counts must be positive",
            ));
        }
        if n_head % n_head_kv != 0 {
            return Err(unsupported(format!(
                "minimax-m3.attention.head_count = {n_head} is not divisible by head_count_kv = {n_head_kv}"
            )));
        }
        let head_dim = req_usize(gguf, "minimax-m3.attention.key_length")?;
        let value_dim = req_usize(gguf, "minimax-m3.attention.value_length")?;
        if head_dim == 0 || value_dim == 0 {
            return Err(invalid(
                "minimax-m3.attention.key_length",
                "key/value lengths must be positive",
            ));
        }
        if head_dim != value_dim {
            return Err(unsupported(format!(
                "minimax-m3: key_length {head_dim} != value_length {value_dim}; only equal head dimensions are supported"
            )));
        }
        let rms_eps = req_f32(gguf, "minimax-m3.attention.layer_norm_rms_epsilon")?;
        if rms_eps <= 0.0 {
            return Err(invalid(
                "minimax-m3.attention.layer_norm_rms_epsilon",
                "must be positive",
            ));
        }
        let rope_theta = req_f32(gguf, "minimax-m3.rope.freq_base")?;
        if rope_theta <= 0.0 {
            return Err(invalid("minimax-m3.rope.freq_base", "must be positive"));
        }
        let rope_dim = req_usize(gguf, "minimax-m3.rope.dimension_count")?;
        if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > head_dim {
            return Err(unsupported(format!(
                "minimax-m3.rope.dimension_count = {rope_dim}; expected an even value in 1..={head_dim}"
            )));
        }

        let n_expert = req_usize(gguf, "minimax-m3.expert_count")?;
        let n_expert_used = req_usize(gguf, "minimax-m3.expert_used_count")?;
        if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
            return Err(invalid(
                "minimax-m3.expert_used_count",
                "expert counts must be positive and expert_used_count <= expert_count",
            ));
        }
        if n_expert > u8::MAX as usize + 1 || n_layer > u8::MAX as usize {
            return Err(unsupported(
                "minimax-m3: more than 256 experts or 255 layers is not supported",
            ));
        }
        let expert_gating_func = u32::try_from(req_u64(gguf, "minimax-m3.expert_gating_func")?)
            .map_err(|_| invalid("minimax-m3.expert_gating_func", "value too large"))?;
        if expert_gating_func != 2 {
            return Err(unsupported(format!(
                "minimax-m3.expert_gating_func = {expert_gating_func}; only 2 (sigmoid) is supported"
            )));
        }
        let n_ff_expert = req_usize(gguf, "minimax-m3.expert_feed_forward_length")?;
        if n_ff_expert == 0 {
            return Err(invalid(
                "minimax-m3.expert_feed_forward_length",
                "must be positive",
            ));
        }
        let n_expert_shared = req_usize(gguf, "minimax-m3.expert_shared_count")?;
        if n_expert_shared != 1 {
            return Err(unsupported(format!(
                "minimax-m3.expert_shared_count = {n_expert_shared}; only 1 shared expert is supported"
            )));
        }
        let expert_weights_scale = req_f32(gguf, "minimax-m3.expert_weights_scale")?;
        if expert_weights_scale <= 0.0 {
            return Err(invalid(
                "minimax-m3.expert_weights_scale",
                "must be positive",
            ));
        }
        let expert_weights_norm = req_bool(gguf, "minimax-m3.expert_weights_norm")?;
        if !expert_weights_norm {
            return Err(unsupported(
                "minimax-m3.expert_weights_norm = false; only normalized expert weights are supported",
            ));
        }
        let leading_dense_blocks = req_usize(gguf, "minimax-m3.leading_dense_block_count")?;
        if leading_dense_blocks > n_layer {
            return Err(invalid(
                "minimax-m3.leading_dense_block_count",
                "exceeds block_count",
            ));
        }

        let indexer_heads = req_usize(gguf, "minimax-m3.attention.indexer.head_count")?;
        let indexer_head_dim = req_usize(gguf, "minimax-m3.attention.indexer.key_length")?;
        if indexer_heads == 0 || indexer_head_dim == 0 {
            return Err(invalid(
                "minimax-m3.attention.indexer.head_count",
                "indexer geometry must be positive",
            ));
        }
        if indexer_heads != n_head_kv {
            return Err(unsupported(format!(
                "minimax-m3.attention.indexer.head_count = {indexer_heads}; expected head_count_kv = {n_head_kv} (one indexer head per KV head)"
            )));
        }
        if rope_dim > indexer_head_dim {
            return Err(unsupported(format!(
                "minimax-m3.rope.dimension_count = {rope_dim} exceeds indexer key length {indexer_head_dim}"
            )));
        }
        let indexer_top_k = req_usize(gguf, "minimax-m3.attention.indexer.top_k")?;
        let indexer_block_size = req_usize(gguf, "minimax-m3.attention.indexer.block_size")?;
        let indexer_local_blocks = req_usize(gguf, "minimax-m3.attention.indexer.local_blocks")?;
        if indexer_top_k == 0 || indexer_block_size == 0 {
            return Err(invalid(
                "minimax-m3.attention.indexer.top_k",
                "top_k and block_size must be positive",
            ));
        }
        if indexer_local_blocks > indexer_top_k {
            return Err(unsupported(format!(
                "minimax-m3.attention.indexer.local_blocks = {indexer_local_blocks} exceeds top_k = {indexer_top_k}"
            )));
        }
        let indexer_first_layer = req_usize(gguf, "minimax-m3.attention.indexer.first_layer")?;
        if indexer_first_layer != 0 {
            return Err(unsupported(format!(
                "minimax-m3.attention.indexer.first_layer = {indexer_first_layer}; only 0 (MSA indexed attention on every layer) is supported"
            )));
        }

        // Validate every derived dimension product with checked arithmetic so
        // malformed metadata cannot overflow later geometry/layout calculations.
        let _ = checked_dim_product("minimax-m3.attention.head_count", n_head, head_dim)?;
        let _ = checked_dim_product("minimax-m3.attention.head_count_kv", n_head_kv, head_dim)?;
        let _ = checked_dim_product(
            "minimax-m3.attention.indexer.head_count",
            indexer_heads,
            indexer_head_dim,
        )?;
        let _ = checked_dim_product(
            "minimax-m3.expert_feed_forward_length",
            n_ff_expert,
            n_expert_shared,
        )?;

        // Tokenizer descriptors (encode/decode lives in loki-tokenizer).
        if gguf.get_str("tokenizer.ggml.model") != Some("gpt2") {
            return Err(unsupported("minimax-m3: tokenizer.ggml.model must be gpt2"));
        }
        if gguf.get_str("tokenizer.ggml.pre") != Some("minimax-m2") {
            return Err(unsupported(
                "minimax-m3: tokenizer.ggml.pre must be minimax-m2",
            ));
        }
        match gguf.get("tokenizer.ggml.normalizer.nfc") {
            Some(v) if v.as_bool() == Some(true) => {}
            Some(_) => {
                return Err(unsupported(
                    "minimax-m3: tokenizer.ggml.normalizer.nfc must be true",
                ))
            }
            None => {
                return Err(EngineError::MissingMetadata(
                    "tokenizer.ggml.normalizer.nfc".into(),
                ))
            }
        }
        match gguf.get("tokenizer.ggml.clean_spaces") {
            Some(v) if v.as_bool() == Some(false) => {}
            Some(_) => {
                return Err(unsupported(
                    "minimax-m3: tokenizer.ggml.clean_spaces must be false",
                ))
            }
            None => {
                return Err(EngineError::MissingMetadata(
                    "tokenizer.ggml.clean_spaces".into(),
                ))
            }
        }
        let tokens = req_key(gguf, "tokenizer.ggml.tokens")?
            .as_array()
            .ok_or_else(|| invalid("tokenizer.ggml.tokens", "expected a string array"))?;
        let n_vocab = tokens.len();
        if n_vocab == 0 {
            return Err(invalid("tokenizer.ggml.tokens", "must not be empty"));
        }
        let read_token_id = |key: &str| -> Result<u32, EngineError> {
            let raw = gguf
                .get(key)
                .ok_or_else(|| EngineError::MissingMetadata(key.to_string()))?;
            let id = match raw {
                Value::Array { values, .. } => values
                    .first()
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| invalid(key, "expected a token id"))?,
                other => other
                    .as_u64()
                    .ok_or_else(|| invalid(key, "expected a token id"))?,
            };
            let id = u32::try_from(id).map_err(|_| invalid(key, "token id out of range"))?;
            if id as usize >= n_vocab {
                return Err(invalid(
                    key,
                    format!("token id {id} is outside the vocabulary ({n_vocab})"),
                ));
            }
            Ok(id)
        };
        let bos_token_id = read_token_id("tokenizer.ggml.bos_token_id")?;
        let eos_token_id = read_token_id("tokenizer.ggml.eos_token_id")?;
        let pad_token_id = read_token_id("tokenizer.ggml.padding_token_id")?;
        let unk_token_id = match gguf.get("tokenizer.ggml.unknown_token_id") {
            Some(_) => read_token_id("tokenizer.ggml.unknown_token_id")?,
            None => eos_token_id,
        };
        let template = gguf
            .get_str("tokenizer.chat_template")
            .ok_or_else(|| EngineError::MissingMetadata("tokenizer.chat_template".into()))?;
        if template.is_empty() {
            return Err(invalid("tokenizer.chat_template", "must not be empty"));
        }

        Ok(Self {
            name,
            n_vocab,
            n_layer,
            context_length,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            value_dim,
            rms_eps,
            rope_theta,
            rope_dim,
            n_expert,
            n_expert_used,
            expert_gating_func,
            n_ff_expert,
            n_expert_shared,
            expert_weights_scale,
            expert_weights_norm,
            leading_dense_blocks,
            indexer_heads,
            indexer_head_dim,
            indexer_top_k,
            indexer_block_size,
            indexer_local_blocks,
            indexer_first_layer,
            file_type,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            unk_token_id,
            sharded: gguf.is_sharded(),
        })
    }

    pub fn q_dim(&self) -> usize {
        self.n_head.saturating_mul(self.head_dim)
    }

    pub fn kv_dim(&self) -> usize {
        self.n_head_kv.saturating_mul(self.head_dim)
    }

    pub fn indexer_q_dim(&self) -> usize {
        self.indexer_heads.saturating_mul(self.indexer_head_dim)
    }

    pub fn is_dense_layer(&self, layer: usize) -> bool {
        layer < self.leading_dense_blocks
    }

    /// State bytes needed for one routed expert across all MoE layers.
    pub fn state_bytes(&self, capacity: usize) -> Option<usize> {
        let per_layer_token = 2usize
            .checked_mul(self.n_head_kv)?
            .checked_mul(self.head_dim)?
            .checked_mul(2)? // K + V stored as f16
            .checked_add(self.indexer_head_dim.checked_mul(4)?)?; // idx key f32
        let per_token = per_layer_token.checked_mul(self.n_layer)?;
        per_token.checked_mul(capacity)
    }

    pub fn kv_state_bytes_per_token(&self) -> usize {
        self.state_bytes(1).unwrap_or(usize::MAX)
    }

    /// Validate that `capacity` fits the CPU state budget.
    pub fn validate_capacity(&self, capacity: usize) -> Result<usize, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "minimaxm3 context capacity must be positive".into(),
            ));
        }
        if capacity > MAX_CONTEXT_CAP {
            return Err(EngineError::Inference(format!(
                "minimaxm3 context capacity {capacity} exceeds the supported CPU limit of {MAX_CONTEXT_CAP} tokens per slot"
            )));
        }
        let bytes = self.state_bytes(capacity).ok_or_else(|| {
            EngineError::Inference(format!(
                "minimaxm3 state size overflow for context capacity {capacity}"
            ))
        })?;
        if bytes as u64 > MAX_STATE_BYTES {
            return Err(EngineError::Inference(format!(
                "minimaxm3 state needs {bytes} bytes for {capacity} positions, exceeding the 64 GiB per-slot state cap"
            )));
        }
        // RAM-aware guard: reject state that would exceed the safe anonymous
        // host-state budget on this machine (for example 32K state on 12 GB).
        crate::memory::check_host_state_budget(
            &crate::memory::HostMemory::cached(),
            false,
            bytes as u64,
            &format!("minimaxm3 state at {capacity} tokens"),
        )
        .map_err(EngineError::Inference)?;
        Ok(bytes)
    }

    pub fn summary(&self, expert_cache_mib: u64) -> MinimaxM3Summary {
        MinimaxM3Summary {
            dense_layers: self.leading_dense_blocks,
            sparse_layers: self.n_layer - self.leading_dense_blocks,
            hidden: self.n_embd,
            vocab: self.n_vocab,
            experts: self.n_expert,
            experts_per_token: self.n_expert_used,
            shared_expert: self.n_expert_shared > 0,
            indexer_heads: self.indexer_heads,
            indexer_block_size: self.indexer_block_size,
            indexer_topk_blocks: self.indexer_top_k,
            indexer_local_blocks: self.indexer_local_blocks,
            rope_dim: self.rope_dim,
            context_length: self.context_length,
            kv_state_bytes_per_token: self.kv_state_bytes_per_token(),
            expert_cache_mib,
            sharded: self.sharded,
        }
    }

    /// Build the generic engine configuration view used by shared code paths.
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
            value_len: self.value_dim,
            rms_eps: self.rms_eps,
            context_length: self.context_length,
            rope_freq_base: self.rope_theta,
            rope_dim: self.rope_dim,
            rope_scaling: RopeScaling::None,
            n_expert: self.n_expert,
            n_expert_used: self.n_expert_used,
            n_ff_expert: self.n_ff_expert,
            logit_scale: None,
            final_logit_softcap: None,
            file_type: self.file_type,
        }
    }

    /// Validate every expected tensor name, shape and storage type exactly.
    pub fn validate_tensors(&self, gguf: &GgufFile) -> Result<(), EngineError> {
        let expected = self.expected_tensors()?;
        let mut seen = BTreeSet::new();
        for info in gguf.tensors() {
            let Some((dims, rule)) = expected.get(&info.name) else {
                return Err(unsupported(format!(
                    "unexpected tensor '{}': only the implemented MiniMax-M3.1 layout is supported",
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
            let ok = match rule {
                TypeRule::Exact(ty) => info.ty == *ty,
                TypeRule::Supported => info.ty.is_supported(),
            };
            if !ok {
                return Err(EngineError::UnsupportedTensorType {
                    name: info.name.clone(),
                    ty: format!("{:?}", info.ty),
                });
            }
            validate_tensor_layout(info)?;
            seen.insert(info.name.clone());
        }
        for name in expected.keys() {
            if !seen.contains(name) {
                return Err(EngineError::MissingTensor(name.clone()));
            }
        }
        let dense_tensors = self
            .leading_dense_blocks
            .checked_mul(3)
            .ok_or_else(|| unsupported("minimax-m3: leading dense tensor count overflow"))?;
        let moe_layers = self
            .n_layer
            .checked_sub(self.leading_dense_blocks)
            .ok_or_else(|| {
                invalid(
                    "minimax-m3.leading_dense_block_count",
                    "exceeds block_count",
                )
            })?;
        let moe_tensors = moe_layers
            .checked_mul(8)
            .ok_or_else(|| unsupported("minimax-m3: MoE tensor count overflow"))?;
        let layer_tensors = self
            .n_layer
            .checked_mul(12)
            .ok_or_else(|| unsupported("minimax-m3: layer tensor count overflow"))?;
        let expected_count = 3usize
            .checked_add(layer_tensors)
            .and_then(|v| v.checked_add(dense_tensors))
            .and_then(|v| v.checked_add(moe_tensors))
            .ok_or_else(|| unsupported("minimax-m3: total tensor count overflow"))?;
        if seen.len() != expected_count {
            return Err(unsupported(format!(
                "validated {} tensors; expected {expected_count} for the implemented layout",
                seen.len()
            )));
        }
        // Routed expert tensors must split evenly into per-expert byte ranges.
        let experts = u64::try_from(self.n_expert)
            .map_err(|_| unsupported("minimax-m3: expert count does not fit in u64"))?;
        if experts == 0 {
            return Err(invalid("minimax-m3.expert_count", "must be positive"));
        }
        for layer in self.leading_dense_blocks..self.n_layer {
            for name in [
                format!("blk.{layer}.ffn_gate_exps.weight"),
                format!("blk.{layer}.ffn_up_exps.weight"),
                format!("blk.{layer}.ffn_down_exps.weight"),
            ] {
                let info = gguf
                    .tensor(&name)
                    .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
                if info.byte_len % experts != 0 {
                    return Err(unsupported(format!(
                        "tensor '{name}' has {} bytes, not divisible into {experts} expert slices",
                        info.byte_len
                    )));
                }
            }
        }
        Ok(())
    }

    fn expected_tensors(&self) -> Result<BTreeMap<String, (Vec<u64>, TypeRule)>, EngineError> {
        let mut out = BTreeMap::new();
        let hidden = dim_to_u64("minimax-m3.embedding_length", self.n_embd)?;
        let vocab = dim_to_u64("tokenizer.ggml.tokens", self.n_vocab)?;
        let f32t = TypeRule::Exact(GgmlType::F32);
        let supported = TypeRule::Supported;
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
            supported,
        );
        add(
            &mut out,
            "output.weight".into(),
            vec![hidden, vocab],
            supported,
        );
        add(
            &mut out,
            "output_norm.weight".into(),
            vec![hidden],
            f32t.clone(),
        );

        let q_rows = dim_to_u64(
            "minimax-m3.attention.head_count",
            checked_dim_product(
                "minimax-m3.attention.head_count",
                self.n_head,
                self.head_dim,
            )?,
        )?;
        let kv_rows = dim_to_u64(
            "minimax-m3.attention.head_count_kv",
            checked_dim_product(
                "minimax-m3.attention.head_count_kv",
                self.n_head_kv,
                self.head_dim,
            )?,
        )?;
        let idx_q_rows = dim_to_u64(
            "minimax-m3.attention.indexer.head_count",
            checked_dim_product(
                "minimax-m3.attention.indexer.head_count",
                self.indexer_heads,
                self.indexer_head_dim,
            )?,
        )?;
        let idx_rows = dim_to_u64(
            "minimax-m3.attention.indexer.key_length",
            self.indexer_head_dim,
        )?;
        let ff = dim_to_u64("minimax-m3.feed_forward_length", self.n_ff)?;
        let ff_exp = dim_to_u64("minimax-m3.expert_feed_forward_length", self.n_ff_expert)?;
        let shared = dim_to_u64(
            "minimax-m3.expert_feed_forward_length",
            checked_dim_product(
                "minimax-m3.expert_feed_forward_length",
                self.n_ff_expert,
                self.n_expert_shared,
            )?,
        )?;
        let experts = dim_to_u64("minimax-m3.expert_count", self.n_expert)?;
        let head_dim = dim_to_u64("minimax-m3.attention.key_length", self.head_dim)?;

        for layer in 0..self.n_layer {
            let p = |s: &str| format!("blk.{layer}.{s}");
            add(&mut out, p("attn_norm.weight"), vec![hidden], f32t.clone());
            add(&mut out, p("ffn_norm.weight"), vec![hidden], f32t.clone());
            add(
                &mut out,
                p("attn_q.weight"),
                vec![hidden, q_rows],
                supported,
            );
            add(
                &mut out,
                p("attn_k.weight"),
                vec![hidden, kv_rows],
                supported,
            );
            add(
                &mut out,
                p("attn_v.weight"),
                vec![hidden, kv_rows],
                supported,
            );
            add(
                &mut out,
                p("attn_output.weight"),
                vec![q_rows, hidden],
                supported,
            );
            add(
                &mut out,
                p("attn_q_norm.weight"),
                vec![head_dim],
                f32t.clone(),
            );
            add(
                &mut out,
                p("attn_k_norm.weight"),
                vec![head_dim],
                f32t.clone(),
            );
            add(
                &mut out,
                p("indexer.q_proj.weight"),
                vec![hidden, idx_q_rows],
                f32t.clone(),
            );
            add(
                &mut out,
                p("indexer.k_proj.weight"),
                vec![hidden, idx_rows],
                f32t.clone(),
            );
            add(
                &mut out,
                p("indexer.q_norm.weight"),
                vec![idx_rows],
                f32t.clone(),
            );
            add(
                &mut out,
                p("indexer.k_norm.weight"),
                vec![idx_rows],
                f32t.clone(),
            );
            if self.is_dense_layer(layer) {
                add(&mut out, p("ffn_gate.weight"), vec![hidden, ff], supported);
                add(&mut out, p("ffn_up.weight"), vec![hidden, ff], supported);
                add(&mut out, p("ffn_down.weight"), vec![ff, hidden], supported);
            } else {
                add(
                    &mut out,
                    p("ffn_gate_inp.weight"),
                    vec![hidden, experts],
                    f32t.clone(),
                );
                add(&mut out, p("exp_probs_b.bias"), vec![experts], f32t.clone());
                add(
                    &mut out,
                    p("ffn_gate_exps.weight"),
                    vec![hidden, ff_exp, experts],
                    supported,
                );
                add(
                    &mut out,
                    p("ffn_up_exps.weight"),
                    vec![hidden, ff_exp, experts],
                    supported,
                );
                add(
                    &mut out,
                    p("ffn_down_exps.weight"),
                    vec![ff_exp, hidden, experts],
                    supported,
                );
                add(
                    &mut out,
                    p("ffn_gate_shexp.weight"),
                    vec![hidden, shared],
                    supported,
                );
                add(
                    &mut out,
                    p("ffn_up_shexp.weight"),
                    vec![hidden, shared],
                    supported,
                );
                add(
                    &mut out,
                    p("ffn_down_shexp.weight"),
                    vec![shared, hidden],
                    supported,
                );
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy)]
enum TypeRule {
    Exact(GgmlType),
    Supported,
}

fn validate_tensor_layout(info: &TensorInfo) -> Result<(), EngineError> {
    if info.ty == GgmlType::F32 {
        if info.byte_len != info.numel.saturating_mul(4) {
            return Err(EngineError::Inference(format!(
                "tensor '{}' has {} bytes but {} f32 values",
                info.name, info.byte_len, info.numel
            )));
        }
        return Ok(());
    }
    let bs = info.ty.block_size() as u64;
    let ts = info.ty.type_size() as u64;
    if info.numel % bs != 0 {
        return Err(EngineError::Inference(format!(
            "tensor '{}' has {} values, not a multiple of block size {bs} for {}",
            info.name,
            info.numel,
            info.ty.name()
        )));
    }
    if info.dims.len() >= 2 {
        let cols = info.dims[0];
        if cols % bs != 0 {
            return Err(EngineError::Inference(format!(
                "tensor '{}' has {cols} columns, not a multiple of block size {bs} for {}",
                info.name,
                info.ty.name()
            )));
        }
    }
    let expected = (info.numel / bs).saturating_mul(ts);
    if info.byte_len != expected {
        return Err(EngineError::Inference(format!(
            "tensor '{}' has {} bytes but expected {expected} for {} values of {}",
            info.name,
            info.byte_len,
            info.numel,
            info.ty.name()
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Synthetic geometry matching the `tiny_ref.pt` reference model.
    pub(crate) fn synthetic_config() -> MinimaxM3Config {
        MinimaxM3Config {
            name: "tiny-minimax".into(),
            n_vocab: 32,
            n_layer: 2,
            context_length: 256,
            n_embd: 64,
            n_ff: 48,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 16,
            value_dim: 16,
            rms_eps: 1e-6,
            rope_theta: 1e7,
            rope_dim: 8,
            n_expert: 4,
            n_expert_used: 2,
            expert_gating_func: 2,
            n_ff_expert: 16,
            n_expert_shared: 1,
            expert_weights_scale: 2.0,
            expert_weights_norm: true,
            leading_dense_blocks: 1,
            indexer_heads: 2,
            indexer_head_dim: 16,
            indexer_top_k: 2,
            indexer_block_size: 4,
            indexer_local_blocks: 1,
            indexer_first_layer: 0,
            file_type: None,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            unk_token_id: 2,
            sharded: false,
        }
    }

    #[test]
    fn synthetic_config_geometry_and_state_bytes() {
        let cfg = synthetic_config();
        assert_eq!(cfg.q_dim(), 64);
        assert_eq!(cfg.kv_dim(), 32);
        // per layer: 2*2*16*2 (K+V f16) + 16*4 (indexer k f32) = 128 + 64 = 192;
        // 2 layers -> 384 bytes/token.
        assert_eq!(cfg.state_bytes(1), Some(384));
        assert_eq!(cfg.kv_state_bytes_per_token(), 384);
        assert_eq!(cfg.state_bytes(256), Some(256 * 384));
        let summary = cfg.summary(DEFAULT_EXPERT_CACHE_MIB);
        assert_eq!(summary.dense_layers, 1);
        assert_eq!(summary.sparse_layers, 1);
        assert!(!summary.sharded);
    }

    #[test]
    fn state_bytes_for_real_geometry() {
        let mut cfg = synthetic_config();
        cfg.n_layer = 60;
        cfg.n_embd = 6144;
        cfg.n_ff = 12288;
        cfg.n_head = 64;
        cfg.n_head_kv = 4;
        cfg.head_dim = 128;
        cfg.value_dim = 128;
        cfg.rope_dim = 64;
        cfg.n_expert = 128;
        cfg.n_expert_used = 4;
        cfg.n_ff_expert = 3072;
        cfg.leading_dense_blocks = 3;
        cfg.indexer_heads = 4;
        cfg.indexer_head_dim = 128;
        cfg.indexer_top_k = 16;
        cfg.indexer_block_size = 128;
        cfg.indexer_local_blocks = 1;
        cfg.n_vocab = 200_064;
        cfg.context_length = 1_048_576;
        assert_eq!(cfg.state_bytes(1), Some(153_600));
        assert_eq!(cfg.state_bytes(8192), Some(1_258_291_200));
        assert!(cfg.validate_capacity(8192).is_ok());
        assert!(cfg.validate_capacity(32768).is_ok());
        assert!(cfg.validate_capacity(32769).is_err());
        let expected = cfg.expected_tensors().unwrap();
        assert_eq!(expected.len(), 1188);
    }

    fn minimal_metadata_gguf(
        head_count: Value,
        head_dim: Value,
        indexer_head_dim: Value,
    ) -> GgufFile {
        use loki_gguf::GgufBuilder;
        let mut b = GgufBuilder::new();
        let s = |b: &mut GgufBuilder, k: &str, v: &str| {
            b.add_metadata(k, Value::String(v.into()));
        };
        let u = |b: &mut GgufBuilder, k: &str, v: u32| {
            b.add_metadata(k, Value::U32(v));
        };
        s(&mut b, "general.architecture", ARCH);
        s(&mut b, "general.type", "model");
        u(&mut b, "minimax-m3.block_count", 2);
        u(&mut b, "minimax-m3.context_length", 256);
        u(&mut b, "minimax-m3.embedding_length", 64);
        u(&mut b, "minimax-m3.feed_forward_length", 48);
        b.add_metadata("minimax-m3.attention.head_count", head_count);
        u(&mut b, "minimax-m3.attention.head_count_kv", 2);
        b.add_metadata("minimax-m3.attention.key_length", head_dim.clone());
        b.add_metadata("minimax-m3.attention.value_length", head_dim);
        b.add_metadata(
            "minimax-m3.attention.layer_norm_rms_epsilon",
            Value::F32(1e-6),
        );
        b.add_metadata("minimax-m3.rope.freq_base", Value::F32(1e7));
        u(&mut b, "minimax-m3.rope.dimension_count", 8);
        u(&mut b, "minimax-m3.expert_count", 4);
        u(&mut b, "minimax-m3.expert_used_count", 2);
        u(&mut b, "minimax-m3.expert_gating_func", 2);
        u(&mut b, "minimax-m3.expert_feed_forward_length", 16);
        u(&mut b, "minimax-m3.expert_shared_count", 1);
        b.add_metadata("minimax-m3.expert_weights_scale", Value::F32(2.0));
        b.add_metadata("minimax-m3.expert_weights_norm", Value::Bool(true));
        u(&mut b, "minimax-m3.leading_dense_block_count", 1);
        u(&mut b, "minimax-m3.attention.indexer.head_count", 2);
        b.add_metadata("minimax-m3.attention.indexer.key_length", indexer_head_dim);
        u(&mut b, "minimax-m3.attention.indexer.top_k", 2);
        u(&mut b, "minimax-m3.attention.indexer.block_size", 4);
        u(&mut b, "minimax-m3.attention.indexer.local_blocks", 1);
        u(&mut b, "minimax-m3.attention.indexer.first_layer", 0);
        s(&mut b, "tokenizer.ggml.model", "gpt2");
        s(&mut b, "tokenizer.ggml.pre", "minimax-m2");
        let tokens: Vec<Value> = (0..32).map(|i| Value::String(format!("t{i}"))).collect();
        b.add_metadata(
            "tokenizer.ggml.tokens",
            Value::Array {
                ty: 8,
                values: tokens,
            },
        );
        u(&mut b, "tokenizer.ggml.bos_token_id", 1);
        u(&mut b, "tokenizer.ggml.eos_token_id", 2);
        u(&mut b, "tokenizer.ggml.padding_token_id", 0);
        u(&mut b, "tokenizer.ggml.unknown_token_id", 2);
        b.add_metadata("tokenizer.ggml.normalizer.nfc", Value::Bool(true));
        b.add_metadata("tokenizer.ggml.clean_spaces", Value::Bool(false));
        s(&mut b, "tokenizer.chat_template", "template");
        GgufFile::from_bytes(b.build().unwrap()).unwrap()
    }

    #[test]
    fn from_gguf_rejects_derived_dimension_overflow() {
        // head_count * head_dim does not fit in usize.
        let gguf = minimal_metadata_gguf(Value::U64(1 << 62), Value::U64(16), Value::U32(16));
        let err = MinimaxM3Config::from_gguf(&gguf).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("overflow"), "{msg}");

        // indexer_heads * indexer_head_dim does not fit in usize.
        let gguf =
            minimal_metadata_gguf(Value::U32(4), Value::U64(16), Value::U64((1u64 << 63) + 1));
        let err = MinimaxM3Config::from_gguf(&gguf).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("overflow"), "{msg}");

        // Sanity: the same minimal metadata with small dimensions parses.
        let gguf = minimal_metadata_gguf(Value::U32(4), Value::U32(16), Value::U32(16));
        let cfg = MinimaxM3Config::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.n_head, 4);
    }

    #[test]
    fn expected_tensors_rejects_manual_overflowing_geometry() {
        let mut cfg = synthetic_config();
        cfg.n_head = usize::MAX / 2;
        cfg.head_dim = 4;
        let err = cfg.expected_tensors().unwrap_err().to_string();
        assert!(err.contains("overflow"), "{err}");

        let mut cfg = synthetic_config();
        cfg.n_head_kv = usize::MAX / 2;
        cfg.head_dim = 4;
        let err = cfg.expected_tensors().unwrap_err().to_string();
        assert!(err.contains("overflow"), "{err}");

        let mut cfg = synthetic_config();
        cfg.indexer_head_dim = usize::MAX / 2;
        cfg.indexer_heads = 4;
        let err = cfg.expected_tensors().unwrap_err().to_string();
        assert!(err.contains("overflow"), "{err}");

        let mut cfg = synthetic_config();
        cfg.n_ff_expert = usize::MAX / 2;
        cfg.n_expert_shared = 4;
        let err = cfg.expected_tensors().unwrap_err().to_string();
        assert!(err.contains("overflow"), "{err}");
    }
}
