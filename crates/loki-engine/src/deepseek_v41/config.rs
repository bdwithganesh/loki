//! DeepSeek-V4.1-Flash (`deepseek_v41`) GGUF metadata config, validation and
//! summary types.

use std::collections::BTreeMap;

use loki_gguf::{GgmlType, GgufFile, Value};
use serde::{Deserialize, Serialize};

use crate::config::{ModelConfig, RopeScaling};
use crate::EngineError;

pub const ARCH: &str = "deepseek_v41";
pub const CANONICAL_GEOMETRY_LAYERS: usize = 40;
pub const CANONICAL_HIDDEN: usize = 5120;

fn invalid(key: &str, reason: impl Into<String>) -> EngineError {
    EngineError::InvalidMetadata {
        key: key.to_string(),
        reason: reason.into(),
    }
}

fn unsupported(msg: impl Into<String>) -> EngineError {
    EngineError::UnsupportedFeature(format!("deepseek_v41: {}", msg.into()))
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
    let v = req_u64(gguf, key)?;
    usize::try_from(v).map_err(|_| invalid(key, "value exceeds usize"))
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

fn req_str<'a>(gguf: &'a GgufFile, key: &str) -> Result<&'a str, EngineError> {
    req_key(gguf, key)?
        .as_str()
        .ok_or_else(|| invalid(key, "expected a string"))
}

fn req_u64_array(gguf: &GgufFile, key: &str) -> Result<Vec<u64>, EngineError> {
    let arr = req_key(gguf, key)?
        .as_array()
        .ok_or_else(|| invalid(key, "expected an array"))?;
    arr.iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| invalid(key, "expected non-negative integers"))
        })
        .collect()
}

fn req_usize_array(gguf: &GgufFile, key: &str) -> Result<Vec<usize>, EngineError> {
    req_u64_array(gguf, key)?
        .into_iter()
        .map(|v| usize::try_from(v).map_err(|_| invalid(key, "array value exceeds usize")))
        .collect()
}

fn req_u32_array(gguf: &GgufFile, key: &str) -> Result<Vec<u32>, EngineError> {
    req_u64_array(gguf, key)?
        .into_iter()
        .map(|v| u32::try_from(v).map_err(|_| invalid(key, "array value exceeds u32")))
        .collect()
}

fn req_f32_array(gguf: &GgufFile, key: &str) -> Result<Vec<f32>, EngineError> {
    let arr = req_key(gguf, key)?
        .as_array()
        .ok_or_else(|| invalid(key, "expected an array"))?;
    arr.iter()
        .map(|v| {
            v.as_f32()
                .filter(|f| f.is_finite())
                .ok_or_else(|| invalid(key, "expected finite numbers"))
        })
        .collect()
}

const REQUIRED_KEYS: &[&str] = &[
    "deepseek_v41.block_count",
    "deepseek_v41.context_length",
    "deepseek_v41.embedding_length",
    "deepseek_v41.vocab_size",
    "deepseek_v41.attention.head_count",
    "deepseek_v41.attention.head_count_kv",
    "deepseek_v41.attention.key_length",
    "deepseek_v41.attention.value_length",
    "deepseek_v41.rope.dimension_count",
    "deepseek_v41.rope.freq_base",
    "deepseek_v41.rope.scaling.type",
    "deepseek_v41.rope.scaling.factor",
    "deepseek_v41.rope.scaling.original_context_length",
    "deepseek_v41.rope.scaling.yarn_beta_fast",
    "deepseek_v41.rope.scaling.yarn_beta_slow",
    "deepseek_v41.attention.compress_rope_freq_base",
    "deepseek_v41.attention.layer_norm_rms_epsilon",
    "deepseek_v41.attention.sliding_window",
    "deepseek_v41.attention.compress_ratios",
    "deepseek_v41.kv_source_layer_ids",
    "deepseek_v41.index_source_layer_ids",
    "deepseek_v41.attention.indexer.head_count",
    "deepseek_v41.attention.indexer.key_length",
    "deepseek_v41.attention.indexer.top_k",
    "deepseek_v41.attention.candidate_block_size",
    "deepseek_v41.attention.candidate_topk_blocks",
    "deepseek_v41.attention.candidate_source_layer_id",
    "deepseek_v41.attention.q_lora_rank",
    "deepseek_v41.attention.output_group_count",
    "deepseek_v41.attention.output_lora_rank",
    "deepseek_v41.expert_count",
    "deepseek_v41.expert_used_count",
    "deepseek_v41.expert_feed_forward_length",
    "deepseek_v41.expert_shared_count",
    "deepseek_v41.expert_gating_func",
    "deepseek_v41.expert_weights_norm",
    "deepseek_v41.expert_weights_scale",
    "deepseek_v41.swiglu_clamp_exp",
    "deepseek_v41.swiglu_clamp_shexp",
    "deepseek_v41.hyper_connection.count",
    "deepseek_v41.hyper_connection.sinkhorn_iterations",
    "deepseek_v41.hyper_connection.epsilon",
    "deepseek_v41.engram_layer_ids",
    "deepseek_v41.engram_num_embeddings",
    "deepseek_v41.engram_max_ngram_size",
    "deepseek_v41.engram_n_heads",
    "deepseek_v41.engram_head_dim",
    "deepseek_v41.engram_pad_token_id",
    "deepseek_v41.engram_compressed_vocab_size",
    "deepseek_v41.engram.multipliers",
    "deepseek_v41.engram.primes",
    "deepseek_v41.engram.offsets",
    "deepseek_v41.engram.table_rows",
    "deepseek_v41.engram.hot_profile",
    "deepseek_v41.table_attached",
];

const DSPARK_KEYS: &[&str] = &[
    "deepseek_v41.dspark.present",
    "deepseek_v41.dspark.block_count",
    "deepseek_v41.dspark.block_size",
    "deepseek_v41.dspark.markov_rank",
    "deepseek_v41.dspark.expert_count",
    "deepseek_v41.dspark.expert_used_count",
    "deepseek_v41.dspark.noise_token_id",
    "deepseek_v41.dspark.target_layer_ids",
];

fn is_allowed_key(key: &str) -> bool {
    REQUIRED_KEYS.contains(&key) || DSPARK_KEYS.contains(&key)
}

/// DSpark drafter geometry (validated and mapped; not executed in this build).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DSparkConfig {
    pub block_count: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub noise_token_id: u32,
    pub target_layer_ids: Vec<usize>,
}

/// Architecture-specific summary embedded in `ModelInfo`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepSeekV41Summary {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub text_layers: usize,
    pub context_length: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub sliding_window: usize,
    pub moe_intermediate_size: usize,
    pub experts: usize,
    pub experts_per_token: usize,
    pub shared_experts: usize,
    pub routed_scale: f32,
    pub swiglu_limit: f32,
    pub hc_streams: usize,
    pub hc_sinkhorn_iters: usize,
    pub compress_ratios: Vec<u32>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub candidate_source_layer: usize,
    pub index_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_block_size: usize,
    pub candidate_topk_blocks: usize,
    pub engram_layers: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_table_rows: u64,
    pub engram_max_ngram_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_compressed_vocab_size: u64,
    pub engram_table_attached: bool,
    pub engram_hot_profile: bool,
    pub engram_cache_mib: u64,
    pub engram_cache_rows: u64,
    pub engram_disabled: bool,
    pub expert_cache_mib: u64,
    pub expert_execution: String,
    pub prefill_chunk: usize,
    pub expert_io_threads: usize,
    pub dspark: Option<DSparkConfig>,
    pub dspark_tensors_mapped: usize,
    pub dspark_inert: bool,
    pub vision_ignored: bool,
}

/// Validated DeepSeek-V4.1-Flash configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekV41Config {
    pub name: String,
    pub n_layer: usize,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub context_length: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub rope_factor: f32,
    pub rope_beta_fast: f32,
    pub rope_beta_slow: f32,
    pub rope_orig_ctx: usize,
    pub rms_eps: f32,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub window: usize,
    pub compress_ratios: Vec<u32>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub candidate_source_layer: usize,
    pub index_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_block_size: usize,
    pub candidate_topk_blocks: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub moe_inter: usize,
    pub n_expert_shared: usize,
    pub expert_weights_norm: bool,
    pub routed_scale: f32,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    pub hc_mult: usize,
    pub hc_iters: usize,
    pub hc_eps: f32,
    pub engram_layers: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_max_ngram: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: u32,
    pub engram_compressed_vocab: u64,
    pub engram_multipliers: Vec<u64>,
    pub engram_primes: Vec<u64>,
    pub engram_offsets: Vec<u64>,
    pub engram_table_rows: u64,
    pub engram_hot_profile: bool,
    pub table_attached: bool,
    pub dspark: Option<DSparkConfig>,
    pub vision_ignored: bool,
}

impl DeepSeekV41Config {
    /// Parse and validate the `deepseek_v41.*` metadata contract.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        if gguf.architecture() != Some(ARCH) {
            return Err(EngineError::UnsupportedArchitecture(
                gguf.architecture().unwrap_or("<missing>").to_string(),
            ));
        }
        for key in gguf.metadata().keys() {
            if let Some(rest) = key.strip_prefix("deepseek_v41.") {
                let full = format!("deepseek_v41.{rest}");
                if !is_allowed_key(&full) {
                    return Err(invalid(
                        key,
                        "unknown deepseek_v41 metadata key (rejected to avoid silent geometry/semantics drift)",
                    ));
                }
            }
        }
        for key in REQUIRED_KEYS {
            if gguf.get(key).is_none() {
                return Err(EngineError::MissingMetadata((*key).to_string()));
            }
        }
        let name = gguf
            .get_str("general.name")
            .unwrap_or("DeepSeek-V4.1-Flash")
            .to_string();
        let n_layer = req_usize(gguf, "deepseek_v41.block_count")?;
        let context_length = req_usize(gguf, "deepseek_v41.context_length")?;
        let n_embd = req_usize(gguf, "deepseek_v41.embedding_length")?;
        let n_vocab = req_usize(gguf, "deepseek_v41.vocab_size")?;
        let n_head = req_usize(gguf, "deepseek_v41.attention.head_count")?;
        let n_head_kv = req_usize(gguf, "deepseek_v41.attention.head_count_kv")?;
        let head_dim = req_usize(gguf, "deepseek_v41.attention.key_length")?;
        let value_length = req_usize(gguf, "deepseek_v41.attention.value_length")?;
        let rope_dim = req_usize(gguf, "deepseek_v41.rope.dimension_count")?;
        let rope_theta = req_f32(gguf, "deepseek_v41.rope.freq_base")?;
        let scaling_type = req_str(gguf, "deepseek_v41.rope.scaling.type")?;
        if scaling_type != "yarn" {
            return Err(unsupported(format!(
                "rope.scaling.type '{scaling_type}' is not yarn"
            )));
        }
        let rope_factor = req_f32(gguf, "deepseek_v41.rope.scaling.factor")?;
        let rope_orig_ctx = req_usize(gguf, "deepseek_v41.rope.scaling.original_context_length")?;
        let rope_beta_fast = req_f32(gguf, "deepseek_v41.rope.scaling.yarn_beta_fast")?;
        let rope_beta_slow = req_f32(gguf, "deepseek_v41.rope.scaling.yarn_beta_slow")?;
        let compress_rope_theta = req_f32(gguf, "deepseek_v41.attention.compress_rope_freq_base")?;
        let rms_eps = req_f32(gguf, "deepseek_v41.attention.layer_norm_rms_epsilon")?;
        let window = req_usize(gguf, "deepseek_v41.attention.sliding_window")?;
        let compress_ratios = req_u32_array(gguf, "deepseek_v41.attention.compress_ratios")?;
        let kv_source_layers = req_usize_array(gguf, "deepseek_v41.kv_source_layer_ids")?;
        let index_source_layers = req_usize_array(gguf, "deepseek_v41.index_source_layer_ids")?;
        let index_heads = req_usize(gguf, "deepseek_v41.attention.indexer.head_count")?;
        let index_head_dim = req_usize(gguf, "deepseek_v41.attention.indexer.key_length")?;
        let index_topk = req_usize(gguf, "deepseek_v41.attention.indexer.top_k")?;
        let candidate_block_size = req_usize(gguf, "deepseek_v41.attention.candidate_block_size")?;
        let candidate_topk_blocks =
            req_usize(gguf, "deepseek_v41.attention.candidate_topk_blocks")?;
        let candidate_source_layer =
            req_usize(gguf, "deepseek_v41.attention.candidate_source_layer_id")?;
        let q_lora_rank = req_usize(gguf, "deepseek_v41.attention.q_lora_rank")?;
        let o_groups = req_usize(gguf, "deepseek_v41.attention.output_group_count")?;
        let o_lora_rank = req_usize(gguf, "deepseek_v41.attention.output_lora_rank")?;
        let n_expert = req_usize(gguf, "deepseek_v41.expert_count")?;
        let n_expert_used = req_usize(gguf, "deepseek_v41.expert_used_count")?;
        let moe_inter = req_usize(gguf, "deepseek_v41.expert_feed_forward_length")?;
        let n_expert_shared = req_usize(gguf, "deepseek_v41.expert_shared_count")?;
        let gating_func = req_u64(gguf, "deepseek_v41.expert_gating_func")?;
        let expert_weights_norm = req_bool(gguf, "deepseek_v41.expert_weights_norm")?;
        let routed_scale = req_f32(gguf, "deepseek_v41.expert_weights_scale")?;
        let swiglu_clamp_exp = req_f32_array(gguf, "deepseek_v41.swiglu_clamp_exp")?;
        let swiglu_clamp_shexp = req_f32_array(gguf, "deepseek_v41.swiglu_clamp_shexp")?;
        let hc_mult = req_usize(gguf, "deepseek_v41.hyper_connection.count")?;
        let hc_iters = req_usize(gguf, "deepseek_v41.hyper_connection.sinkhorn_iterations")?;
        let hc_eps = req_f32(gguf, "deepseek_v41.hyper_connection.epsilon")?;
        let engram_layers = req_usize_array(gguf, "deepseek_v41.engram_layer_ids")?;
        let engram_num_embeddings = req_u64_array(gguf, "deepseek_v41.engram_num_embeddings")?;
        let engram_max_ngram = req_usize(gguf, "deepseek_v41.engram_max_ngram_size")?;
        let engram_n_heads = req_usize(gguf, "deepseek_v41.engram_n_heads")?;
        let engram_head_dim = req_usize(gguf, "deepseek_v41.engram_head_dim")?;
        let engram_pad_token_id = u32::try_from(req_u64(gguf, "deepseek_v41.engram_pad_token_id")?)
            .map_err(|_| invalid("deepseek_v41.engram_pad_token_id", "exceeds u32"))?;
        let engram_compressed_vocab = req_u64(gguf, "deepseek_v41.engram_compressed_vocab_size")?;
        let engram_multipliers = req_u64_array(gguf, "deepseek_v41.engram.multipliers")?;
        let engram_primes = req_u64_array(gguf, "deepseek_v41.engram.primes")?;
        let engram_offsets = req_u64_array(gguf, "deepseek_v41.engram.offsets")?;
        let engram_table_rows = req_u64(gguf, "deepseek_v41.engram.table_rows")?;
        let engram_hot_profile = req_bool(gguf, "deepseek_v41.engram.hot_profile")?;
        let table_attached = req_bool(gguf, "deepseek_v41.table_attached")?;

        // Generic consistency checks (canonical real geometry + tiny tests).
        if n_layer == 0 || n_embd == 0 || n_vocab == 0 || context_length == 0 {
            return Err(unsupported("zero layer/embedding/vocab/context size"));
        }
        if n_head == 0 || head_dim == 0 || head_dim != value_length {
            return Err(unsupported(format!(
                "unsupported attention geometry heads={n_head} key_length={head_dim} value_length={value_length}"
            )));
        }
        if n_head_kv != 1 {
            return Err(unsupported(format!(
                "attention.head_count_kv={n_head_kv}; only 1 shared KV latent is implemented"
            )));
        }
        if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > head_dim {
            return Err(unsupported(format!(
                "invalid rope.dimension_count {rope_dim}"
            )));
        }
        if q_lora_rank == 0 || o_lora_rank == 0 || o_groups == 0 {
            return Err(unsupported("q/o LoRA ranks and o_groups must be positive"));
        }
        if n_head % o_groups != 0 {
            return Err(unsupported(format!(
                "head_count {n_head} is not divisible by output_group_count {o_groups}"
            )));
        }
        let q_rows = n_head
            .checked_mul(head_dim)
            .ok_or_else(|| unsupported("q_rows overflow"))?;
        let group_dim = q_rows / o_groups;
        if group_dim == 0 || group_dim % 32 != 0 {
            return Err(unsupported(format!(
                "per-group output dim {group_dim} must be a non-zero multiple of 32 for FP8 emulation"
            )));
        }
        if window == 0 {
            return Err(unsupported("sliding window must be positive"));
        }
        if compress_ratios.len() != n_layer {
            return Err(unsupported(format!(
                "compress_ratios has {} entries for {n_layer} layers",
                compress_ratios.len()
            )));
        }
        if compress_ratios.iter().any(|&r| r > 2) {
            return Err(unsupported(
                "compress_ratios values other than 0, 1 and 2 are not implemented",
            ));
        }
        let mut prev = None;
        for &l in &kv_source_layers {
            if l >= n_layer {
                return Err(unsupported(format!(
                    "kv_source_layer_ids entry {l} is out of range"
                )));
            }
            if compress_ratios[l] == 0 {
                return Err(unsupported(format!(
                    "kv_source_layer_ids entry {l} has compress ratio 0"
                )));
            }
            if prev.is_some_and(|p| l <= p) {
                return Err(unsupported(
                    "kv_source_layer_ids must be strictly increasing",
                ));
            }
            prev = Some(l);
        }
        prev = None;
        for &l in &index_source_layers {
            if l >= n_layer {
                return Err(unsupported(format!(
                    "index_source_layer_ids entry {l} is out of range"
                )));
            }
            if compress_ratios[l] == 0 {
                return Err(unsupported(format!(
                    "index_source_layer_ids entry {l} has compress ratio 0"
                )));
            }
            if prev.is_some_and(|p| l <= p) {
                return Err(unsupported(
                    "index_source_layer_ids must be strictly increasing",
                ));
            }
            prev = Some(l);
        }
        if index_source_layers.is_empty() || kv_source_layers.is_empty() {
            return Err(unsupported(
                "at least one kv_source and index_source layer are required",
            ));
        }
        // Every KV source publishes its compressed latent to the indexer; a
        // source without an indexer would leave later index consumers without
        // an index-key cache.
        for &l in &kv_source_layers {
            if !index_source_layers.contains(&l) {
                return Err(unsupported(format!(
                    "kv_source_layer_ids entry {l} must also be listed in index_source_layer_ids"
                )));
            }
        }
        // Every layer with a nonzero ratio must find a KV source at or before
        // it with the same ratio (attention reads the source's compressed KV).
        for layer in 0..n_layer {
            let ratio = compress_ratios[layer];
            if ratio == 0 {
                continue;
            }
            let Some(&src) = kv_source_layers.iter().rev().find(|&&s| s <= layer) else {
                return Err(unsupported(format!(
                    "layer {layer} has compress ratio {ratio} but no preceding kv source layer"
                )));
            };
            if compress_ratios[src] != ratio {
                return Err(unsupported(format!(
                    "layer {layer} ratio {ratio} differs from its preceding kv source layer {src} ratio {}",
                    compress_ratios[src]
                )));
            }
        }
        if candidate_topk_blocks > 0 {
            if candidate_block_size == 0 || candidate_block_size > window.max(1) * 1024 {
                return Err(unsupported(format!(
                    "invalid candidate_block_size {candidate_block_size}"
                )));
            }
            if !index_source_layers.contains(&candidate_source_layer)
                || !kv_source_layers.contains(&candidate_source_layer)
            {
                return Err(unsupported(format!(
                    "candidate_source_layer_id {candidate_source_layer} must be both an index source and a KV source"
                )));
            }
        }
        if index_heads == 0 || index_head_dim == 0 || index_head_dim % 32 != 0 || index_topk == 0 {
            return Err(unsupported(format!(
                "invalid indexer geometry heads={index_heads} dim={index_head_dim} topk={index_topk}"
            )));
        }
        if rope_dim > index_head_dim {
            return Err(unsupported(
                "rope.dimension_count exceeds the indexer head dimension",
            ));
        }
        if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || moe_inter == 0 {
            return Err(unsupported(format!(
                "invalid MoE geometry experts={n_expert} used={n_expert_used} inter={moe_inter}"
            )));
        }
        if n_expert_shared != 1 {
            return Err(unsupported(format!(
                "expert_shared_count={n_expert_shared}; only one shared expert is implemented"
            )));
        }
        if gating_func != 4 {
            return Err(unsupported(format!(
                "expert_gating_func={gating_func}; only 4 (sqrt-softplus) is implemented"
            )));
        }
        if !expert_weights_norm {
            return Err(unsupported("expert_weights_norm=false is not implemented"));
        }
        if swiglu_clamp_exp.len() != n_layer || swiglu_clamp_shexp.len() != n_layer {
            return Err(unsupported(format!(
                "swiglu clamp arrays must have one entry per layer ({n_layer})"
            )));
        }
        if swiglu_clamp_exp
            .iter()
            .chain(swiglu_clamp_shexp.iter())
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(unsupported(
                "swiglu clamp values must be finite and positive (the routed-expert kernels use a positive limit; zero/negative/NaN would diverge between CPU, F32-GPU and raw-GPU paths)",
            ));
        }
        if hc_mult == 0 || hc_mult > 16 || hc_iters == 0 {
            return Err(unsupported(format!(
                "invalid hyper-connection geometry hc_mult={hc_mult} iters={hc_iters}"
            )));
        }
        if compress_rope_theta <= 0.0 || rope_theta <= 0.0 || rope_factor <= 0.0 {
            return Err(unsupported("rope frequencies must be positive"));
        }
        if rms_eps < 0.0 || hc_eps < 0.0 {
            return Err(unsupported("epsilon values must be non-negative"));
        }

        // Engram geometry.
        if engram_layers.len() != engram_num_embeddings.len() {
            return Err(unsupported(
                "engram_layer_ids and engram_num_embeddings must have equal length",
            ));
        }
        // Validate the n-gram size even when no Engram layers are declared:
        // scratch sizing and hash-column helpers must never underflow on a
        // crafted `engram_layer_ids: []` config with `engram_max_ngram_size: 0`.
        if engram_max_ngram == 0 {
            return Err(unsupported("engram_max_ngram_size must be at least 1"));
        }
        if !engram_layers.is_empty() {
            if engram_max_ngram < 2 || engram_max_ngram > 4 {
                return Err(unsupported(format!(
                    "engram_max_ngram_size {engram_max_ngram} is not supported (2..=4)"
                )));
            }
            if engram_n_heads == 0 || engram_head_dim == 0 {
                return Err(unsupported("engram heads/head_dim must be positive"));
            }
            let hash_cols = (engram_max_ngram - 1) * engram_n_heads;
            let n_layers = engram_layers.len();
            if engram_primes.len() != n_layers * hash_cols
                || engram_offsets.len() != n_layers * hash_cols
            {
                return Err(unsupported(format!(
                    "engram primes/offsets must have {} entries each, found {} / {}",
                    n_layers * hash_cols,
                    engram_primes.len(),
                    engram_offsets.len()
                )));
            }
            if engram_multipliers.len() != n_layers * engram_max_ngram {
                return Err(unsupported(format!(
                    "engram multipliers must have {} entries, found {}",
                    n_layers * engram_max_ngram,
                    engram_multipliers.len()
                )));
            }
            if engram_compressed_vocab == 0 {
                return Err(unsupported("engram compressed vocab size must be positive"));
            }
            if u64::from(engram_pad_token_id) >= engram_compressed_vocab {
                return Err(unsupported(format!(
                    "engram pad token id {engram_pad_token_id} is outside the compressed vocab"
                )));
            }
            let max_multiplier = (i64::MAX as u64) / engram_compressed_vocab;
            for (i, &m) in engram_multipliers.iter().enumerate() {
                if m == 0 || m > max_multiplier {
                    return Err(unsupported(format!(
                        "engram multiplier[{i}] = {m} is outside 1..={max_multiplier}"
                    )));
                }
            }
            let mut prev_layer = None;
            for (li, &layer) in engram_layers.iter().enumerate() {
                if layer >= n_layer {
                    return Err(unsupported(format!("engram layer {layer} is out of range")));
                }
                if prev_layer.is_some_and(|p| layer <= p) {
                    return Err(unsupported("engram layers must be strictly increasing"));
                }
                prev_layer = Some(layer);
                let emb = engram_num_embeddings[li];
                let mut sum = 0u64;
                for c in 0..hash_cols {
                    let idx = li * hash_cols + c;
                    let prime = engram_primes[idx];
                    let offset = engram_offsets[idx];
                    if prime == 0 {
                        return Err(unsupported(format!("engram prime[{idx}] must be positive")));
                    }
                    if offset != sum {
                        return Err(unsupported(format!(
                            "engram offset[{idx}] = {offset} does not equal cumulative prime sum {sum}"
                        )));
                    }
                    let end = offset.checked_add(prime).ok_or_else(|| {
                        unsupported(format!("engram bucket range at index {idx} overflows"))
                    })?;
                    if end > emb {
                        return Err(unsupported(format!(
                            "engram bucket {offset}..{end} at index {idx} exceeds layer rows {emb}"
                        )));
                    }
                    sum = end;
                }
                if sum != emb {
                    return Err(unsupported(format!(
                        "engram primes sum to {sum} but engram_num_embeddings[{li}] is {emb}"
                    )));
                }
            }
            let sum_rows: u64 = engram_num_embeddings
                .iter()
                .try_fold(0u64, |a, &b| a.checked_add(b))
                .ok_or_else(|| unsupported("engram table row sum overflows"))?;
            if engram_table_rows != sum_rows {
                return Err(unsupported(format!(
                    "engram.table_rows {engram_table_rows} != sum of per-layer rows {sum_rows}"
                )));
            }
        } else if table_attached {
            return Err(unsupported(
                "table_attached=true but the model declares no engram layers",
            ));
        }
        if engram_hot_profile && !table_attached {
            return Err(unsupported(
                "engram.hot_profile=true requires an attached Engram table",
            ));
        }

        // DSpark block (optional, mapped but inert).
        let dspark_present = gguf
            .get("deepseek_v41.dspark.present")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let dspark = if dspark_present {
            for key in DSPARK_KEYS {
                if gguf.get(key).is_none() {
                    return Err(EngineError::MissingMetadata((*key).to_string()));
                }
            }
            let block_count = req_usize(gguf, "deepseek_v41.dspark.block_count")?;
            let block_size = req_usize(gguf, "deepseek_v41.dspark.block_size")?;
            let markov_rank = req_usize(gguf, "deepseek_v41.dspark.markov_rank")?;
            let expert_count = req_usize(gguf, "deepseek_v41.dspark.expert_count")?;
            let expert_used_count = req_usize(gguf, "deepseek_v41.dspark.expert_used_count")?;
            let noise_token_id =
                u32::try_from(req_u64(gguf, "deepseek_v41.dspark.noise_token_id")?)
                    .map_err(|_| invalid("deepseek_v41.dspark.noise_token_id", "exceeds u32"))?;
            let target_layer_ids = req_usize_array(gguf, "deepseek_v41.dspark.target_layer_ids")?;
            if block_count == 0
                || block_size == 0
                || markov_rank == 0
                || expert_count == 0
                || expert_used_count == 0
                || expert_used_count > expert_count
            {
                return Err(unsupported("invalid dspark geometry"));
            }
            if target_layer_ids.iter().any(|&l| l >= n_layer) {
                return Err(unsupported("dspark target layer id is out of range"));
            }
            if noise_token_id as usize >= n_vocab {
                return Err(unsupported("dspark noise token id is out of range"));
            }
            Some(DSparkConfig {
                block_count,
                block_size,
                markov_rank,
                expert_count,
                expert_used_count,
                noise_token_id,
                target_layer_ids,
            })
        } else {
            None
        };

        // Tokenizer contract carried in GGUF metadata.
        if gguf.get_str("tokenizer.ggml.pre") != Some("deepseek-v41") {
            return Err(unsupported(format!(
                "tokenizer.ggml.pre must be \"deepseek-v41\", found {:?}",
                gguf.get_str("tokenizer.ggml.pre")
            )));
        }
        if gguf.get_str("tokenizer.ggml.model") != Some("gpt2") {
            return Err(unsupported("tokenizer.ggml.model must be \"gpt2\""));
        }
        let tok_vocab = gguf
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(<[Value]>::len)
            .unwrap_or(0);
        if tok_vocab != n_vocab {
            return Err(unsupported(format!(
                "tokenizer vocabulary size {tok_vocab} does not match vocab_size {n_vocab}"
            )));
        }
        let expect_u32 = |key: &str, want: u64| -> Result<(), EngineError> {
            let got = gguf.get(key).and_then(|v| v.as_u64());
            if got != Some(want) {
                return Err(unsupported(format!("{key} must be {want}, found {got:?}")));
            }
            Ok(())
        };
        expect_u32("tokenizer.ggml.bos_token_id", 0)?;
        expect_u32("tokenizer.ggml.eos_token_id", 1)?;
        expect_u32("tokenizer.ggml.padding_token_id", 2)?;
        for key in [
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_eos_token",
        ] {
            if gguf.get(key).and_then(|v| v.as_bool()) != Some(false) {
                return Err(unsupported(format!("{key} must be false")));
            }
        }
        if gguf
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .is_none()
        {
            return Err(unsupported("embedded chat template is missing"));
        }

        Ok(Self {
            name,
            n_layer,
            n_vocab,
            n_embd,
            context_length,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_theta,
            compress_rope_theta,
            rope_factor,
            rope_beta_fast,
            rope_beta_slow,
            rope_orig_ctx,
            rms_eps,
            q_lora_rank,
            o_lora_rank,
            o_groups,
            window,
            compress_ratios,
            kv_source_layers,
            index_source_layers,
            candidate_source_layer,
            index_heads,
            index_head_dim,
            index_topk,
            candidate_block_size,
            candidate_topk_blocks,
            n_expert,
            n_expert_used,
            moe_inter,
            n_expert_shared,
            expert_weights_norm,
            routed_scale,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            hc_mult,
            hc_iters,
            hc_eps,
            engram_layers,
            engram_num_embeddings,
            engram_max_ngram,
            engram_n_heads,
            engram_head_dim,
            engram_pad_token_id,
            engram_compressed_vocab,
            engram_multipliers,
            engram_primes,
            engram_offsets,
            engram_table_rows,
            engram_hot_profile,
            table_attached,
            dspark,
            vision_ignored: gguf
                .get_str("general.source_format")
                .is_some_and(|s| s == "legacy_v3"),
        })
    }

    pub fn hc_width(&self) -> usize {
        self.hc_mult * self.n_embd
    }

    pub fn hc_mix_count(&self) -> usize {
        (2 + self.hc_mult) * self.hc_mult
    }

    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn output_group_dim(&self) -> usize {
        self.q_dim() / self.o_groups
    }

    pub fn engram_hash_cols(&self) -> usize {
        if self.engram_layers.is_empty() {
            return 0;
        }
        self.engram_max_ngram
            .saturating_sub(1)
            .saturating_mul(self.engram_n_heads)
    }

    pub fn is_kv_source(&self, layer: usize) -> bool {
        self.kv_source_layers.contains(&layer)
    }

    pub fn is_index_source(&self, layer: usize) -> bool {
        self.index_source_layers.contains(&layer)
    }

    /// Index-source layers that own an index-key cache (KV source ∩ index source).
    pub fn owns_index_key(&self, layer: usize) -> bool {
        self.is_kv_source(layer) && self.is_index_source(layer)
    }

    pub fn index_key_owner(&self, layer: usize) -> Option<usize> {
        self.kv_source_layers
            .iter()
            .rev()
            .copied()
            .find(|&s| s <= layer && self.index_source_layers.contains(&s))
    }

    pub fn kv_source_for(&self, layer: usize) -> Option<usize> {
        self.kv_source_layers
            .iter()
            .rev()
            .copied()
            .find(|&s| s <= layer)
    }

    pub fn engram_layer_index(&self, layer: usize) -> Option<usize> {
        self.engram_layers.iter().position(|&l| l == layer)
    }

    pub fn to_model_config(&self) -> ModelConfig {
        ModelConfig {
            arch: ARCH.to_string(),
            name: self.name.clone(),
            n_vocab: self.n_vocab,
            n_embd: self.n_embd,
            n_layer: self.n_layer,
            n_ff: self.moe_inter,
            n_head: self.n_head,
            n_head_kv: self.n_head_kv,
            key_len: self.head_dim,
            value_len: self.head_dim,
            rms_eps: self.rms_eps,
            context_length: self.context_length,
            rope_freq_base: self.rope_theta,
            rope_dim: self.rope_dim,
            rope_adjacent_pairs: false,
            rope_scaling: RopeScaling::Yarn {
                factor: self.rope_factor,
                original_context_length: self.rope_orig_ctx,
                beta_fast: self.rope_beta_fast,
                beta_slow: self.rope_beta_slow,
                log_multiplier: 1.0,
                attn_factor: None,
            },
            n_expert: self.n_expert,
            n_expert_used: self.n_expert_used,
            n_ff_expert: self.moe_inter,
            logit_scale: None,
            final_logit_softcap: None,
            file_type: None,
        }
    }

    /// Base summary (runtime cache/prefill fields filled in by the engine).
    pub fn summary(&self) -> DeepSeekV41Summary {
        DeepSeekV41Summary {
            hidden_size: self.n_embd,
            vocab_size: self.n_vocab,
            text_layers: self.n_layer,
            context_length: self.context_length,
            heads: self.n_head,
            head_dim: self.head_dim,
            rope_dim: self.rope_dim,
            q_lora_rank: self.q_lora_rank,
            o_lora_rank: self.o_lora_rank,
            o_groups: self.o_groups,
            sliding_window: self.window,
            moe_intermediate_size: self.moe_inter,
            experts: self.n_expert,
            experts_per_token: self.n_expert_used,
            shared_experts: self.n_expert_shared,
            routed_scale: self.routed_scale,
            swiglu_limit: self.swiglu_clamp_exp.first().copied().unwrap_or(0.0),
            hc_streams: self.hc_mult,
            hc_sinkhorn_iters: self.hc_iters,
            compress_ratios: self.compress_ratios.clone(),
            kv_source_layers: self.kv_source_layers.clone(),
            index_source_layers: self.index_source_layers.clone(),
            candidate_source_layer: self.candidate_source_layer,
            index_heads: self.index_heads,
            index_head_dim: self.index_head_dim,
            index_topk: self.index_topk,
            candidate_block_size: self.candidate_block_size,
            candidate_topk_blocks: self.candidate_topk_blocks,
            engram_layers: self.engram_layers.clone(),
            engram_num_embeddings: self.engram_num_embeddings.clone(),
            engram_table_rows: self.engram_table_rows,
            engram_max_ngram_size: self.engram_max_ngram,
            engram_n_heads: self.engram_n_heads,
            engram_head_dim: self.engram_head_dim,
            engram_compressed_vocab_size: self.engram_compressed_vocab,
            engram_table_attached: self.table_attached,
            engram_hot_profile: self.engram_hot_profile,
            engram_cache_mib: 0,
            engram_cache_rows: 0,
            engram_disabled: false,
            expert_cache_mib: 0,
            expert_execution: "mmap demand paging".to_string(),
            prefill_chunk: 512,
            expert_io_threads: 8,
            dspark: self.dspark.clone(),
            dspark_tensors_mapped: if self.dspark.is_some() { 75 } else { 0 },
            dspark_inert: self.dspark.is_some(),
            vision_ignored: self.vision_ignored,
        }
    }

    fn expected_tensors(&self) -> BTreeMap<String, (Vec<u64>, TypeRule)> {
        let mut out = BTreeMap::new();
        let hidden = self.n_embd as u64;
        let vocab = self.n_vocab as u64;
        let f32t = TypeRule::Exact(GgmlType::F32);
        let mut add = |name: String, dims: Vec<u64>, rule: TypeRule| {
            out.insert(name, (dims, rule));
        };
        let q5k = TypeRule::Exact(GgmlType::Q5_K);
        let q8 = TypeRule::Exact(GgmlType::Q8_0);
        add("token_embd.weight".into(), vec![hidden, vocab], q5k.clone());
        add("output.weight".into(), vec![hidden, vocab], q5k.clone());
        add("output_norm.weight".into(), vec![hidden], f32t.clone());
        let q_rows = (self.n_head * self.head_dim) as u64;
        let o_lora = self.o_lora_rank as u64;
        let o_groups = self.o_groups as u64;
        let o_head_in = q_rows / o_groups;
        for layer in 0..self.n_layer {
            let p = |s: &str| format!("blk.{layer}.{s}");
            add(p("attn_norm.weight"), vec![hidden], f32t.clone());
            add(p("ffn_norm.weight"), vec![hidden], f32t.clone());
            let mix = self.hc_mix_count() as u64;
            add(
                p("hc_attn_fn.weight"),
                vec![self.hc_width() as u64, mix],
                f32t.clone(),
            );
            add(p("hc_attn_base.weight"), vec![mix], f32t.clone());
            add(p("hc_attn_scale.weight"), vec![3], f32t.clone());
            add(
                p("hc_ffn_fn.weight"),
                vec![self.hc_width() as u64, mix],
                f32t.clone(),
            );
            add(p("hc_ffn_base.weight"), vec![mix], f32t.clone());
            add(p("hc_ffn_scale.weight"), vec![3], f32t.clone());
            add(
                p("attn_q_a.weight"),
                vec![hidden, self.q_lora_rank as u64],
                q8.clone(),
            );
            add(
                p("attn_kv.weight"),
                vec![hidden, self.head_dim as u64],
                q8.clone(),
            );
            add(
                p("attn_q_a_norm.weight"),
                vec![self.q_lora_rank as u64],
                f32t.clone(),
            );
            add(
                p("attn_kv_a_norm.weight"),
                vec![self.head_dim as u64],
                f32t.clone(),
            );
            add(
                p("attn_q_b.weight"),
                vec![self.q_lora_rank as u64, q_rows],
                q5k.clone(),
            );
            add(
                p("attn_output_a.weight"),
                vec![o_head_in, o_groups * o_lora],
                q5k.clone(),
            );
            let out_b_ty = if layer < 32 {
                GgmlType::Q8_0
            } else {
                GgmlType::Q5_K
            };
            add(
                p("attn_output_b.weight"),
                vec![o_groups * o_lora, hidden],
                TypeRule::Exact(out_b_ty),
            );
            add(
                p("attn_sinks.weight"),
                vec![self.n_head as u64],
                f32t.clone(),
            );
            add(
                p("ffn_gate_inp.weight"),
                vec![hidden, self.n_expert as u64],
                f32t.clone(),
            );
            add(
                p("exp_probs_b.bias"),
                vec![self.n_expert as u64],
                f32t.clone(),
            );
            let routed = TypeRule::OneOf(&[GgmlType::IQ1_M, GgmlType::IQ2_XXS, GgmlType::IQ2_XS]);
            add(
                p("ffn_gate_up_exps.weight"),
                vec![hidden, (2 * self.moe_inter) as u64, self.n_expert as u64],
                routed.clone(),
            );
            add(
                p("ffn_down_exps.weight"),
                vec![self.moe_inter as u64, hidden, self.n_expert as u64],
                routed,
            );
            add(
                p("ffn_gate_shexp.weight"),
                vec![hidden, self.moe_inter as u64],
                q5k.clone(),
            );
            add(
                p("ffn_up_shexp.weight"),
                vec![hidden, self.moe_inter as u64],
                q5k.clone(),
            );
            let sd_ty = if layer < 10 {
                GgmlType::Q5_K
            } else {
                GgmlType::Q8_0
            };
            add(
                p("ffn_down_shexp.weight"),
                vec![self.moe_inter as u64, hidden],
                TypeRule::Exact(sd_ty),
            );
            if self.is_kv_source(layer) {
                add(
                    p("attn_compressor_kv.weight"),
                    vec![hidden, self.head_dim as u64],
                    f32t.clone(),
                );
                add(
                    p("attn_compressor_norm.weight"),
                    vec![self.head_dim as u64],
                    f32t.clone(),
                );
                if self.compress_ratios[layer] > 1 {
                    add(
                        p("attn_compressor_gate.weight"),
                        vec![hidden, self.head_dim as u64],
                        f32t.clone(),
                    );
                }
            }
            if self.is_index_source(layer) {
                add(
                    p("indexer.attn_q_b.weight"),
                    vec![
                        self.q_lora_rank as u64,
                        (self.index_heads * self.index_head_dim) as u64,
                    ],
                    f32t.clone(),
                );
                add(
                    p("indexer.proj.weight"),
                    vec![hidden, self.index_heads as u64],
                    f32t.clone(),
                );
                if self.is_kv_source(layer) {
                    add(
                        p("indexer.attn_k.weight"),
                        vec![self.head_dim as u64, self.index_head_dim as u64],
                        f32t.clone(),
                    );
                    add(
                        p("indexer.k_norm.weight"),
                        vec![self.index_head_dim as u64],
                        f32t.clone(),
                    );
                }
            }
            if self.engram_layers.contains(&layer) {
                add(
                    p("engram_kv.weight"),
                    vec![
                        (self.engram_hash_cols() * self.engram_head_dim) as u64,
                        ((self.hc_mult + 1) * self.n_embd) as u64,
                    ],
                    q5k.clone(),
                );
                add(
                    p("engram_gate.weight"),
                    vec![hidden, self.hc_mult as u64],
                    f32t.clone(),
                );
            }
        }
        add(
            "engram_token_map".into(),
            vec![self.n_vocab as u64],
            TypeRule::Exact(GgmlType::I32),
        );
        if self.table_attached {
            add(
                "engram_table.weight".into(),
                vec![self.engram_head_dim as u64, self.engram_table_rows],
                TypeRule::Exact(GgmlType::IQ4_NL),
            );
        }
        if let Some(d) = &self.dspark {
            self.add_dspark_expected(&mut out, d);
        }
        out
    }

    fn add_dspark_expected(
        &self,
        out: &mut BTreeMap<String, (Vec<u64>, TypeRule)>,
        d: &DSparkConfig,
    ) {
        let hidden = self.n_embd as u64;
        let vocab = self.n_vocab as u64;
        let f32t = TypeRule::Exact(GgmlType::F32);
        let q8 = TypeRule::Exact(GgmlType::Q8_0);
        let mxfp4 = TypeRule::Exact(GgmlType::MXFP4);
        let mut add = |name: String, dims: Vec<u64>, rule: TypeRule| {
            out.insert(name, (dims, rule));
        };
        add(
            "dspark.fc.weight".into(),
            vec![(d.target_layer_ids.len() * self.n_embd) as u64, hidden],
            q8.clone(),
        );
        add("dspark.tap_norm.weight".into(), vec![hidden], f32t.clone());
        add(
            "dspark.final_norm.weight".into(),
            vec![hidden],
            f32t.clone(),
        );
        add(
            "dspark.confidence.weight".into(),
            vec![hidden + d.markov_rank as u64],
            f32t.clone(),
        );
        add(
            "dspark.markov_embed.weight".into(),
            vec![d.markov_rank as u64, vocab],
            TypeRule::Exact(GgmlType::BF16),
        );
        add(
            "dspark.markov_head.weight".into(),
            vec![d.markov_rank as u64, vocab],
            TypeRule::Exact(GgmlType::BF16),
        );
        let q_rows = (self.n_head * self.head_dim) as u64;
        let o_lora = self.o_lora_rank as u64;
        let o_groups = self.o_groups as u64;
        let o_head_in = q_rows / o_groups;
        let mix = self.hc_mix_count() as u64;
        for b in 0..d.block_count {
            let p = |s: &str| format!("dspark.blk.{b}.{s}");
            add(p("attn_norm.weight"), vec![hidden], f32t.clone());
            add(p("ffn_norm.weight"), vec![hidden], f32t.clone());
            add(
                p("hc_attn_fn.weight"),
                vec![self.hc_width() as u64, mix],
                f32t.clone(),
            );
            add(p("hc_attn_base.weight"), vec![mix], f32t.clone());
            add(p("hc_attn_scale.weight"), vec![3], f32t.clone());
            add(
                p("hc_ffn_fn.weight"),
                vec![self.hc_width() as u64, mix],
                f32t.clone(),
            );
            add(p("hc_ffn_base.weight"), vec![mix], f32t.clone());
            add(p("hc_ffn_scale.weight"), vec![3], f32t.clone());
            add(
                p("attn_q_a.weight"),
                vec![hidden, self.q_lora_rank as u64],
                q8.clone(),
            );
            add(
                p("attn_kv.weight"),
                vec![hidden, self.head_dim as u64],
                q8.clone(),
            );
            add(
                p("attn_q_a_norm.weight"),
                vec![self.q_lora_rank as u64],
                f32t.clone(),
            );
            add(
                p("attn_kv_a_norm.weight"),
                vec![self.head_dim as u64],
                f32t.clone(),
            );
            add(
                p("attn_q_b.weight"),
                vec![self.q_lora_rank as u64, q_rows],
                q8.clone(),
            );
            add(
                p("attn_output_a.weight"),
                vec![o_head_in, o_groups * o_lora],
                q8.clone(),
            );
            add(
                p("attn_output_b.weight"),
                vec![o_groups * o_lora, hidden],
                q8.clone(),
            );
            add(
                p("attn_sinks.weight"),
                vec![self.n_head as u64],
                f32t.clone(),
            );
            add(
                p("ffn_gate_inp.weight"),
                vec![hidden, d.expert_count as u64],
                f32t.clone(),
            );
            add(
                p("exp_probs_b.bias"),
                vec![d.expert_count as u64],
                f32t.clone(),
            );
            add(
                p("ffn_gate_up_exps.weight"),
                vec![hidden, (2 * self.moe_inter) as u64, d.expert_count as u64],
                mxfp4.clone(),
            );
            add(
                p("ffn_down_exps.weight"),
                vec![self.moe_inter as u64, hidden, d.expert_count as u64],
                mxfp4.clone(),
            );
            add(
                p("ffn_gate_shexp.weight"),
                vec![hidden, self.moe_inter as u64],
                q8.clone(),
            );
            add(
                p("ffn_up_shexp.weight"),
                vec![hidden, self.moe_inter as u64],
                q8.clone(),
            );
            add(
                p("ffn_down_shexp.weight"),
                vec![self.moe_inter as u64, hidden],
                q8.clone(),
            );
        }
    }

    /// Validate every expected tensor name, shape and storage type exactly.
    pub fn validate_tensors(&self, gguf: &GgufFile) -> Result<(), EngineError> {
        let expected = self.expected_tensors();
        let mut seen = std::collections::BTreeSet::new();
        for info in gguf.tensors() {
            let Some((dims, rule)) = expected.get(&info.name) else {
                return Err(unsupported(format!(
                    "unexpected tensor '{}': only the implemented DeepSeek-V4.1 layout is supported",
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
                TypeRule::OneOf(tys) => tys.contains(&info.ty),
            };
            if !ok || !info.ty.is_supported() {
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
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
enum TypeRule {
    Exact(GgmlType),
    OneOf(&'static [GgmlType]),
}
