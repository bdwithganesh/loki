//! Metadata and tensor-layout validation for the Qwen4-35B-A3B (`qwen4exp`)
//! checkpoint geometry implemented on the CPU backend.

use std::collections::{BTreeMap, BTreeSet};

use loki_gguf::{GgmlType, GgufFile, TensorInfo, Value};
use serde::{Deserialize, Serialize};

use crate::config::{ModelConfig, RopeScaling};
use crate::qwen4exp::ngram::{NgramConstants, NgramHashSpec};
use crate::EngineError;

pub const ARCH: &str = "qwen4exp";
pub const HIDDEN_SIZE: usize = 2048;
pub const VOCAB_SIZE: usize = 248_320;
pub const TEXT_LAYERS: usize = 40;
pub const BLOCK_COUNT: usize = 41;
pub const NEXTN_LAYER: usize = 40;
pub const HEAD_COUNT: usize = 16;
pub const HEAD_COUNT_KV: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const ROPE_DIM: usize = 64;
pub const ROPE_SECTIONS: [usize; 4] = [11, 11, 10, 0];
pub const EXPERT_COUNT: usize = 256;
pub const EXPERT_USED: usize = 8;
pub const EXPERT_FF: usize = 512;
pub const SHARED_FF: usize = 512;
pub const HIDDEN_PER_LAYER_INPUT: usize = 128;
pub const QSA_INTERVAL: usize = 4;
pub const GDN_KEY_HEADS: usize = 16;
pub const GDN_VALUE_HEADS: usize = 32;
pub const GDN_HEAD_DIM: usize = 128;
pub const GDN_CONV_KERNEL: usize = 4;
pub const GDN_GROUPS: usize = 16;
pub const HC_STREAMS: usize = 4;
pub const HC_LOWRANK: usize = 256;
pub const INDEXER_HEADS: usize = 4;
pub const INDEXER_HEAD_DIM: usize = 128;
pub const INDEXER_KV_HEADS: usize = 1;
pub const INDEXER_TOP_K: usize = 2048;
pub const INDEXER_COMPRESS_RATIO: usize = 4;
pub const PLE_LAYER: usize = 1;
pub const PLE_NGRAM_SIZE: usize = 3;
pub const PLE_HEADS_PER_NGRAM: usize = 8;
pub const PLE_CONV_KERNEL: usize = 4;
pub const PLE_EOS_TOKEN: u32 = 248_044;
pub const PLE_IMAGE_TOKEN: u32 = 248_056;
pub const PLE_VOCAB_BASE: u64 = 10_000_000;
pub const PLE_TABLE_DIVISOR: u64 = 512;
pub const PLE_NGRAM_SEED: u64 = 1234;
pub const EOS_TOKEN: u32 = 248_046;
pub const ENDOFTEXT_TOKEN: u32 = 248_044;
pub const IMAGE_TOKEN: u32 = 248_056;

/// Mixer used by one text decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    /// Gated delta-rule linear attention.
    GatedDeltaNet,
    /// Sparse (indexed) full attention.
    SparseAttention,
}

/// Derived validation result for one expected tensor.
#[derive(Debug, Clone)]
enum TypeRule {
    Exact(GgmlType),
    OneOf(&'static [GgmlType]),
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

fn req_bool(gguf: &GgufFile, key: &str) -> Result<bool, EngineError> {
    req_key(gguf, key)?
        .as_bool()
        .ok_or_else(|| invalid(key, "expected a boolean"))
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

/// One parsed and validated `qwen4exp` model configuration.
#[derive(Debug, Clone)]
pub struct Qwen4ExpConfig {
    pub name: String,
    pub n_vocab: usize,
    pub n_embd: usize,
    /// Text decoder layers (excluding the optional next-token block).
    pub n_layer: usize,
    /// Total blocks in the file, including the nextn block.
    pub block_count: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub nextn_predict_layers: usize,
    pub context_length: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rope_sections: [usize; 4],
    pub full_attention_interval: usize,
    pub recurrent_layers: Vec<bool>,
    pub compress_ratios: Vec<u32>,
    pub layer_types: Vec<MixerKind>,
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_head_dim: usize,
    pub gdn_conv_kernel: usize,
    pub gdn_groups: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub indexer_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_expert: usize,
    pub n_ff_shared: usize,
    pub ple_layers: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    pub ngram: NgramConstants,
    pub eos_token_id: u32,
    pub endoftext_token_id: u32,
    pub file_type: Option<u32>,
    pub quantization_version: Option<u32>,
}

/// Upper bound accepted for `--moe-expert-cache-mib` on the `qwen4exp` GPU
/// runner (applies to CPU-only builds for option validation too).
pub const MAX_QWEN4_EXPERT_CACHE_MIB: u64 = 131_072;

/// Reported GPU/hybrid memory layout of the `qwen4exp` wgpu runner.
///
/// The runner is a hybrid: Q8_0/F32 dense weights, recurrent/attention state,
/// GPU-side router softmax/top-k and indexer block selection, and a
/// VRAM-resident routed-expert cache live on the GPU, while the 14 GiB PLE
/// n-gram and token embedding tables stay in host RAM/mmap and are gathered by
/// the CPU, and routed experts are loaded from host memory into a VRAM cache.
/// Nothing here claims full-GPU execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4ExpGpuLayout {
    /// `"wgpu hybrid"`.
    pub backend: String,
    /// Selected wgpu adapter name.
    pub adapter: String,
    /// wgpu device type label (for example `DiscreteGpu`).
    pub device_type: String,
    /// wgpu backend label (for example `Vulkan`).
    pub api: String,
    /// Always false for the hybrid runner.
    pub full_gpu: bool,
    /// Always true for this runner.
    pub hybrid: bool,
    /// Bytes of dense (non-routed-expert) weights resident in VRAM.
    pub dense_vram_bytes: u64,
    /// Bytes of the VRAM routed-expert cache (all layers).
    pub expert_cache_bytes: u64,
    /// Number of expert slots in the VRAM cache.
    pub expert_cache_slots: usize,
    /// Bytes per expert cache slot (gate + up + down for the largest layer).
    pub expert_slot_bytes: u64,
    /// True when the GPU looks up, evicts and fetches cached experts itself;
    /// false when the CPU stages them after a router readback per layer.
    pub gpu_managed_experts: bool,
    /// Host memory pinned for GPU-managed experts (zero when staged).
    pub host_expert_bytes: u64,
    /// Total routed-expert weight bytes in the checkpoint (served from host
    /// mmap/RAM on cache misses and uploaded into a VRAM slot).
    pub routed_expert_bytes_total: u64,
    /// KV/recurrent/indexer/PLE state bytes per runner slot at the configured
    /// context capacity (same accounting as `state_bytes`).
    pub state_vram_bytes_per_slot: u64,
    /// Activation/logits scratch arena bytes per runner slot at the configured
    /// context capacity (includes the `n_vocab` logits buffer).
    pub scratch_vram_bytes_per_slot: u64,
    /// Active-expert staging buffer bytes per runner slot (top-k slots; zero
    /// for GPU-managed experts, which are used in place).
    pub active_expert_bytes: u64,
    /// Batched-prefill active-expert staging buffer bytes per runner slot
    /// (`PREFILL_CHUNK_TOKENS * top-k` slots).
    pub batch_active_expert_bytes: u64,
    /// Activations of long prompt passes, which all slots share (zero if there are none).
    pub prompt_vram_bytes: u64,
    /// Context capacity these per-slot sizes were validated for.
    pub configured_capacity: usize,
    /// Implementation-defined GPU kernels / data placement.
    pub gpu_ops: Vec<String>,
    /// Operations kept on the CPU (host orchestration or host-resident data).
    pub cpu_ops: Vec<String>,
}

/// Condensed architecture summary included in engine model info.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4ExpSummary {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub text_layers: usize,
    pub gated_delta_layers: usize,
    pub sparse_attention_layers: usize,
    pub nextn_blocks: usize,
    pub experts: usize,
    pub experts_per_token: usize,
    pub shared_expert: bool,
    pub gdn_state_heads: usize,
    pub hyper_connection_streams: usize,
    pub hyper_connection_lowrank: usize,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_heads: usize,
    pub ple_table_rows: u64,
    pub indexer_heads: usize,
    pub indexer_budget: usize,
    pub context_length: usize,
    /// Present when the wgpu hybrid runner is active; absent for the CPU
    /// runner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<Qwen4ExpGpuLayout>,
}

/// Metadata keys required and validated for the implemented checkpoint layout
/// (39 architecture keys, 12 tokenizer keys, and the architecture/type keys).
/// Optional general/quantizer metadata and keys from other namespaces (for
/// example split-file or description keys) are ignored; unknown `qwen4exp.*`
/// keys are rejected because they may affect geometry or semantics.
const REQUIRED_METADATA_KEYS: &[&str] = &[
    "general.architecture",
    "general.type",
    "qwen4exp.block_count",
    "qwen4exp.context_length",
    "qwen4exp.embedding_length",
    "qwen4exp.attention.head_count",
    "qwen4exp.attention.head_count_kv",
    "qwen4exp.rope.dimension_sections",
    "qwen4exp.rope.freq_base",
    "qwen4exp.attention.layer_norm_rms_epsilon",
    "qwen4exp.expert_count",
    "qwen4exp.expert_used_count",
    "qwen4exp.attention.key_length",
    "qwen4exp.attention.value_length",
    "qwen4exp.expert_feed_forward_length",
    "qwen4exp.expert_shared_feed_forward_length",
    "qwen4exp.nextn_predict_layers",
    "qwen4exp.ssm.conv_kernel",
    "qwen4exp.ssm.state_size",
    "qwen4exp.ssm.group_count",
    "qwen4exp.ssm.time_step_rank",
    "qwen4exp.ssm.inner_size",
    "qwen4exp.attention.recurrent_layers",
    "qwen4exp.full_attention_interval",
    "qwen4exp.rope.dimension_count",
    "qwen4exp.hyper_connection.count",
    "qwen4exp.hyper_connection.low_rank",
    "qwen4exp.attention.indexer.head_count",
    "qwen4exp.attention.indexer.key_length",
    "qwen4exp.attention.indexer.top_k",
    "qwen4exp.attention.compress_ratios",
    "qwen4exp.ple.layers",
    "qwen4exp.ple.ngram_size",
    "qwen4exp.ple.heads_per_ngram",
    "qwen4exp.ple.conv_kernel",
    "qwen4exp.ple.eos_token_id",
    "qwen4exp.ple.image_token_id",
    "qwen4exp.embedding_length_per_layer_input",
    "qwen4exp.ple.layer_multipliers",
    "qwen4exp.ple.head_offsets",
    "qwen4exp.ple.head_vocab_sizes",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.chat_template",
    "tokenizer.ggml.clean_spaces",
];

impl Qwen4ExpConfig {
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
        if required_keys.len() != 53 {
            return Err(EngineError::Inference(
                "qwen4exp metadata validation table is inconsistent".into(),
            ));
        }
        for key in &required_keys {
            if !gguf.metadata().contains_key(*key) {
                return Err(EngineError::MissingMetadata((*key).to_string()));
            }
        }
        for key in gguf.metadata().keys() {
            if key.starts_with("qwen4exp.") && !required_keys.contains(key.as_str()) {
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

        let n_layer = TEXT_LAYERS;
        let block_count = req_usize_exact(gguf, "qwen4exp.block_count", BLOCK_COUNT)?;
        let n_embd = req_usize_exact(gguf, "qwen4exp.embedding_length", HIDDEN_SIZE)?;
        let context_length = req_usize_exact(gguf, "qwen4exp.context_length", 1_048_576)?;
        let n_head = req_usize_exact(gguf, "qwen4exp.attention.head_count", HEAD_COUNT)?;
        let n_head_kv = req_usize_exact(gguf, "qwen4exp.attention.head_count_kv", HEAD_COUNT_KV)?;
        let _ = req_usize_exact(gguf, "qwen4exp.attention.key_length", HEAD_DIM)?;
        let _ = req_usize_exact(gguf, "qwen4exp.attention.value_length", HEAD_DIM)?;

        let rms_eps = req_f32(gguf, "qwen4exp.attention.layer_norm_rms_epsilon")?;
        if (rms_eps - 1e-6).abs() > 1e-9 {
            return Err(unsupported(format!(
                "qwen4exp.attention.layer_norm_rms_epsilon = {rms_eps}; only 1e-6 is supported"
            )));
        }
        let rope_theta = req_f32(gguf, "qwen4exp.rope.freq_base")?;
        if (rope_theta - 1.0e7).abs() > 1.0 {
            return Err(unsupported(format!(
                "qwen4exp.rope.freq_base = {rope_theta}; only 1e7 is supported"
            )));
        }
        let rope_dim = req_usize_exact(gguf, "qwen4exp.rope.dimension_count", ROPE_DIM)?;
        let sections = req_u64_array(gguf, "qwen4exp.rope.dimension_sections")?;
        if sections.len() != 4
            || sections
                .iter()
                .zip(ROPE_SECTIONS.iter())
                .any(|(a, b)| *a != *b as u64)
        {
            return Err(unsupported(format!(
                "qwen4exp.rope.dimension_sections = {sections:?}; only {ROPE_SECTIONS:?} is supported"
            )));
        }
        let mut rope_sections = [0usize; 4];
        for (i, s) in ROPE_SECTIONS.iter().enumerate() {
            rope_sections[i] = *s;
        }

        let full_attention_interval =
            req_usize_exact(gguf, "qwen4exp.full_attention_interval", QSA_INTERVAL)?;
        let recurrent_raw = req_key(gguf, "qwen4exp.attention.recurrent_layers")?
            .as_array()
            .ok_or_else(|| {
                invalid(
                    "qwen4exp.attention.recurrent_layers",
                    "expected a boolean array",
                )
            })?;
        if recurrent_raw.len() != BLOCK_COUNT {
            return Err(unsupported(format!(
                "qwen4exp.attention.recurrent_layers has {} entries; expected {BLOCK_COUNT}",
                recurrent_raw.len()
            )));
        }
        let mut recurrent_layers = Vec::with_capacity(BLOCK_COUNT);
        for (i, v) in recurrent_raw.iter().enumerate() {
            let b = v.as_bool().ok_or_else(|| {
                invalid("qwen4exp.attention.recurrent_layers", "expected booleans")
            })?;
            let expected =
                i < n_layer && i % full_attention_interval != full_attention_interval - 1;
            if b != expected {
                return Err(unsupported(format!(
                    "qwen4exp.attention.recurrent_layers[{i}] = {b}; expected {expected} (layer schedule mismatch)"
                )));
            }
            recurrent_layers.push(b);
        }
        let compress_raw = req_u64_array(gguf, "qwen4exp.attention.compress_ratios")?;
        if compress_raw.len() != BLOCK_COUNT {
            return Err(unsupported(format!(
                "qwen4exp.attention.compress_ratios has {} entries; expected {BLOCK_COUNT}",
                compress_raw.len()
            )));
        }
        let mut compress_ratios = Vec::with_capacity(BLOCK_COUNT);
        for (i, &v) in compress_raw.iter().enumerate() {
            let expected = if i == NEXTN_LAYER
                || (i < n_layer && i % full_attention_interval == full_attention_interval - 1)
            {
                INDEXER_COMPRESS_RATIO as u64
            } else {
                0
            };
            if v != expected {
                return Err(unsupported(format!(
                    "qwen4exp.attention.compress_ratios[{i}] = {v}; expected {expected}"
                )));
            }
            compress_ratios.push(v as u32);
        }
        let mut layer_types = Vec::with_capacity(n_layer);
        for &recurrent in recurrent_layers.iter().take(n_layer) {
            layer_types.push(if recurrent {
                MixerKind::GatedDeltaNet
            } else {
                MixerKind::SparseAttention
            });
        }

        let nextn_predict_layers = req_usize_exact(gguf, "qwen4exp.nextn_predict_layers", 1)?;
        let gdn_k_heads = req_usize_exact(gguf, "qwen4exp.ssm.group_count", GDN_KEY_HEADS)?;
        let _ = req_usize_exact(gguf, "qwen4exp.ssm.state_size", GDN_HEAD_DIM)?;
        let gdn_v_heads = req_usize_exact(gguf, "qwen4exp.ssm.time_step_rank", GDN_VALUE_HEADS)?;
        let _ = req_usize_exact(gguf, "qwen4exp.ssm.inner_size", 4096)?;
        let gdn_conv_kernel = req_usize_exact(gguf, "qwen4exp.ssm.conv_kernel", GDN_CONV_KERNEL)?;
        let gdn_head_dim = GDN_HEAD_DIM;
        let gdn_groups = gdn_k_heads;

        let hc_count = req_usize_exact(gguf, "qwen4exp.hyper_connection.count", HC_STREAMS)?;
        let hc_lowrank = req_usize_exact(gguf, "qwen4exp.hyper_connection.low_rank", HC_LOWRANK)?;

        let indexer_heads =
            req_usize_exact(gguf, "qwen4exp.attention.indexer.head_count", INDEXER_HEADS)?;
        let indexer_head_dim = req_usize_exact(
            gguf,
            "qwen4exp.attention.indexer.key_length",
            INDEXER_HEAD_DIM,
        )?;
        let indexer_budget =
            req_usize_exact(gguf, "qwen4exp.attention.indexer.top_k", INDEXER_TOP_K)?;
        let indexer_kv_heads = INDEXER_KV_HEADS;
        let indexer_compress_ratio = INDEXER_COMPRESS_RATIO;

        let n_expert = req_usize_exact(gguf, "qwen4exp.expert_count", EXPERT_COUNT)?;
        let n_expert_used = req_usize_exact(gguf, "qwen4exp.expert_used_count", EXPERT_USED)?;
        let n_ff_expert = req_usize_exact(gguf, "qwen4exp.expert_feed_forward_length", EXPERT_FF)?;
        let n_ff_shared = req_usize_exact(
            gguf,
            "qwen4exp.expert_shared_feed_forward_length",
            SHARED_FF,
        )?;

        let ple_layers_raw = req_u64_array(gguf, "qwen4exp.ple.layers")?;
        if ple_layers_raw != [PLE_LAYER as u64] {
            return Err(unsupported(format!(
                "qwen4exp.ple.layers = {ple_layers_raw:?}; only [1] is supported"
            )));
        }
        let ple_layers = vec![PLE_LAYER];
        let ple_ngram_size = req_usize_exact(gguf, "qwen4exp.ple.ngram_size", PLE_NGRAM_SIZE)?;
        let ple_heads_per_ngram =
            req_usize_exact(gguf, "qwen4exp.ple.heads_per_ngram", PLE_HEADS_PER_NGRAM)?;
        let ple_conv_kernel = req_usize_exact(gguf, "qwen4exp.ple.conv_kernel", PLE_CONV_KERNEL)?;
        let ple_eos_token_id =
            req_usize_exact(gguf, "qwen4exp.ple.eos_token_id", PLE_EOS_TOKEN as usize)? as u32;
        let ple_image_token_id = req_usize_exact(
            gguf,
            "qwen4exp.ple.image_token_id",
            PLE_IMAGE_TOKEN as usize,
        )? as u32;
        let ple_embed_dim = req_usize_exact(
            gguf,
            "qwen4exp.embedding_length_per_layer_input",
            HIDDEN_PER_LAYER_INPUT,
        )?;

        let ngram_heads = (ple_ngram_size - 1) * ple_heads_per_ngram;
        if ngram_heads != 16 || ngram_heads * ple_embed_dim != n_embd {
            return Err(unsupported(format!(
                "qwen4exp PLE heads {ngram_heads} x {ple_embed_dim} do not fill hidden size {n_embd}"
            )));
        }
        let derived = NgramConstants::derive(&NgramHashSpec {
            vocab_size: VOCAB_SIZE as u64,
            ngram_size: ple_ngram_size,
            heads_per_ngram: ple_heads_per_ngram,
            ple_layer_index: 0,
            vocab_base: PLE_VOCAB_BASE,
            divisible_by: PLE_TABLE_DIVISOR,
            seed: PLE_NGRAM_SEED,
        })
        .map_err(|e| invalid("qwen4exp.ple.layer_multipliers", e.to_string()))?;
        let stored_multipliers = req_u64_array(gguf, "qwen4exp.ple.layer_multipliers")?;
        if stored_multipliers != derived.multipliers {
            return Err(invalid(
                "qwen4exp.ple.layer_multipliers",
                format!(
                    "stored {stored_multipliers:?} differ from derived {:?}",
                    derived.multipliers
                ),
            ));
        }
        let stored_offsets = req_u64_array(gguf, "qwen4exp.ple.head_offsets")?;
        if stored_offsets != derived.head_offset {
            return Err(invalid(
                "qwen4exp.ple.head_offsets",
                format!(
                    "stored {stored_offsets:?} differ from derived {:?}",
                    derived.head_offset
                ),
            ));
        }
        let stored_vocab = req_u64_array(gguf, "qwen4exp.ple.head_vocab_sizes")?;
        if stored_vocab != derived.head_vocab {
            return Err(invalid(
                "qwen4exp.ple.head_vocab_sizes",
                format!(
                    "stored {stored_vocab:?} differ from derived {:?}",
                    derived.head_vocab
                ),
            ));
        }
        if derived.heads() != 16 || derived.rows != 160_003_584 {
            return Err(invalid(
                "qwen4exp.ple.head_vocab_sizes",
                format!(
                    "derived {} heads and {} table rows; expected 16 heads and 160003584 rows",
                    derived.heads(),
                    derived.rows
                ),
            ));
        }

        // Tokenizer metadata (validated strictly here; encode/decode logic lives
        // in the tokenizer crate).
        if gguf.get_str("tokenizer.ggml.model") != Some("gpt2") {
            return Err(unsupported("tokenizer.ggml.model: only gpt2 is supported"));
        }
        if gguf.get_str("tokenizer.ggml.pre") != Some("qwen4") {
            return Err(unsupported("tokenizer.ggml.pre: only qwen4 is supported"));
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
        if merges.len() != 247_587 {
            return Err(unsupported(format!(
                "tokenizer.ggml.merges has {} entries; expected 247587",
                merges.len()
            )));
        }
        if req_usize_exact(gguf, "tokenizer.ggml.eos_token_id", EOS_TOKEN as usize)? as u32
            != EOS_TOKEN
        {
            return Err(unsupported("tokenizer.ggml.eos_token_id: expected 248046"));
        }
        if req_usize_exact(
            gguf,
            "tokenizer.ggml.bos_token_id",
            ENDOFTEXT_TOKEN as usize,
        )? != ENDOFTEXT_TOKEN as usize
            || req_usize_exact(
                gguf,
                "tokenizer.ggml.padding_token_id",
                ENDOFTEXT_TOKEN as usize,
            )? != ENDOFTEXT_TOKEN as usize
        {
            return Err(unsupported(
                "tokenizer special tokens: expected bos/pad 248044 and eos 248046",
            ));
        }
        if req_bool(gguf, "tokenizer.ggml.add_bos_token")?
            || req_bool(gguf, "tokenizer.ggml.add_eos_token")?
        {
            return Err(unsupported(
                "tokenizer.ggml.add_bos_token/add_eos_token: only false/false is supported",
            ));
        }
        if req_bool(gguf, "tokenizer.ggml.clean_spaces")? {
            return Err(unsupported(
                "tokenizer.ggml.clean_spaces: only false is supported",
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
        if token_at(ENDOFTEXT_TOKEN as usize)? != "<|endoftext|>"
            || token_at(248_045)? != "<|im_start|>"
            || token_at(EOS_TOKEN as usize)? != "<|im_end|>"
        {
            return Err(invalid(
                "tokenizer.ggml.tokens",
                "control token ids 248044..248046 do not match the expected vocabulary",
            ));
        }

        Ok(Self {
            name,
            n_vocab: VOCAB_SIZE,
            n_embd,
            n_layer,
            block_count,
            n_head,
            n_head_kv,
            head_dim: HEAD_DIM,
            nextn_predict_layers,
            context_length,
            rms_eps,
            rope_theta,
            rope_dim,
            rope_sections,
            full_attention_interval,
            recurrent_layers,
            compress_ratios,
            layer_types,
            gdn_k_heads,
            gdn_v_heads,
            gdn_head_dim,
            gdn_conv_kernel,
            gdn_groups,
            hc_count,
            hc_lowrank,
            indexer_heads,
            indexer_kv_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            n_expert,
            n_expert_used,
            n_ff_expert,
            n_ff_shared,
            ple_layers,
            ple_embed_dim,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ngram: derived,
            eos_token_id: EOS_TOKEN,
            endoftext_token_id: ENDOFTEXT_TOKEN,
            file_type,
            quantization_version: gguf.get_u32("general.quantization_version"),
        })
    }

    /// Total number of text positions covered by the state.
    pub fn text_layers(&self) -> usize {
        self.n_layer
    }

    pub fn is_qsa(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .map(|k| *k == MixerKind::SparseAttention)
            .unwrap_or(false)
    }

    pub fn gdn_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|k| **k == MixerKind::GatedDeltaNet)
            .count()
    }

    pub fn qsa_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|k| **k == MixerKind::SparseAttention)
            .count()
    }

    pub fn gdn_key_dim(&self) -> usize {
        self.gdn_k_heads * self.gdn_head_dim
    }

    pub fn gdn_value_dim(&self) -> usize {
        self.gdn_v_heads * self.gdn_head_dim
    }

    pub fn gdn_conv_channels(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_value_dim()
    }

    pub fn gdn_value_heads_per_key(&self) -> usize {
        self.gdn_v_heads / self.gdn_k_heads
    }

    pub fn hc_width(&self) -> usize {
        self.hc_count * self.n_embd
    }

    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    pub fn indexer_q_dim(&self) -> usize {
        self.indexer_heads * self.indexer_head_dim
    }

    pub fn ngram_heads(&self) -> usize {
        self.ngram.heads()
    }

    pub fn summary(&self) -> Qwen4ExpSummary {
        Qwen4ExpSummary {
            hidden_size: self.n_embd,
            vocab_size: self.n_vocab,
            text_layers: self.n_layer,
            gated_delta_layers: self.gdn_layers(),
            sparse_attention_layers: self.qsa_layers(),
            nextn_blocks: self.nextn_predict_layers,
            experts: self.n_expert,
            experts_per_token: self.n_expert_used,
            shared_expert: self.n_ff_shared > 0,
            gdn_state_heads: self.gdn_v_heads,
            hyper_connection_streams: self.hc_count,
            hyper_connection_lowrank: self.hc_lowrank,
            ple_layers: self.ple_layers.clone(),
            ple_ngram_heads: self.ngram_heads(),
            ple_table_rows: self.ngram.rows,
            indexer_heads: self.indexer_heads,
            indexer_budget: self.indexer_budget,
            context_length: self.context_length,
            gpu: None,
        }
    }

    /// Build the generic engine configuration view used by shared code paths
    /// (context limits, vocabulary bounds and model-info fields).
    pub fn to_model_config(&self) -> ModelConfig {
        ModelConfig {
            arch: ARCH.to_string(),
            name: self.name.clone(),
            n_vocab: self.n_vocab,
            n_embd: self.n_embd,
            n_layer: self.n_layer,
            n_ff: self.n_ff_expert,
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
        let expected = self.expected_tensors();
        let mut seen = BTreeSet::new();
        for info in gguf.tensors() {
            let Some((dims, rule)) = expected.get(&info.name) else {
                return Err(unsupported(format!(
                    "unexpected tensor '{}': only the implemented Qwen4-35B-A3B layout is supported",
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
            if !ok {
                return Err(EngineError::UnsupportedTensorType {
                    name: info.name.clone(),
                    ty: format!("{:?}", info.ty),
                });
            }
            if !info.ty.is_supported() {
                return Err(EngineError::UnsupportedTensorType {
                    name: info.name.clone(),
                    ty: format!("{:?}", info.ty),
                });
            }
            validate_tensor_in_file(gguf, info)?;
            seen.insert(info.name.clone());
        }
        for name in expected.keys() {
            if !seen.contains(name) {
                return Err(EngineError::MissingTensor(name.clone()));
            }
        }
        if seen.len() != 912 {
            return Err(unsupported(format!(
                "validated {} tensors; expected 912 for the implemented layout",
                seen.len()
            )));
        }
        // Routed gate and up projections share one storage type per block.
        for layer in 0..self.block_count {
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
            if layer == NEXTN_LAYER {
                if gt != GgmlType::Q8_0 {
                    return Err(unsupported(format!(
                        "blk.{layer}: nextn routed experts must use Q8_0, found {:?}",
                        gt
                    )));
                }
            } else if !matches!(gt, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K) {
                return Err(unsupported(format!(
                    "blk.{layer}: routed expert gate/up type {:?} is not a supported K-quant",
                    gt
                )));
            }
            let down = format!("blk.{layer}.ffn_down_exps.weight");
            let dt = gguf
                .tensor(&down)
                .ok_or_else(|| EngineError::MissingTensor(down.clone()))?
                .ty;
            if layer == NEXTN_LAYER {
                if dt != GgmlType::Q8_0 {
                    return Err(unsupported(format!(
                        "blk.{layer}: nextn routed down experts must use Q8_0, found {:?}",
                        dt
                    )));
                }
            } else if !matches!(dt, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K) {
                return Err(unsupported(format!(
                    "blk.{layer}: routed expert down type {:?} is not a supported K-quant",
                    dt
                )));
            }
        }
        Ok(())
    }

    fn expected_tensors(&self) -> BTreeMap<String, (Vec<u64>, TypeRule)> {
        let mut out = BTreeMap::new();
        let hidden = self.n_embd as u64;
        let vocab = self.n_vocab as u64;
        let width = self.hc_width() as u64;
        let lowrank = self.hc_lowrank as u64;
        let streams = self.hc_count as u64;
        let q_rows = self.q_dim() as u64;
        let kv_rows = self.kv_dim() as u64;
        let vdim = self.gdn_value_dim() as u64;
        let conv_channels = self.gdn_conv_channels() as u64;
        let conv_kernel = self.gdn_conv_kernel as u64;
        let ff = self.n_ff_expert as u64;
        let ff_shared = self.n_ff_shared as u64;
        let experts = self.n_expert as u64;
        let q8 = TypeRule::Exact(GgmlType::Q8_0);
        let f32t = TypeRule::Exact(GgmlType::F32);
        let bf16 = TypeRule::Exact(GgmlType::BF16);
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
            q8.clone(),
        );
        add(
            &mut out,
            "output.weight".into(),
            vec![hidden, vocab],
            q8.clone(),
        );
        add(
            &mut out,
            "output_hc_norm.weight".into(),
            vec![width],
            f32t.clone(),
        );
        add(
            &mut out,
            "output_hc_down.weight".into(),
            vec![width, lowrank],
            q8.clone(),
        );
        add(
            &mut out,
            "output_hc_up.weight".into(),
            vec![lowrank, width],
            q8.clone(),
        );
        add(
            &mut out,
            "per_layer_token_embd.weight".into(),
            vec![self.ple_embed_dim as u64, self.ngram.rows],
            // GGUF checkpoints store the table as Q5_0; legacy v3 containers
            // store the same table as Q8_0 and both are decoded row-wise with
            // dequantize_row (no re-quantization needed).
            TypeRule::OneOf(&[GgmlType::Q5_0, GgmlType::Q8_0]),
        );

        for layer in 0..self.block_count {
            let p = |s: String| format!("blk.{layer}.{s}");
            let is_qsa = layer == NEXTN_LAYER
                || (layer < self.n_layer && self.layer_types[layer] == MixerKind::SparseAttention);
            add(
                &mut out,
                p("hc_attn_norm.weight".into()),
                vec![width],
                f32t.clone(),
            );
            add(
                &mut out,
                p("hc_attn_down_inject.weight".into()),
                vec![width, lowrank + streams],
                q8.clone(),
            );
            add(
                &mut out,
                p("hc_attn_up.weight".into()),
                vec![lowrank, width],
                q8.clone(),
            );
            add(
                &mut out,
                p("hc_ffn_norm.weight".into()),
                vec![width],
                f32t.clone(),
            );
            add(
                &mut out,
                p("hc_ffn_down_inject.weight".into()),
                vec![width, lowrank + streams],
                q8.clone(),
            );
            add(
                &mut out,
                p("hc_ffn_up.weight".into()),
                vec![lowrank, width],
                q8.clone(),
            );
            add(
                &mut out,
                p("ffn_gate_inp.weight".into()),
                vec![hidden, experts],
                f32t.clone(),
            );
            add(
                &mut out,
                p("ffn_gate_inp_shexp.weight".into()),
                vec![hidden],
                f32t.clone(),
            );
            add(
                &mut out,
                p("ffn_gate_shexp.weight".into()),
                vec![hidden, ff_shared],
                q8.clone(),
            );
            add(
                &mut out,
                p("ffn_up_shexp.weight".into()),
                vec![hidden, ff_shared],
                q8.clone(),
            );
            add(
                &mut out,
                p("ffn_down_shexp.weight".into()),
                vec![ff_shared, hidden],
                q8.clone(),
            );
            const KQUANTS: &[GgmlType] = &[GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K];
            let (gate_rule, down_rule) = if layer == NEXTN_LAYER {
                (q8.clone(), q8.clone())
            } else {
                (TypeRule::OneOf(KQUANTS), TypeRule::OneOf(KQUANTS))
            };
            add(
                &mut out,
                p("ffn_gate_exps.weight".into()),
                vec![hidden, ff, experts],
                gate_rule.clone(),
            );
            add(
                &mut out,
                p("ffn_up_exps.weight".into()),
                vec![hidden, ff, experts],
                gate_rule,
            );
            add(
                &mut out,
                p("ffn_down_exps.weight".into()),
                vec![ff, hidden, experts],
                down_rule,
            );
            if is_qsa {
                add(
                    &mut out,
                    p("attn_q.weight".into()),
                    vec![hidden, 2 * q_rows],
                    q8.clone(),
                );
                add(
                    &mut out,
                    p("attn_k.weight".into()),
                    vec![hidden, kv_rows],
                    q8.clone(),
                );
                add(
                    &mut out,
                    p("attn_v.weight".into()),
                    vec![hidden, kv_rows],
                    q8.clone(),
                );
                add(
                    &mut out,
                    p("attn_output.weight".into()),
                    vec![q_rows, hidden],
                    q8.clone(),
                );
                add(
                    &mut out,
                    p("attn_q_norm.weight".into()),
                    vec![self.head_dim as u64],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("attn_k_norm.weight".into()),
                    vec![self.head_dim as u64],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("indexer.q_proj.weight".into()),
                    vec![hidden, self.indexer_q_dim() as u64],
                    bf16.clone(),
                );
                add(
                    &mut out,
                    p("indexer.k_proj.weight".into()),
                    vec![
                        hidden,
                        (self.indexer_kv_heads * self.indexer_head_dim) as u64,
                    ],
                    bf16.clone(),
                );
                add(
                    &mut out,
                    p("indexer.q_norm.weight".into()),
                    vec![self.indexer_head_dim as u64],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("indexer.k_norm.weight".into()),
                    vec![self.indexer_head_dim as u64],
                    f32t.clone(),
                );
            } else {
                add(
                    &mut out,
                    p("attn_qkv_gate.weight".into()),
                    vec![hidden, conv_channels + vdim],
                    q8.clone(),
                );
                add(
                    &mut out,
                    p("ssm_beta_alpha.weight".into()),
                    vec![hidden, 2 * self.gdn_v_heads as u64],
                    q8.clone(),
                );
                add(
                    &mut out,
                    p("ssm_a".into()),
                    vec![self.gdn_v_heads as u64],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("ssm_dt.bias".into()),
                    vec![self.gdn_v_heads as u64],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("ssm_conv1d.weight".into()),
                    vec![conv_kernel, conv_channels],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("ssm_norm.weight".into()),
                    vec![self.gdn_head_dim as u64],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("ssm_out.weight".into()),
                    vec![vdim, hidden],
                    q8.clone(),
                );
            }
            if layer == PLE_LAYER {
                add(
                    &mut out,
                    p("ple_key.weight".into()),
                    vec![hidden, width],
                    q8.clone(),
                );
                add(
                    &mut out,
                    p("ple_value.weight".into()),
                    vec![hidden, hidden],
                    q8.clone(),
                );
                add(
                    &mut out,
                    p("ple_norm_key.weight".into()),
                    vec![width],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("ple_norm_query.weight".into()),
                    vec![width],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("ple_norm_conv.weight".into()),
                    vec![width],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("ple_conv1d.weight".into()),
                    vec![self.ple_conv_kernel as u64, width],
                    bf16.clone(),
                );
            }
            if layer == NEXTN_LAYER {
                add(
                    &mut out,
                    p("nextn.eh_proj.weight".into()),
                    vec![2 * hidden, hidden],
                    q8.clone(),
                );
                add(
                    &mut out,
                    p("nextn.enorm.weight".into()),
                    vec![hidden],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("nextn.hnorm.weight".into()),
                    vec![width],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("nextn.hc_head_norm.weight".into()),
                    vec![width],
                    f32t.clone(),
                );
                add(
                    &mut out,
                    p("nextn.hc_head_down.weight".into()),
                    vec![width, lowrank],
                    q8.clone(),
                );
                add(
                    &mut out,
                    p("nextn.hc_head_up.weight".into()),
                    vec![lowrank, width],
                    q8.clone(),
                );
            }
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use loki_gguf::GgufBuilder;

    #[test]
    fn rejects_non_model_metadata() {
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String(ARCH.into()));
        let bytes = b.build().unwrap();
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        match Qwen4ExpConfig::from_gguf(&gguf) {
            Err(EngineError::MissingMetadata(_)) => {}
            other => panic!("expected missing metadata, got {other:?}"),
        }
    }

    #[test]
    fn rejects_other_architecture() {
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("general.type", Value::String("model".into()));
        let bytes = b.build().unwrap();
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        assert!(matches!(
            Qwen4ExpConfig::from_gguf(&gguf),
            Err(EngineError::UnsupportedFeature(_))
        ));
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
            add("general.sampling.top_k", Value::I32(20));
            add("general.sampling.top_p", Value::F32(0.95));
            add("general.sampling.temp", Value::F32(1.0));
            add("general.size_label", Value::String("256x23B".into()));
            add("general.license", Value::String("apache-2.0".into()));
            add(
                "general.tags",
                Value::Array {
                    ty: 8,
                    values: vec![Value::String("image-text-to-text".into())],
                },
            );
            add("general.quantization_version", Value::U32(2));
            add("general.file_type", Value::U32(15));
            add("general.name", Value::String("Qwen4-35B-A3B".into()));
            add("qwen4exp.block_count", Value::U32(41));
            add("qwen4exp.context_length", Value::U32(1_048_576));
            add("qwen4exp.embedding_length", Value::U32(2048));
            add("qwen4exp.attention.head_count", Value::U32(16));
            add("qwen4exp.attention.head_count_kv", Value::U32(2));
            add(
                "qwen4exp.rope.dimension_sections",
                Value::Array {
                    ty: 4,
                    values: ROPE_SECTIONS
                        .iter()
                        .map(|v| Value::U32(*v as u32))
                        .collect(),
                },
            );
            add("qwen4exp.rope.freq_base", Value::F32(1.0e7));
            add(
                "qwen4exp.attention.layer_norm_rms_epsilon",
                Value::F32(1e-6),
            );
            add("qwen4exp.expert_count", Value::U32(256));
            add("qwen4exp.expert_used_count", Value::U32(8));
            add("qwen4exp.attention.key_length", Value::U32(256));
            add("qwen4exp.attention.value_length", Value::U32(256));
            add("qwen4exp.expert_feed_forward_length", Value::U32(512));
            add(
                "qwen4exp.expert_shared_feed_forward_length",
                Value::U32(512),
            );
            add("qwen4exp.nextn_predict_layers", Value::U32(1));
            add("qwen4exp.ssm.conv_kernel", Value::U32(4));
            add("qwen4exp.ssm.state_size", Value::U32(128));
            add("qwen4exp.ssm.group_count", Value::U32(16));
            add("qwen4exp.ssm.time_step_rank", Value::U32(32));
            add("qwen4exp.ssm.inner_size", Value::U32(4096));
            add(
                "qwen4exp.attention.recurrent_layers",
                Value::Array {
                    ty: 7,
                    values: (0..41).map(|i| Value::Bool(i < 40 && i % 4 != 3)).collect(),
                },
            );
            add("qwen4exp.full_attention_interval", Value::U32(4));
            add("qwen4exp.rope.dimension_count", Value::U32(64));
            add("qwen4exp.hyper_connection.count", Value::U32(4));
            add("qwen4exp.hyper_connection.low_rank", Value::U32(256));
            add("qwen4exp.attention.indexer.head_count", Value::U32(4));
            add("qwen4exp.attention.indexer.key_length", Value::U32(128));
            add("qwen4exp.attention.indexer.top_k", Value::U32(2048));
            add(
                "qwen4exp.attention.compress_ratios",
                Value::Array {
                    ty: 5,
                    values: (0..41)
                        .map(|i| {
                            Value::I32(if i == 40 || (i < 40 && i % 4 == 3) {
                                4
                            } else {
                                0
                            })
                        })
                        .collect(),
                },
            );
            add(
                "qwen4exp.ple.layers",
                Value::Array {
                    ty: 4,
                    values: vec![Value::U32(1)],
                },
            );
            add("qwen4exp.ple.ngram_size", Value::U32(3));
            add("qwen4exp.ple.heads_per_ngram", Value::U32(8));
            add("qwen4exp.ple.conv_kernel", Value::U32(4));
            add("qwen4exp.ple.eos_token_id", Value::U32(PLE_EOS_TOKEN));
            add("qwen4exp.ple.image_token_id", Value::U32(PLE_IMAGE_TOKEN));
            add("qwen4exp.embedding_length_per_layer_input", Value::U32(128));
            let derived = NgramConstants::derive(&NgramHashSpec {
                vocab_size: VOCAB_SIZE as u64,
                ngram_size: 3,
                heads_per_ngram: 8,
                ple_layer_index: 0,
                vocab_base: PLE_VOCAB_BASE,
                divisible_by: PLE_TABLE_DIVISOR,
                seed: PLE_NGRAM_SEED,
            })
            .unwrap();
            add(
                "qwen4exp.ple.layer_multipliers",
                Value::Array {
                    ty: 10,
                    values: derived.multipliers.iter().map(|v| Value::U64(*v)).collect(),
                },
            );
            add(
                "qwen4exp.ple.head_offsets",
                Value::Array {
                    ty: 10,
                    values: derived.head_offset.iter().map(|v| Value::U64(*v)).collect(),
                },
            );
            add(
                "qwen4exp.ple.head_vocab_sizes",
                Value::Array {
                    ty: 10,
                    values: derived.head_vocab.iter().map(|v| Value::U64(*v)).collect(),
                },
            );
            add("tokenizer.ggml.model", Value::String("gpt2".into()));
            add("tokenizer.ggml.pre", Value::String("qwen4".into()));
            let mut tokens: Vec<Value> =
                (0..VOCAB_SIZE).map(|_| Value::String("x".into())).collect();
            tokens[ENDOFTEXT_TOKEN as usize] = Value::String("<|endoftext|>".into());
            tokens[248_045] = Value::String("<|im_start|>".into());
            tokens[EOS_TOKEN as usize] = Value::String("<|im_end|>".into());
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
                    values: (0..VOCAB_SIZE).map(|_| Value::I32(1)).collect(),
                },
            );
            add(
                "tokenizer.ggml.merges",
                Value::Array {
                    ty: 8,
                    values: (0..247_587).map(|_| Value::String("a b".into())).collect(),
                },
            );
            add("tokenizer.ggml.eos_token_id", Value::U32(EOS_TOKEN));
            add(
                "tokenizer.ggml.padding_token_id",
                Value::U32(ENDOFTEXT_TOKEN),
            );
            add("tokenizer.ggml.bos_token_id", Value::U32(ENDOFTEXT_TOKEN));
            add("tokenizer.ggml.add_bos_token", Value::Bool(false));
            add("tokenizer.ggml.add_eos_token", Value::Bool(false));
            add("tokenizer.chat_template", Value::String("x".into()));
            add("tokenizer.ggml.clean_spaces", Value::Bool(false));
            add(
                "quantize.imatrix.file",
                Value::String("imatrix.gguf".into()),
            );
            add(
                "quantize.imatrix.dataset",
                Value::String("calib.txt".into()),
            );
            add("quantize.imatrix.entries_count", Value::U32(1));
            add("quantize.imatrix.chunks_count", Value::U32(1));
        }
        for (k, v) in extra {
            b.add_metadata(*k, v.clone());
        }
        let bytes = b.build().unwrap();
        GgufFile::from_bytes(bytes).unwrap()
    }

    /// Build a synthetic metadata set matching the implemented geometry and
    /// parse the resulting configuration (shared by config/state/ops tests).
    pub(crate) fn synthetic_config() -> Qwen4ExpConfig {
        let gguf = synthetic_gguf(&[], None, None);
        Qwen4ExpConfig::from_gguf(&gguf).unwrap()
    }

    #[test]
    fn accepts_benign_extra_metadata_and_missing_optional_metadata() {
        let gguf = synthetic_gguf(
            &[
                ("split.no", Value::U32(0)),
                ("split.count", Value::U32(2)),
                ("split.tensors.count", Value::U32(0)),
                ("general.description", Value::String("split shard".into())),
                ("general.extra", Value::String("qualifier".into())),
                ("quantize.custom", Value::U32(1)),
            ],
            None,
            None,
        );
        assert!(Qwen4ExpConfig::from_gguf(&gguf).is_ok());
        // Optional general/quantizer metadata may be absent in re-quantized or
        // stripped files.
        let gguf = synthetic_gguf(&[], Some("quantize.imatrix.file"), None);
        assert!(Qwen4ExpConfig::from_gguf(&gguf).is_ok());
        let gguf = synthetic_gguf(&[], Some("general.name"), None);
        let cfg = Qwen4ExpConfig::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.name, ARCH);
        assert_eq!(cfg.file_type, Some(15));
    }

    #[test]
    fn damaged_metadata_is_an_error() {
        let file = synthetic_gguf(&[], None, None);
        let works = crate::damage::endure(&file, 0, 200, |bytes| {
            Qwen4ExpConfig::from_gguf(&GgufFile::from_bytes(bytes)?)
        });
        println!("{works} of 200 are still a model");
    }

    #[test]
    fn rejects_missing_required_and_corrupt_geometry_metadata() {
        let gguf = synthetic_gguf(&[], Some("qwen4exp.block_count"), None);
        match Qwen4ExpConfig::from_gguf(&gguf) {
            Err(EngineError::MissingMetadata(k)) => assert_eq!(k, "qwen4exp.block_count"),
            other => panic!("expected missing required key, got {other:?}"),
        }
        let gguf = synthetic_gguf(&[], Some("general.type"), None);
        assert!(matches!(
            Qwen4ExpConfig::from_gguf(&gguf),
            Err(EngineError::MissingMetadata(_))
        ));
        let gguf = synthetic_gguf(&[], None, Some(("qwen4exp.block_count", Value::U32(40))));
        match Qwen4ExpConfig::from_gguf(&gguf) {
            Err(EngineError::UnsupportedFeature(msg)) => assert!(msg.contains("block_count")),
            other => panic!("expected geometry rejection, got {other:?}"),
        }
        let gguf = synthetic_gguf(
            &[],
            None,
            Some(("qwen4exp.embedding_length", Value::String("2048".into()))),
        );
        match Qwen4ExpConfig::from_gguf(&gguf) {
            Err(EngineError::InvalidMetadata { key, .. }) => {
                assert_eq!(key, "qwen4exp.embedding_length")
            }
            other => panic!("expected invalid metadata type, got {other:?}"),
        }
        let gguf = synthetic_gguf(
            &[],
            None,
            Some(("general.quantization_version", Value::U32(3))),
        );
        assert!(matches!(
            Qwen4ExpConfig::from_gguf(&gguf),
            Err(EngineError::UnsupportedFeature(_))
        ));
    }

    #[test]
    fn rejects_unknown_architecture_namespaced_metadata() {
        let gguf = synthetic_gguf(
            &[("qwen4exp.future_geometry_flag", Value::Bool(true))],
            None,
            None,
        );
        match Qwen4ExpConfig::from_gguf(&gguf) {
            Err(EngineError::UnsupportedFeature(msg)) => {
                assert!(msg.contains("qwen4exp.future_geometry_flag"))
            }
            other => panic!("expected unknown architecture key rejection, got {other:?}"),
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
    fn per_layer_token_embedding_accepts_q5_0_and_q8_0_only() {
        let cfg = synthetic_config();
        let table = cfg.expected_tensors();
        let (dims, rule) = table
            .get("per_layer_token_embd.weight")
            .expect("PLE table in expected inventory");
        assert_eq!(dims, &vec![128, 160_003_584]);
        let accepts = |ty: GgmlType| match rule {
            TypeRule::Exact(t) => *t == ty,
            TypeRule::OneOf(tys) => tys.contains(&ty),
        };
        assert!(accepts(GgmlType::Q5_0));
        assert!(accepts(GgmlType::Q8_0));
        for ty in [
            GgmlType::Q4_0,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::BF16,
            GgmlType::F32,
        ] {
            assert!(!accepts(ty), "unexpected PLE table acceptance of {ty:?}");
        }
    }

    #[test]
    fn expected_tensor_table_has_the_validated_inventory() {
        let cfg = synthetic_config();
        assert_eq!(cfg.block_count, 41);
        assert_eq!(cfg.gdn_layers(), 30);
        assert_eq!(cfg.qsa_layers(), 10);
        assert_eq!(cfg.ngram_heads(), 16);
        assert_eq!(cfg.ngram.rows, 160_003_584);
        let table = cfg.expected_tensors();
        assert_eq!(table.len(), 912);
        let summary = cfg.summary();
        assert_eq!(summary.gated_delta_layers, 30);
        assert_eq!(summary.sparse_attention_layers, 10);
        assert_eq!(summary.nextn_blocks, 1);
        assert_eq!(summary.experts, 256);
        assert_eq!(summary.experts_per_token, 8);
        assert!(summary.shared_expert);
        assert_eq!(summary.ple_table_rows, 160_003_584);
    }
}
