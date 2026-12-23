//! Metadata and tensor-layout validation for the GLM-5.3-Flash (`glm5-next`)
//! checkpoint geometry implemented on the CPU backend.

use std::collections::{BTreeMap, BTreeSet};

use loki_gguf::{GgmlType, GgufFile, Value};
use serde::{Deserialize, Serialize};

use crate::config::{ModelConfig, RopeScaling};
use crate::EngineError;

pub const ARCH: &str = "glm5-next";

// Checkpoint geometry (GLM-5.3-Flash Q3_K_XL / UD quantizations).
pub const BLOCK_COUNT: usize = 46;
pub const TEXT_LAYERS: usize = 45;
pub const NEXTN_LAYERS: usize = 1;
pub const MTP_BLOCK: usize = 45;
pub const HIDDEN_SIZE: usize = 4096;
pub const VOCAB_SIZE: usize = 154_880;
pub const CONTEXT_LENGTH: usize = 1_048_576;
pub const DENSE_FF: usize = 12_288;
pub const EXPERT_FF: usize = 2048;
pub const SHARED_FF: usize = 2048;
pub const EXPERT_COUNT: usize = 288;
pub const EXPERT_USED: usize = 8;
pub const SHARED_COUNT: usize = 1;
pub const EXPERT_GROUPS: usize = 1;
pub const EXPERT_GROUPS_USED: usize = 1;
pub const GATING_FUNC_SIGMOID: usize = 2;
pub const EXPERT_WEIGHTS_SCALE: f32 = 2.5;
pub const LEADING_DENSE_LAYERS: usize = 3;
pub const HEAD_COUNT: usize = 64;
pub const Q_LORA_RANK: usize = 1536;
pub const KV_LORA_RANK: usize = 512;
pub const QK_NOPE_HEAD_DIM: usize = 256;
pub const V_HEAD_DIM: usize = 256;
pub const KEY_LENGTH: usize = 512;
pub const VALUE_LENGTH: usize = 512;
pub const KEY_LENGTH_MLA: usize = 256;
pub const VALUE_LENGTH_MLA: usize = 256;
pub const ROPE_DIM: usize = 0;
pub const RMS_EPS: f32 = 1e-5;
pub const LAYER_NORM_EPS: f32 = 1e-6;
pub const HC_COUNT: usize = 4;
pub const HC_SINKHORN_ITERS: usize = 20;
pub const HC_EPS: f32 = 1e-6;
pub const KDA_HEAD_DIM: usize = 128;
pub const KDA_CONV_KERNEL: usize = 4;
pub const KDA_GATE_LOWER_BOUND: f32 = -5.0;
pub const INDEXER_HEADS: usize = 32;
pub const INDEXER_DIM: usize = 128;
pub const INDEXER_TOP_K: usize = 2048;
pub const INDEXER_KPOOL: usize = 4;
pub const DEFAULT_CLAMP: f32 = 10.0;

// Tokenizer / chat special token ids.
pub const EOS_TOKEN_ID: u32 = 154_820;
pub const PAD_TOKEN_ID: u32 = 154_820;
pub const UNK_TOKEN_ID: u32 = 154_820;
pub const BOS_TOKEN_ID: u32 = 154_822;
pub const EOT_TOKEN_ID: u32 = 154_827;
pub const EOM_TOKEN_ID: u32 = 154_829;
pub const ASSISTANT_TOKEN_ID: u32 = 154_828;
pub const THINK_OPEN_TOKEN_ID: u32 = 154_841;
pub const THINK_CLOSE_TOKEN_ID: u32 = 154_842;

/// Mixer used by one text decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    /// Kimi-style delta-rule linear attention (KDA).
    Kda,
    /// NoPE multi-head latent attention with the DSA indexer.
    Mla,
}

/// Trained KDA mixer geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KdaConfig {
    pub heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    /// Q/K/V projection width (`heads * head_dim`).
    pub qkv_dim: usize,
}

/// Trained MLA mixer geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlaConfig {
    pub heads: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub nope_dim: usize,
    pub v_head_dim: usize,
}

impl MlaConfig {
    /// Query/key head width (NoPE only, so the RoPE part is zero).
    pub fn qk_head_dim(&self) -> usize {
        self.nope_dim
    }
}

/// Indexer geometry and selection policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexerConfig {
    pub heads: usize,
    pub dim: usize,
    pub top_k: usize,
    pub kpool: usize,
    pub always_select_tail: bool,
    pub share_mtp: bool,
}

/// Routed/shared mixture-of-experts geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    pub experts: usize,
    pub used: usize,
    pub ff: usize,
    pub shared_ff: usize,
    pub shared_count: usize,
    pub group_count: usize,
    pub group_used: usize,
    pub gating_func: usize,
    pub scale: f32,
    pub weights_norm: bool,
}

/// Derived validation rule for one expected tensor.
#[derive(Debug, Clone)]
enum TypeRule {
    /// Exact F32 storage (norms, small vectors, convolution taps, routers and
    /// other float-sensitive auxiliary tensors).
    F32,
    /// Quantized or float matrix/3D tensor; any supported `GgmlType` whose
    /// quantization block divides the contiguous column dimension.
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

fn req_f32_approx(gguf: &GgufFile, key: &str, expected: f32) -> Result<f32, EngineError> {
    let value = req_f32(gguf, key)?;
    if (value - expected).abs() > 1e-6 * expected.abs().max(1.0) {
        return Err(unsupported(format!(
            "{key} = {value}; only {expected} is supported"
        )));
    }
    Ok(value)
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

fn req_f32_array(gguf: &GgufFile, key: &str) -> Result<Vec<f32>, EngineError> {
    let arr = req_key(gguf, key)?
        .as_array()
        .ok_or_else(|| invalid(key, "expected a numeric array"))?;
    arr.iter()
        .map(|v| {
            v.as_f32()
                .filter(|x| x.is_finite())
                .ok_or_else(|| invalid(key, "expected finite numbers"))
        })
        .collect()
}

/// One parsed and validated `glm5-next` model configuration.
#[derive(Debug, Clone)]
pub struct Glm5NextConfig {
    pub name: String,
    pub n_vocab: usize,
    pub n_embd: usize,
    /// Total blocks in the file, including the optional nextn/MTP block.
    pub block_count: usize,
    /// Text decoder layers (excluding the nextn/MTP block).
    pub text_layers: usize,
    pub nextn_layers: usize,
    pub context_length: usize,
    pub rms_eps: f32,
    pub layer_norm_eps: f32,
    pub hc_eps: f32,
    pub hc_iters: usize,
    pub gate_lower_bound: f32,
    /// Mixer schedule for the text layers (`text_layers` entries).
    pub layer_types: Vec<MixerKind>,
    /// Block index of the nextn/MTP block when present (validated but not executed).
    pub mtp_layer: Option<usize>,
    /// Number of leading dense-MLP layers; remaining text layers are MoE.
    pub dense_layers: usize,
    pub dense_ff: usize,
    pub kda: KdaConfig,
    pub mla: MlaConfig,
    pub indexer: IndexerConfig,
    pub moe: MoeConfig,
    /// Per-block SwiGLU clamp limits (`block_count` entries each).
    pub clamp_exp: Vec<f32>,
    pub clamp_shexp: Vec<f32>,
    pub eos_token_id: u32,
    pub eot_token_id: u32,
    pub eom_token_id: u32,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub unk_token_id: u32,
    pub file_type: Option<u32>,
}

/// Condensed architecture summary included in engine model info.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Glm5NextSummary {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub text_layers: usize,
    pub kda_layers: usize,
    pub mla_layers: usize,
    pub dense_layers: usize,
    pub moe_layers: usize,
    pub nextn_blocks: usize,
    pub experts: usize,
    pub experts_per_token: usize,
    pub shared_expert: bool,
    pub kda_heads: usize,
    pub kda_head_dim: usize,
    pub mla_heads: usize,
    pub mla_q_lora: usize,
    pub mla_kv_lora: usize,
    pub mla_head_dim: usize,
    pub indexer_heads: usize,
    pub indexer_top_k: usize,
    pub indexer_kpool: usize,
    pub hyper_connection_streams: usize,
    pub context_length: usize,
    /// Present when the wgpu GPU/hybrid runner is active; absent for the CPU
    /// runner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<Glm5NextGpuLayout>,
}

/// GPU/hybrid placement and memory layout reported in `ModelInfo.glm5_next.gpu`
/// when the wgpu backend is active.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Glm5NextGpuLayout {
    /// `"gpu"` (all 45 text layers on GPU) or `"hybrid"` (GPU prefix + CPU tail).
    pub backend: String,
    pub adapter: String,
    pub device_type: String,
    pub api: String,
    /// Text layers executed on the GPU (layers `0..gpu_layers`).
    pub gpu_layers: usize,
    /// Text layers executed on the CPU tail (`gpu_layers..text_layers`).
    pub cpu_layers: usize,
    /// Engine slots sharing dense weights/expert caches; each slot owns its
    /// own GPU state/scratch buffers.
    pub slots: usize,
    /// Raw dense (non-routed-expert) weight bytes resident in VRAM for the GPU
    /// layer prefix (plus embedding and, for full GPU, output head).
    pub dense_vram_bytes: u64,
    /// Small f32 auxiliary table bytes (norms, biases, conv taps, router
    /// biases, indexer APE) resident in VRAM.
    pub aux_vram_bytes: u64,
    /// GPU state bytes per slot (KDA conv+delta state and MLA latent/indexer
    /// state for the GPU layers at `configured_capacity`).
    pub state_vram_bytes_per_slot: u64,
    /// CPU-tail state bytes per slot for hybrid runs (0 for full GPU).
    pub cpu_state_bytes_per_slot: u64,
    /// Activation/logits scratch arena bytes per slot.
    pub scratch_vram_bytes_per_slot: u64,
    /// Active routed-expert staging buffer bytes per slot (top-8 expert slots;
    /// 0 when no MoE layer is on the GPU).
    pub active_expert_bytes_per_slot: u64,
    /// Routed-expert VRAM LRU cache slots (0 when caching is disabled or no
    /// MoE layer is on the GPU).
    pub expert_cache_slots: usize,
    /// Uniform routed-expert slot bytes (gate + up + down for the largest GPU
    /// MoE layer).
    pub expert_cache_slot_bytes: u64,
    /// Exact allocated VRAM expert-cache bytes (`slots * slot_bytes`).
    pub expert_cache_bytes: u64,
    pub expert_cache_shards: u32,
    /// Total routed-expert tensor bytes in the GPU layer prefix (host mmap /
    /// NVMe-backed on cache misses).
    pub routed_expert_bytes_total: u64,
    /// Host-RAM packed-expert LRU cache capacity in slots (0 = disabled).
    #[serde(default)]
    pub host_expert_cache_slots: usize,
    /// Host-RAM cache bytes budgeted as `slots * slot_bytes`.
    #[serde(default)]
    pub host_expert_cache_bytes: u64,
    pub host_expert_cache_slot_bytes: u64,
    /// Effective `--vram-budget-mib` value used for validation.
    pub vram_budget_mib: u64,
    /// Context capacity these per-slot sizes were validated for.
    pub configured_capacity: usize,
    /// Threaded host-cache read-ahead enabled.
    pub prefetch: bool,
    /// Operations executed on the GPU (honest coverage list).
    pub gpu_ops: Vec<String>,
    /// Operations kept on the CPU (host orchestration / hybrid tail).
    pub cpu_ops: Vec<String>,
}

/// Architecture metadata keys required by the strict checkpoint validator.
/// Optional general/quantizer and unrelated namespaces (for example
/// `split.*`, `tokenizer.*` tokenizer flags) are left to their own readers;
/// unknown `glm5-next.*` keys are rejected.
const REQUIRED_ARCH_KEYS: &[&str] = &[
    "glm5-next.block_count",
    "glm5-next.context_length",
    "glm5-next.embedding_length",
    "glm5-next.feed_forward_length",
    "glm5-next.attention.head_count",
    "glm5-next.attention.layer_norm_rms_epsilon",
    "glm5-next.expert_count",
    "glm5-next.expert_used_count",
    "glm5-next.expert_group_count",
    "glm5-next.expert_group_used_count",
    "glm5-next.expert_gating_func",
    "glm5-next.vocab_size",
    "glm5-next.attention.head_count_kv",
    "glm5-next.attention.q_lora_rank",
    "glm5-next.attention.kv_lora_rank",
    "glm5-next.rope.dimension_count",
    "glm5-next.attention.key_length",
    "glm5-next.attention.value_length",
    "glm5-next.attention.key_length_mla",
    "glm5-next.attention.value_length_mla",
    "glm5-next.attention.layer_norm_epsilon",
    "glm5-next.ssm.conv_kernel",
    "glm5-next.kda.head_dim",
    "glm5-next.kda.gate_lower_bound",
    "glm5-next.attention.indexer.head_count",
    "glm5-next.attention.indexer.key_length",
    "glm5-next.attention.indexer.top_k",
    "glm5-next.attention.indexer.kpool",
    "glm5-next.hyper_connection.count",
    "glm5-next.hyper_connection.sinkhorn_iterations",
    "glm5-next.hyper_connection.epsilon",
    "glm5-next.expert_feed_forward_length",
    "glm5-next.expert_shared_feed_forward_length",
    "glm5-next.expert_shared_count",
    "glm5-next.leading_dense_block_count",
    "glm5-next.expert_weights_scale",
    "glm5-next.expert_weights_norm",
    "glm5-next.swiglu_clamp_exp",
    "glm5-next.swiglu_clamp_shexp",
    "glm5-next.nextn_predict_layers",
    "glm5-next.attention.indexer.index_share_mtp",
];

const REQUIRED_TOKENIZER_KEYS: &[&str] = &[
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.eom_token_id",
    "tokenizer.chat_template",
];

impl Glm5NextConfig {
    /// Parse and strictly validate the model metadata against the implemented
    /// GLM-5.3-Flash (`glm5-next`) geometry.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        let arch = gguf
            .architecture()
            .ok_or_else(|| EngineError::MissingMetadata("general.architecture".into()))?;
        if arch != ARCH {
            return Err(unsupported(format!(
                "architecture '{arch}' is not the implemented '{ARCH}' geometry"
            )));
        }

        let required_arch: BTreeSet<&str> = REQUIRED_ARCH_KEYS.iter().copied().collect();
        if required_arch.len() != 41 {
            return Err(EngineError::Inference(
                "glm5-next metadata validation table is inconsistent".into(),
            ));
        }
        let required_tok: BTreeSet<&str> = REQUIRED_TOKENIZER_KEYS.iter().copied().collect();
        if required_tok.len() != 12 {
            return Err(EngineError::Inference(
                "glm5-next tokenizer validation table is inconsistent".into(),
            ));
        }
        for key in required_arch.iter().chain(required_tok.iter()) {
            if !gguf.metadata().contains_key(*key) {
                return Err(EngineError::MissingMetadata((*key).to_string()));
            }
        }
        for key in gguf.metadata().keys() {
            if key.starts_with("glm5-next.") && !required_arch.contains(key.as_str()) {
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

        // Core geometry. The NextN/MTP block is optional: text-only conversions
        // of the 45-layer model use block_count 45 with nextn_predict_layers 0,
        // while the original checkpoint keeps block 45 (block_count 46).
        let nextn_raw = req_u64(gguf, "glm5-next.nextn_predict_layers")?;
        let nextn_layers = usize::try_from(nextn_raw).map_err(|_| {
            invalid(
                "glm5-next.nextn_predict_layers",
                "expected 0 or 1 (usize overflow)",
            )
        })?;
        if nextn_layers > NEXTN_LAYERS {
            return Err(unsupported(format!(
                "glm5-next.nextn_predict_layers = {nextn_raw}; only 0 (45 text blocks) or 1 (46 blocks including the validated MTP block) are supported"
            )));
        }
        let expected_blocks = TEXT_LAYERS + nextn_layers;
        let block_count = req_usize_exact(gguf, "glm5-next.block_count", expected_blocks)?;
        let n_embd = req_usize_exact(gguf, "glm5-next.embedding_length", HIDDEN_SIZE)?;
        let n_vocab = req_usize_exact(gguf, "glm5-next.vocab_size", VOCAB_SIZE)?;
        let context_length = req_usize_exact(gguf, "glm5-next.context_length", CONTEXT_LENGTH)?;
        let dense_ff = req_usize_exact(gguf, "glm5-next.feed_forward_length", DENSE_FF)?;
        let dense_layers = req_usize_exact(
            gguf,
            "glm5-next.leading_dense_block_count",
            LEADING_DENSE_LAYERS,
        )?;
        let text_layers = TEXT_LAYERS;
        let mtp_layer = (nextn_layers == 1).then_some(MTP_BLOCK);

        // Attention / MLA.
        let n_head = req_usize_exact(gguf, "glm5-next.attention.head_count", HEAD_COUNT)?;
        let q_lora = req_usize_exact(gguf, "glm5-next.attention.q_lora_rank", Q_LORA_RANK)?;
        let kv_lora = req_usize_exact(gguf, "glm5-next.attention.kv_lora_rank", KV_LORA_RANK)?;
        let _ = req_usize_exact(gguf, "glm5-next.attention.key_length", KEY_LENGTH)?;
        let _ = req_usize_exact(gguf, "glm5-next.attention.value_length", VALUE_LENGTH)?;
        let nope_dim = req_usize_exact(gguf, "glm5-next.attention.key_length_mla", KEY_LENGTH_MLA)?;
        let v_head_dim = req_usize_exact(
            gguf,
            "glm5-next.attention.value_length_mla",
            VALUE_LENGTH_MLA,
        )?;
        let _ = req_usize_exact(gguf, "glm5-next.rope.dimension_count", ROPE_DIM)?;
        let rms_eps = req_f32_approx(gguf, "glm5-next.attention.layer_norm_rms_epsilon", RMS_EPS)?;
        let layer_norm_eps = req_f32_approx(
            gguf,
            "glm5-next.attention.layer_norm_epsilon",
            LAYER_NORM_EPS,
        )?;

        // Mixer schedule: zeros are KDA, ones are MLA (NoPE + indexer).
        let kv_raw = req_u64_array(gguf, "glm5-next.attention.head_count_kv")?;
        if kv_raw.len() != block_count {
            return Err(unsupported(format!(
                "glm5-next.attention.head_count_kv has {} entries; expected {block_count}",
                kv_raw.len()
            )));
        }
        let mut layer_types = Vec::with_capacity(text_layers);
        for (layer, &value) in kv_raw.iter().enumerate() {
            let expected_mla = if mtp_layer == Some(layer) {
                true
            } else {
                layer < text_layers && layer % 4 == 3
            };
            let expected = u64::from(expected_mla);
            if value != expected {
                return Err(unsupported(format!(
                    "glm5-next.attention.head_count_kv[{layer}] = {value}; expected {expected} (layer mixer schedule mismatch: KDA layers use 0, MLA layers use 1)"
                )));
            }
            if layer < text_layers {
                layer_types.push(if expected_mla {
                    MixerKind::Mla
                } else {
                    MixerKind::Kda
                });
            }
        }

        // KDA.
        let kda_head_dim = req_usize_exact(gguf, "glm5-next.kda.head_dim", KDA_HEAD_DIM)?;
        let kda_conv_kernel = req_usize_exact(gguf, "glm5-next.ssm.conv_kernel", KDA_CONV_KERNEL)?;
        let gate_lower_bound = req_f32(gguf, "glm5-next.kda.gate_lower_bound")?;
        if gate_lower_bound >= 0.0 {
            return Err(unsupported(format!(
                "glm5-next.kda.gate_lower_bound = {gate_lower_bound}; expected a finite negative lower bound"
            )));
        }

        // Indexer.
        let indexer_heads = req_usize_exact(
            gguf,
            "glm5-next.attention.indexer.head_count",
            INDEXER_HEADS,
        )?;
        let indexer_dim =
            req_usize_exact(gguf, "glm5-next.attention.indexer.key_length", INDEXER_DIM)?;
        let indexer_top_k =
            req_usize_exact(gguf, "glm5-next.attention.indexer.top_k", INDEXER_TOP_K)?;
        let indexer_kpool =
            req_usize_exact(gguf, "glm5-next.attention.indexer.kpool", INDEXER_KPOOL)?;
        if indexer_top_k == 0 || indexer_top_k % indexer_kpool != 0 {
            return Err(unsupported(format!(
                "glm5-next.attention.indexer.top_k = {indexer_top_k} is not a positive multiple of kpool {indexer_kpool}"
            )));
        }
        if indexer_heads == 0 || indexer_dim == 0 {
            return Err(unsupported(
                "glm5-next indexer geometry requires positive head count and key length",
            ));
        }
        let index_share_mtp = req_bool(gguf, "glm5-next.attention.indexer.index_share_mtp")?;

        // mHC hyper-connections.
        let _ = req_usize_exact(gguf, "glm5-next.hyper_connection.count", HC_COUNT)?;
        let _ = req_usize_exact(
            gguf,
            "glm5-next.hyper_connection.sinkhorn_iterations",
            HC_SINKHORN_ITERS,
        )?;
        let hc_eps = req_f32_approx(gguf, "glm5-next.hyper_connection.epsilon", HC_EPS)?;

        // MoE.
        let experts = req_usize_exact(gguf, "glm5-next.expert_count", EXPERT_COUNT)?;
        let used = req_usize_exact(gguf, "glm5-next.expert_used_count", EXPERT_USED)?;
        let expert_ff = req_usize_exact(gguf, "glm5-next.expert_feed_forward_length", EXPERT_FF)?;
        let shared_ff = req_usize_exact(
            gguf,
            "glm5-next.expert_shared_feed_forward_length",
            SHARED_FF,
        )?;
        let shared_count = req_usize_exact(gguf, "glm5-next.expert_shared_count", SHARED_COUNT)?;
        let group_count = req_usize_exact(gguf, "glm5-next.expert_group_count", EXPERT_GROUPS)?;
        let group_used = req_usize_exact(
            gguf,
            "glm5-next.expert_group_used_count",
            EXPERT_GROUPS_USED,
        )?;
        let gating_func =
            req_usize_exact(gguf, "glm5-next.expert_gating_func", GATING_FUNC_SIGMOID)?;
        let weights_scale =
            req_f32_approx(gguf, "glm5-next.expert_weights_scale", EXPERT_WEIGHTS_SCALE)?;
        if !req_bool(gguf, "glm5-next.expert_weights_norm")? {
            return Err(unsupported(
                "glm5-next.expert_weights_norm = false; only normalized top-k routing is implemented",
            ));
        }
        let clamp_exp = req_f32_array(gguf, "glm5-next.swiglu_clamp_exp")?;
        let clamp_shexp = req_f32_array(gguf, "glm5-next.swiglu_clamp_shexp")?;
        for (key, values) in [
            ("glm5-next.swiglu_clamp_exp", &clamp_exp),
            ("glm5-next.swiglu_clamp_shexp", &clamp_shexp),
        ] {
            if values.len() != block_count {
                return Err(unsupported(format!(
                    "{key} has {} entries; expected {block_count}",
                    values.len()
                )));
            }
            if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(invalid(key, "expected finite positive clamp limits"));
            }
        }

        // Tokenizer metadata (validated strictly here; encode/decode logic lives
        // in the tokenizer crate).
        if gguf.get_str("tokenizer.ggml.model") != Some("gpt2") {
            return Err(unsupported("tokenizer.ggml.model: only gpt2 is supported"));
        }
        if gguf.get_str("tokenizer.ggml.pre") != Some("glm4") {
            return Err(unsupported("tokenizer.ggml.pre: only glm4 is supported"));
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
        if tokens.len() != n_vocab {
            return Err(unsupported(format!(
                "tokenizer vocabulary has {} tokens; expected {n_vocab}",
                tokens.len()
            )));
        }
        if token_types.len() != n_vocab {
            return Err(invalid(
                "tokenizer.ggml.token_type",
                format!("has {} entries; expected {n_vocab}", token_types.len()),
            ));
        }
        if merges.is_empty() {
            return Err(invalid("tokenizer.ggml.merges", "must not be empty"));
        }
        let token_at = |id: usize| -> Result<&str, EngineError> {
            tokens
                .get(id)
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid("tokenizer.ggml.tokens", "expected strings"))
        };
        if token_at(EOS_TOKEN_ID as usize)? != "<|endoftext|>"
            || token_at(BOS_TOKEN_ID as usize)? != "[gMASK]"
            || token_at(EOT_TOKEN_ID as usize)? != "<|user|>"
            || token_at(EOM_TOKEN_ID as usize)? != "<|observation|>"
            || token_at(ASSISTANT_TOKEN_ID as usize)? != "<|assistant|>"
            || token_at(THINK_OPEN_TOKEN_ID as usize)? != "<think>"
            || token_at(THINK_CLOSE_TOKEN_ID as usize)? != "</think>"
        {
            return Err(invalid(
                "tokenizer.ggml.tokens",
                "control token ids in 154820..154842 do not match the expected GLM vocabulary",
            ));
        }
        let eos =
            req_usize_exact(gguf, "tokenizer.ggml.eos_token_id", EOS_TOKEN_ID as usize)? as u32;
        let pad = req_usize_exact(
            gguf,
            "tokenizer.ggml.padding_token_id",
            PAD_TOKEN_ID as usize,
        )? as u32;
        let bos =
            req_usize_exact(gguf, "tokenizer.ggml.bos_token_id", BOS_TOKEN_ID as usize)? as u32;
        let eot =
            req_usize_exact(gguf, "tokenizer.ggml.eot_token_id", EOT_TOKEN_ID as usize)? as u32;
        let eom =
            req_usize_exact(gguf, "tokenizer.ggml.eom_token_id", EOM_TOKEN_ID as usize)? as u32;
        let unk = req_usize_exact(
            gguf,
            "tokenizer.ggml.unknown_token_id",
            UNK_TOKEN_ID as usize,
        )? as u32;
        if gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(false)
            || gguf
                .get_bool("tokenizer.ggml.add_eos_token")
                .unwrap_or(false)
        {
            return Err(unsupported(
                "tokenizer.ggml.add_bos_token/add_eos_token: only false/absent is supported",
            ));
        }
        if gguf
            .get_bool("tokenizer.ggml.clean_spaces")
            .unwrap_or(false)
        {
            return Err(unsupported(
                "tokenizer.ggml.clean_spaces: only false/absent is supported",
            ));
        }
        if let Some(scores) = gguf.get("tokenizer.ggml.scores") {
            let scores = scores
                .as_array()
                .ok_or_else(|| invalid("tokenizer.ggml.scores", "expected a numeric array"))?;
            if scores.len() != n_vocab {
                return Err(invalid(
                    "tokenizer.ggml.scores",
                    format!("has {} entries; expected {n_vocab}", scores.len()),
                ));
            }
        }
        let template = gguf
            .get_str("tokenizer.chat_template")
            .ok_or_else(|| invalid("tokenizer.chat_template", "expected a string"))?;
        if template.is_empty() {
            return Err(invalid("tokenizer.chat_template", "must not be empty"));
        }

        Ok(Self {
            name,
            n_vocab,
            n_embd,
            block_count,
            text_layers,
            nextn_layers,
            context_length,
            rms_eps,
            layer_norm_eps,
            hc_eps,
            hc_iters: HC_SINKHORN_ITERS,
            gate_lower_bound,
            layer_types,
            mtp_layer,
            dense_layers,
            dense_ff,
            kda: KdaConfig {
                heads: HEAD_COUNT,
                head_dim: kda_head_dim,
                conv_kernel: kda_conv_kernel,
                qkv_dim: HEAD_COUNT * kda_head_dim,
            },
            mla: MlaConfig {
                heads: n_head,
                q_lora,
                kv_lora,
                nope_dim,
                v_head_dim,
            },
            indexer: IndexerConfig {
                heads: indexer_heads,
                dim: indexer_dim,
                top_k: indexer_top_k,
                kpool: indexer_kpool,
                always_select_tail: true,
                share_mtp: index_share_mtp,
            },
            moe: MoeConfig {
                experts,
                used,
                ff: expert_ff,
                shared_ff,
                shared_count,
                group_count,
                group_used,
                gating_func,
                scale: weights_scale,
                weights_norm: true,
            },
            clamp_exp,
            clamp_shexp,
            eos_token_id: eos,
            eot_token_id: eot,
            eom_token_id: eom,
            bos_token_id: bos,
            pad_token_id: pad,
            unk_token_id: unk,
            file_type,
        })
    }

    pub fn kda_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|k| **k == MixerKind::Kda)
            .count()
    }

    pub fn mla_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|k| **k == MixerKind::Mla)
            .count()
    }

    pub fn is_mla(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .map(|k| *k == MixerKind::Mla)
            .unwrap_or(false)
    }

    pub fn is_dense(&self, layer: usize) -> bool {
        layer < self.dense_layers
    }

    pub fn moe_layers(&self) -> usize {
        self.text_layers.saturating_sub(self.dense_layers)
    }

    pub fn hc_width(&self) -> usize {
        HC_COUNT * self.n_embd
    }

    /// Number of indexer groups selected per query (`top_k / kpool`).
    pub fn indexer_group_budget(&self) -> usize {
        self.indexer.top_k / self.indexer.kpool
    }

    /// Structural invariants shared by every consumer (metadata validation and
    /// directly constructed tiny test configurations).
    pub fn validate_layout(&self) -> Result<(), EngineError> {
        let fail = |msg: String| Err(unsupported(format!("glm5-next config: {msg}")));
        if self.n_embd == 0 || self.n_vocab == 0 || self.text_layers == 0 {
            return fail("hidden size, vocabulary and layer count must be positive".into());
        }
        if self.layer_types.len() != self.text_layers {
            return fail(format!(
                "layer_types has {} entries for {} text layers",
                self.layer_types.len(),
                self.text_layers
            ));
        }
        if self.nextn_layers > 1
            || self.block_count != self.text_layers.saturating_add(self.nextn_layers)
            || self.mtp_layer != (self.nextn_layers == 1).then_some(self.text_layers)
        {
            return fail(format!(
                "block_count {} / text_layers {} / nextn_layers {} / mtp_layer {:?} are inconsistent",
                self.block_count, self.text_layers, self.nextn_layers, self.mtp_layer
            ));
        }
        if self.dense_layers > self.text_layers || self.dense_ff == 0 {
            return fail("dense layer count/width are invalid".into());
        }
        if self.clamp_exp.len() != self.block_count || self.clamp_shexp.len() != self.block_count {
            return fail("SwiGLU clamp tables must cover every block".into());
        }
        if self
            .clamp_exp
            .iter()
            .chain(self.clamp_shexp.iter())
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return fail("SwiGLU clamp limits must be finite and positive".into());
        }
        if !self.hc_eps.is_finite() || self.hc_eps <= 0.0 || self.hc_iters == 0 {
            return fail("mHC epsilon/iteration settings are invalid".into());
        }
        if self.kda.conv_kernel != KDA_CONV_KERNEL {
            return fail(format!(
                "KDA convolution kernel {} is not supported (only {} is implemented)",
                self.kda.conv_kernel, KDA_CONV_KERNEL
            ));
        }
        if self.kda.heads == 0
            || self.kda.head_dim == 0
            || self.kda.qkv_dim != self.kda.heads * self.kda.head_dim
        {
            return fail("KDA heads/head_dim/qkv_dim are inconsistent".into());
        }
        if !self.gate_lower_bound.is_finite()
            || self.gate_lower_bound >= 0.0
            || !self.rms_eps.is_finite()
            || !self.layer_norm_eps.is_finite()
        {
            return fail("KDA gate bound and norm epsilons are invalid".into());
        }
        if self.mla.heads == 0
            || self.mla.q_lora == 0
            || self.mla.kv_lora == 0
            || self.mla.nope_dim == 0
            || self.mla.v_head_dim == 0
        {
            return fail("MLA geometry must be positive".into());
        }
        if self.indexer.heads == 0
            || self.indexer.dim == 0
            || self.indexer.kpool == 0
            || self.indexer.top_k == 0
            || self.indexer.top_k % self.indexer.kpool != 0
            || self.indexer_group_budget() == 0
        {
            return fail("indexer geometry/top_k/kpool are inconsistent".into());
        }
        if self.moe.experts == 0
            || self.moe.used == 0
            || self.moe.used > self.moe.experts
            || self.moe.ff == 0
            || self.moe.shared_ff == 0
            || self.moe.shared_count != 1
            || self.moe.group_count != 1
            || self.moe.group_used != 1
            || self.moe.gating_func != GATING_FUNC_SIGMOID
            || !self.moe.scale.is_finite()
            || self.moe.scale <= 0.0
            || !self.moe.weights_norm
        {
            return fail("MoE geometry/routing settings are outside the implemented configuration (sigmoid top-k, one expert group, one shared expert, normalized weights)".into());
        }
        Ok(())
    }

    pub fn summary(&self) -> Glm5NextSummary {
        Glm5NextSummary {
            hidden_size: self.n_embd,
            vocab_size: self.n_vocab,
            text_layers: self.text_layers,
            kda_layers: self.kda_layers(),
            mla_layers: self.mla_layers(),
            dense_layers: self.dense_layers,
            moe_layers: self.moe_layers(),
            nextn_blocks: self.nextn_layers,
            experts: self.moe.experts,
            experts_per_token: self.moe.used,
            shared_expert: self.moe.shared_count > 0,
            kda_heads: self.kda.heads,
            kda_head_dim: self.kda.head_dim,
            mla_heads: self.mla.heads,
            mla_q_lora: self.mla.q_lora,
            mla_kv_lora: self.mla.kv_lora,
            mla_head_dim: self.mla.nope_dim,
            indexer_heads: self.indexer.heads,
            indexer_top_k: self.indexer.top_k,
            indexer_kpool: self.indexer.kpool,
            hyper_connection_streams: HC_COUNT,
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
            n_layer: self.text_layers,
            n_ff: self.dense_ff,
            n_head: self.mla.heads,
            n_head_kv: self.mla.heads,
            key_len: self.mla.nope_dim,
            value_len: self.mla.v_head_dim,
            rms_eps: self.rms_eps,
            context_length: self.context_length,
            rope_freq_base: 10_000.0,
            rope_dim: ROPE_DIM,
            rope_adjacent_pairs: false,
            rope_scaling: RopeScaling::None,
            n_expert: self.moe.experts,
            n_expert_used: self.moe.used,
            n_ff_expert: self.moe.ff,
            logit_scale: None,
            final_logit_softcap: None,
            file_type: self.file_type,
        }
    }

    fn expected_tensors(&self) -> BTreeMap<String, (Vec<u64>, TypeRule)> {
        let mut out = BTreeMap::new();
        let hidden = self.n_embd as u64;
        let vocab = self.n_vocab as u64;
        let width = self.hc_width() as u64;
        let qkv = self.kda.qkv_dim as u64;
        let kda_heads = self.kda.heads as u64;
        let kda_hd = self.kda.head_dim as u64;
        let kernel = self.kda.conv_kernel as u64;
        let mla_heads = self.mla.heads as u64;
        let q_lora = self.mla.q_lora as u64;
        let kv_lora = self.mla.kv_lora as u64;
        let nope = self.mla.nope_dim as u64;
        let v_head = self.mla.v_head_dim as u64;
        let idx_heads = self.indexer.heads as u64;
        let idx_dim = self.indexer.dim as u64;
        let kpool = self.indexer.kpool as u64;
        let experts = self.moe.experts as u64;
        let exp_ff = self.moe.ff as u64;
        let shared_ff = self.moe.shared_ff as u64;
        let dense_ff = self.dense_ff as u64;

        let f32t = TypeRule::F32;
        let mat = TypeRule::Matrix;
        let mut add = |name: String, dims: Vec<u64>, rule: TypeRule| {
            out.insert(name, (dims, rule));
        };
        let add_hc = |add: &mut dyn FnMut(String, Vec<u64>, TypeRule), p: &str| {
            add(
                format!("{p}hc_attn_fn.weight"),
                vec![width, 24],
                TypeRule::Matrix,
            );
            add(format!("{p}hc_attn_base.weight"), vec![24], TypeRule::F32);
            add(format!("{p}hc_attn_scale.weight"), vec![3], TypeRule::F32);
            add(
                format!("{p}hc_ffn_fn.weight"),
                vec![width, 24],
                TypeRule::Matrix,
            );
            add(format!("{p}hc_ffn_base.weight"), vec![24], TypeRule::F32);
            add(format!("{p}hc_ffn_scale.weight"), vec![3], TypeRule::F32);
        };
        let add_kda = |add: &mut dyn FnMut(String, Vec<u64>, TypeRule), p: &str| {
            add(
                format!("{p}attn_q.weight"),
                vec![hidden, qkv],
                TypeRule::Matrix,
            );
            add(
                format!("{p}attn_k.weight"),
                vec![hidden, qkv],
                TypeRule::Matrix,
            );
            add(
                format!("{p}attn_v.weight"),
                vec![hidden, qkv],
                TypeRule::Matrix,
            );
            add(
                format!("{p}attn_output.weight"),
                vec![qkv, hidden],
                TypeRule::Matrix,
            );
            add(
                format!("{p}ssm_conv1d_q.weight"),
                vec![kernel, 1, qkv],
                TypeRule::F32,
            );
            add(
                format!("{p}ssm_conv1d_k.weight"),
                vec![kernel, 1, qkv],
                TypeRule::F32,
            );
            add(
                format!("{p}ssm_conv1d_v.weight"),
                vec![kernel, 1, qkv],
                TypeRule::F32,
            );
            add(format!("{p}ssm_a"), vec![kda_heads], TypeRule::F32);
            add(format!("{p}ssm_dt.bias"), vec![qkv], TypeRule::F32);
            add(format!("{p}ssm_norm.weight"), vec![kda_hd], TypeRule::F32);
            add(
                format!("{p}ssm_beta.weight"),
                vec![hidden, kda_heads],
                TypeRule::Matrix,
            );
            add(
                format!("{p}ssm_f_a.weight"),
                vec![hidden, kda_hd],
                TypeRule::Matrix,
            );
            add(
                format!("{p}ssm_f_b.weight"),
                vec![kda_hd, qkv],
                TypeRule::Matrix,
            );
            add(
                format!("{p}ssm_g_a.weight"),
                vec![hidden, kda_hd],
                TypeRule::Matrix,
            );
            add(
                format!("{p}ssm_g_b.weight"),
                vec![kda_hd, qkv],
                TypeRule::Matrix,
            );
        };
        let add_mla = |add: &mut dyn FnMut(String, Vec<u64>, TypeRule), p: &str| {
            add(
                format!("{p}attn_q_a.weight"),
                vec![hidden, q_lora],
                TypeRule::Matrix,
            );
            add(
                format!("{p}attn_q_a_norm.weight"),
                vec![q_lora],
                TypeRule::F32,
            );
            add(
                format!("{p}attn_q_b.weight"),
                vec![q_lora, mla_heads * nope],
                TypeRule::Matrix,
            );
            add(
                format!("{p}attn_kv_a_mqa.weight"),
                vec![hidden, kv_lora],
                TypeRule::Matrix,
            );
            add(
                format!("{p}attn_kv_a_norm.weight"),
                vec![kv_lora],
                TypeRule::F32,
            );
            add(
                format!("{p}attn_k_b.weight"),
                vec![nope, kv_lora, mla_heads],
                TypeRule::Matrix,
            );
            add(
                format!("{p}attn_v_b.weight"),
                vec![kv_lora, v_head, mla_heads],
                TypeRule::Matrix,
            );
            add(
                format!("{p}attn_output.weight"),
                vec![mla_heads * v_head, hidden],
                TypeRule::Matrix,
            );
        };
        let add_indexer = |add: &mut dyn FnMut(String, Vec<u64>, TypeRule), p: &str| {
            add(
                format!("{p}indexer.attn_q_b.weight"),
                vec![q_lora, idx_heads * idx_dim],
                TypeRule::Matrix,
            );
            add(
                format!("{p}indexer.attn_k.weight"),
                vec![hidden, idx_dim],
                TypeRule::Matrix,
            );
            add(
                format!("{p}indexer.k_norm.weight"),
                vec![idx_dim],
                TypeRule::F32,
            );
            add(
                format!("{p}indexer.k_norm.bias"),
                vec![idx_dim],
                TypeRule::F32,
            );
            add(
                format!("{p}indexer.proj.weight"),
                vec![hidden, idx_heads],
                TypeRule::F32,
            );
            add(
                format!("{p}indexer_compressor_gate.weight"),
                vec![hidden, idx_dim],
                TypeRule::Matrix,
            );
            add(
                format!("{p}indexer_compressor_ape.weight"),
                vec![idx_dim, kpool],
                TypeRule::F32,
            );
        };
        let add_moe = |add: &mut dyn FnMut(String, Vec<u64>, TypeRule), p: &str| {
            add(
                format!("{p}ffn_gate_inp.weight"),
                vec![hidden, experts],
                TypeRule::F32,
            );
            add(format!("{p}exp_probs_b.bias"), vec![experts], TypeRule::F32);
            add(
                format!("{p}ffn_gate_shexp.weight"),
                vec![hidden, shared_ff],
                TypeRule::Matrix,
            );
            add(
                format!("{p}ffn_up_shexp.weight"),
                vec![hidden, shared_ff],
                TypeRule::Matrix,
            );
            add(
                format!("{p}ffn_down_shexp.weight"),
                vec![shared_ff, hidden],
                TypeRule::Matrix,
            );
            add(
                format!("{p}ffn_gate_exps.weight"),
                vec![hidden, exp_ff, experts],
                TypeRule::Matrix,
            );
            add(
                format!("{p}ffn_up_exps.weight"),
                vec![hidden, exp_ff, experts],
                TypeRule::Matrix,
            );
            add(
                format!("{p}ffn_down_exps.weight"),
                vec![exp_ff, hidden, experts],
                TypeRule::Matrix,
            );
        };

        add("token_embd.weight".into(), vec![hidden, vocab], mat.clone());
        add("output_norm.weight".into(), vec![hidden], f32t.clone());
        add("output.weight".into(), vec![hidden, vocab], mat.clone());

        for layer in 0..self.text_layers {
            let p = format!("blk.{layer}.");
            add(format!("{p}attn_norm.weight"), vec![hidden], f32t.clone());
            add(format!("{p}ffn_norm.weight"), vec![hidden], f32t.clone());
            add_hc(&mut add, &p);
            if self.is_mla(layer) {
                add_mla(&mut add, &p);
                add_indexer(&mut add, &p);
            } else {
                add_kda(&mut add, &p);
            }
            if self.is_dense(layer) {
                add(
                    format!("{p}ffn_gate.weight"),
                    vec![hidden, dense_ff],
                    TypeRule::Matrix,
                );
                add(
                    format!("{p}ffn_up.weight"),
                    vec![hidden, dense_ff],
                    TypeRule::Matrix,
                );
                add(
                    format!("{p}ffn_down.weight"),
                    vec![dense_ff, hidden],
                    TypeRule::Matrix,
                );
            } else {
                add_moe(&mut add, &p);
            }
        }
        if self.nextn_layers == 1 {
            let layer = self.text_layers;
            let p = format!("blk.{layer}.");
            add(format!("{p}attn_norm.weight"), vec![hidden], f32t.clone());
            add(format!("{p}ffn_norm.weight"), vec![hidden], f32t.clone());
            add_mla(&mut add, &p);
            add_indexer(&mut add, &p);
            add_moe(&mut add, &p);
            add(
                format!("{p}nextn.eh_proj.weight"),
                vec![2 * hidden, hidden],
                TypeRule::Matrix,
            );
            add(format!("{p}nextn.enorm.weight"), vec![hidden], f32t.clone());
            add(format!("{p}nextn.hnorm.weight"), vec![hidden], f32t.clone());
            add(
                format!("{p}nextn.shared_head_norm.weight"),
                vec![hidden],
                TypeRule::F32,
            );
        }
        out
    }

    /// Validate every expected tensor name, shape, storage type and byte range
    /// exactly. Block 45 (MTP) tensors are validated but never executed.
    pub fn validate_tensors(&self, gguf: &GgufFile) -> Result<(), EngineError> {
        self.validate_layout()?;
        let expected = self.expected_tensors();
        let mut seen = BTreeSet::new();
        for info in gguf.tensors() {
            let Some((dims, rule)) = expected.get(&info.name) else {
                return Err(unsupported(format!(
                    "unexpected tensor '{}': only the implemented GLM-5.3-Flash layout is supported",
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
            let type_ok = match rule {
                TypeRule::F32 => info.ty == GgmlType::F32,
                TypeRule::Matrix => {
                    info.dims.len() >= 2
                        && info.ty.is_supported()
                        && info.dims[0] % info.ty.block_size() as u64 == 0
                }
            };
            if !type_ok {
                return Err(EngineError::UnsupportedTensorType {
                    name: info.name.clone(),
                    ty: format!(
                        "{:?} (dims {:?}, rule {})",
                        info.ty,
                        info.dims,
                        match rule {
                            TypeRule::F32 => "F32-only tensor".to_string(),
                            TypeRule::Matrix => format!(
                                "supported matrix type with columns divisible by block size {}",
                                info.ty.block_size()
                            ),
                        }
                    ),
                });
            }
            // Resolve the exact byte range through the backing store: this uses
            // the shard-local data offset for split GGUFs and validates the
            // full range for contiguous and virtual files alike.
            if let Err(err) = gguf.tensor_bytes_of(info) {
                return Err(EngineError::Gguf(err));
            }
            seen.insert(info.name.as_str());
        }
        for name in expected.keys() {
            if !seen.contains(name.as_str()) {
                return Err(EngineError::MissingTensor(name.clone()));
            }
        }
        if seen.len() != expected.len() {
            return Err(EngineError::Inference(format!(
                "validated {} tensors but the expected layout has {}",
                seen.len(),
                expected.len()
            )));
        }
        // Routed gate and up projections share one storage type per block.
        for layer in 0..self.block_count {
            let gate = format!("blk.{layer}.ffn_gate_exps.weight");
            let Some(gate_info) = gguf.tensor(&gate) else {
                // KDA dense layers have no routed experts.
                continue;
            };
            let up = format!("blk.{layer}.ffn_up_exps.weight");
            let up_info = gguf
                .tensor(&up)
                .ok_or_else(|| EngineError::MissingTensor(up.clone()))?;
            if gate_info.ty != up_info.ty {
                return Err(unsupported(format!(
                    "blk.{layer}: expert gate type {:?} differs from up type {:?}",
                    gate_info.ty, up_info.ty
                )));
            }
        }
        Ok(())
    }

    /// Expected tensor count for this geometry (1412 for the real checkpoint).
    pub fn expected_tensor_count(&self) -> usize {
        self.expected_tensors().len()
    }
}
