//! Loki inference engine: GGUF model loading, CPU forward pass, sampling, chat.

#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

mod cancel;
pub mod chat;
pub mod config;
mod context;
mod cpu_attention;
mod cpu_moe;
mod cpu_products;
mod cpu_vector;
pub mod deepseek_v41;
pub mod dense_tier;
pub mod disk_stream;
pub mod expert_tier;
#[cfg(any(test, feature = "fixtures"))]
pub mod fixtures;
pub mod forward;
pub mod generate;
pub mod glm5_next;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
mod gpu_attention;
#[cfg(feature = "gpu")]
mod gpu_awake;
#[cfg(feature = "gpu")]
mod gpu_checkpoint;
#[cfg(feature = "gpu")]
pub mod gpu_choice;
#[cfg(feature = "gpu")]
mod gpu_context;
#[cfg(feature = "gpu")]
mod gpu_draft;
#[cfg(feature = "gpu")]
mod gpu_errors;
#[cfg(feature = "gpu")]
mod gpu_gemm;
#[cfg(feature = "gpu")]
pub mod gpu_headless;
#[cfg(feature = "gpu")]
mod gpu_layers;
#[cfg(feature = "gpu")]
pub mod gpu_lru;
#[cfg(feature = "gpu")]
mod gpu_mapped;
#[cfg(feature = "gpu")]
pub mod gpu_memory;
#[cfg(feature = "gpu")]
mod gpu_stream;
pub mod grammar;
pub mod host_cache;
mod host_experts;
mod keeps;
mod kept;
mod kv_page;
pub mod lookahead;
mod math_ops;
mod matmul;
pub mod mimo2;
pub mod minimaxm3;
mod moe;
mod moe_cache;
pub mod moe_perf;
#[cfg(feature = "gpu")]
mod moe_upload;
pub mod muse_glimmer;
pub mod offload;
#[cfg(feature = "gpu")]
pub mod page_cache;
mod par;
mod parking;
pub mod planner;
mod prompt_images;
pub mod qwen4exp;
pub mod ram_budget;
pub mod sampler;
mod slot_cache;
pub mod speculative;
#[cfg(any(test, feature = "fixtures"))]
pub mod synth_moe;
#[cfg(test)]
mod test_support;
pub mod vision;
pub mod weights;

/// Whether the GPU driver has dropped a device of this process.
pub fn gpu_device_lost() -> bool {
    #[cfg(feature = "gpu")]
    return gpu::device_lost();
    #[cfg(not(feature = "gpu"))]
    false
}

/// Shared RAM-aware host budget helpers (re-exported from `loki-formats`).
pub use loki_formats::memory;

pub use chat::{
    prompt_ends_with_open_think, render_chat_template, render_muse_glimmer_template,
    rendered_chat_starts_in_reasoning, ChatMessage, ChatOptions, RenderedChat, ThinkChannel,
    ThinkParser,
};
pub use config::{
    kv_cache_bytes, Device, GpuLayers, GpuWeightFormat, KvCacheType, ModelConfig, MoeExpertFormat,
    MoeFastPath, RopeScaling, SUPPORTED_ARCHITECTURES,
};
pub use deepseek_v41::{
    DeepSeekV41Config, DeepSeekV41GpuSummary, DeepSeekV41Runner, DeepSeekV41Summary, EngramTable,
};
pub use dense_tier::{DenseHostTier, DenseTierStats};
pub use disk_stream::{
    write_record_file, DiskStreamError, PrefetchRing, PrefetchStats, PrefetchedRecord, RecordStore,
    RecordStoreInfo, MAX_PREFETCH_SLOTS, MIN_PREFETCH_SLOTS,
};
pub use expert_tier::{
    ExpertRecord, ExpertTier, ExpertTierStats, EXPERT_PACK_FILE_NAME, EXPERT_PACK_HEADER_BYTES,
    EXPERT_PACK_HEADER_PREFIX_BYTES, EXPERT_PACK_LAYER_ENTRY_BYTES, MAX_PACK_LAYERS,
};
pub use forward::{KvCache, Runner};
pub use generate::{
    is_own_architecture, validate_deepseek_v41_options, validate_glm5_next_options,
    validate_mimo2_options, validate_minimaxm3_options, validate_muse_options,
    validate_qwen4exp_options, DeepSeekLoadExtras, DiskCache, Engine, EngineOptions, FinishReason,
    GenerateRequest, GenerationOutput, GenerationStats, LogprobsConfig, ModelInfo, SlotStatus,
    StreamEvent, TokenLogprobEntry, TokenLogprobTop, DEFAULT_DEEPSEEK_V41_ENGRAM_CACHE_MIB,
    DEFAULT_DEEPSEEK_V41_EXPERT_CACHE_MIB, DEFAULT_DEEPSEEK_V41_EXPERT_IO_THREADS,
    DEFAULT_DEEPSEEK_V41_PREFILL_CHUNK,
};
#[cfg(feature = "gpu")]
pub use gpu_lru::{AccessResult, AccessResults, CpuLruRef, GpuLru, GpuLruError, LruView};
pub use grammar::{JsonConstraint, JsonState, JsonTokenMasker};
pub use host_cache::{
    HostBytes, HostCache, HostCacheError, HostCacheStats, HostSlabPool, InsertOutcome,
    SlabPoolStats, StagingSlab,
};
pub use kv_page::KvPagingStats;
pub use moe_cache::{ExpertStorageMode, MoeCacheStats, RawExpertKind, RawQuantType};
pub use moe_perf::MoePerfStats;
pub use offload::{
    geometry_from_gguf, plan_offload, reconcile_plan_with_backend, MoeGpuResidency, OffloadError,
    OffloadMode, OffloadPolicy, RooflineEstimate, TierGeometry, TierPlan, DEFAULT_PREFETCH_SLOTS,
    GPU_PLANNING_HEADROOM_PERCENT, GPU_PLANNING_SCRATCH_BYTES, TIER_DISK_BW_GBPS,
    TIER_PCIE_BW_GBPS, TIER_RAM_BW_GBPS, TIER_VRAM_BW_GBPS,
};
#[cfg(feature = "gpu")]
pub use page_cache::{
    BlockFetcherError, BlockFileFetcher, BlockWaveFetcher, GpuPagePool, MemoryPageFetcher,
    OverlappedPageFetcher, PageCacheError, PageFetcher, PagePipeline, PageTransform,
    PipelineConfig, PipelineOutcome, StagingRing,
};
pub use parking::ParkedStats;
pub use planner::{
    plan_gpu_layers, plan_moe_cache_bytes, plan_moe_cache_bytes_with_format,
    plan_moe_from_components, plan_moe_gpu_layers, plan_moe_gpu_layers_with_format, GpuPlan,
    GpuPlanInput, MoeAutoPlan, DEFAULT_VRAM_BUDGET_MIB, GPU_VERIFY_ROWS,
    MAX_UNIFORM_ALIGNMENT_BYTES, MOE_WAVE_GROUP_CAP, VRAM_HEADROOM_PERCENT,
};
pub use ram_budget::{
    auto_global_host_cap_mib, auto_host_cache_mib, detect_physical_ram_bytes, global_host_budget,
    global_host_budget_for, max_explicit_host_cache_mib, resolve_host_cache_budget,
    GlobalHostBudget, HostBudgetGuard, HostBudgetProfile, HostBudgetResolution, RamBudgetError,
};
pub use sampler::{
    apply_logit_bias, greedy_token, is_deterministic_greedy, log_softmax_top, prepare_logits,
    sample_from_prepared_logits, sample_token, validate_logit_bias, Rng, SamplingParams,
    TokenLogprobData,
};
pub use slot_cache::SlotSnapshotInfo;
pub use speculative::{
    is_strong_acceptance, prompt_lookup, round_is_profitable, verify_greedy, DraftGate,
    SpeculativeMode, VerifyOutcome, DEFAULT_DRAFT_MAX, SPEC_MAX_DRAFTS,
};
#[cfg(any(test, feature = "fixtures"))]
pub use synth_moe::{write_synthetic_moe, SyntheticMoeSpec};
pub use vision::{
    PreparedVisionBatch, VisionRuntime, VisionTower, IMAGE_PLACEHOLDER, MINIMAX_IMAGE_TOKEN,
    MINIMAX_IMAGE_TOKEN_ID, MINIMAX_VISION_END_TOKEN, MINIMAX_VISION_START_TOKEN,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] loki_gguf::GgufError),
    #[error("model format error: {0}")]
    Format(#[from] loki_formats::FormatError),
    #[error("vision error: {0}")]
    Vision(#[from] loki_formats::VisionError),
    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] loki_tokenizer::TokenizerError),
    #[error("quantization error: {0}")]
    Quant(#[from] loki_gguf::quant::QuantError),
    #[error("unsupported model architecture '{0}' (supported: llama, mistral, qwen2, qwen3, qwen3moe, mixtral, qwen4exp, mimo2, minimaxm31_sakura, glm5-next, deepseek_v41, muse-glimmer; run `loki inspect <path>` for format status)")]
    UnsupportedArchitecture(String),
    #[error("unsupported model feature: {0}")]
    UnsupportedFeature(String),
    #[error("missing metadata '{0}'")]
    MissingMetadata(String),
    #[error("invalid metadata '{key}': {reason}")]
    InvalidMetadata { key: String, reason: String },
    #[error("missing tensor '{0}'")]
    MissingTensor(String),
    #[error("tensor '{name}' has shape [{actual}], expected [{expected}]")]
    TensorShape {
        name: String,
        actual: String,
        expected: String,
    },
    #[error("tensor '{name}' uses unsupported quantization type {ty}")]
    UnsupportedTensorType { name: String, ty: String },
    #[error("vocabulary size mismatch: tokenizer has {tokenizer} tokens but the embedding table has {embedding} rows")]
    VocabMismatch { tokenizer: usize, embedding: usize },
    #[error("context length exceeded: request needs {needed} positions but the KV cache holds {capacity}")]
    ContextLengthExceeded { needed: usize, capacity: usize },
    /// The context may be this long, but there is no memory for it.
    #[error("not enough memory for a longer context: {0}")]
    ContextMemory(String),
    #[error("empty prompt")]
    EmptyPrompt,
    #[error("invalid sampling parameter: {0}")]
    InvalidSampling(String),
    #[error("invalid speculative decoding configuration: {0}")]
    InvalidSpeculative(String),
    #[error("draft model error: {0}")]
    DraftModel(String),
    #[error("invalid token id {0}")]
    InvalidToken(u32),
    #[error("chat template error: {0}")]
    Template(String),
    #[error("inference error: {0}")]
    Inference(String),
    #[error("slot {slot} does not exist (engine has {slots} slots)")]
    SlotOutOfRange { slot: usize, slots: usize },
    #[error("slot {slot} is busy")]
    SlotBusy { slot: usize },
    #[error("slot {slot} has no cached KV state")]
    SlotCacheEmpty { slot: usize },
    #[error("slot snapshot not found: {0}")]
    SnapshotNotFound(String),
    #[error("invalid slot snapshot: {0}")]
    InvalidSnapshot(String),
    #[error("slot snapshot I/O error: {0}")]
    SnapshotIo(String),
    #[error("KV paging error: {0}")]
    KvPaging(String),
    #[error("model state lock was poisoned")]
    LockPoisoned,
}
