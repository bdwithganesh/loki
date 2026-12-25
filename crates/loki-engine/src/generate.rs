//! High-level engine API: loading, chat rendering, generation and streaming.

mod keeping;

use std::collections::{BTreeSet, VecDeque};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use loki_gguf::GgufFile;
use loki_tokenizer::{ModelKind, StreamDecoder, Tokenizer};
use serde::{Deserialize, Serialize};

use self::keeping::{change_conversation, keep_conversation, open_kept, Keeper};
use crate::chat::{render_chat_template, ChatMessage, ChatOptions, ThinkChannel, ThinkParser};
use crate::config::{
    Device, GpuLayers, GpuWeightFormat, KvCacheType, ModelConfig, MoeExpertFormat, MoeFastPath,
};
use crate::deepseek_v41::config::{
    DeepSeekV41Config, DeepSeekV41Summary, ARCH as DEEPSEEK_V41_ARCH, CANONICAL_GEOMETRY_LAYERS,
};
use crate::deepseek_v41::engram::EngramTable;
#[cfg(feature = "gpu")]
use crate::deepseek_v41::gpu::{
    gpu_available as deepseek_v41_gpu_available, DeepSeekV41GpuOptions, DeepSeekV41GpuRunner,
    DeepSeekV41GpuShared,
};
use crate::deepseek_v41::runner::DeepSeekV41Runner;
use crate::deepseek_v41::{DeepSeekV41GpuSummary, MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB};
use crate::forward::Runner;
use crate::glm5_next::config::{
    Glm5NextConfig, ARCH as GLM5_NEXT_ARCH, ASSISTANT_TOKEN_ID as GLM5_ASSISTANT_TOKEN_ID,
    TEXT_LAYERS as GLM5_TEXT_LAYERS, THINK_OPEN_TOKEN_ID as GLM5_THINK_OPEN_TOKEN_ID,
};
#[cfg(feature = "gpu")]
use crate::glm5_next::gpu::{
    glm5_gpu_plan_layers, glm5_gpu_shared_label, glm5_gpu_storage_limit, Glm5NextGpuOptions,
    Glm5NextGpuRunner, Glm5NextGpuShared, Glm5NextHybridRunner, DEFAULT_GLM5_VRAM_BUDGET_MIB,
};
use crate::glm5_next::runner::Glm5NextRunner;
use crate::glm5_next::MAX_GLM5_EXPERT_CACHE_MIB;
#[cfg(feature = "gpu")]
use crate::gpu_draft::{self, DraftFile, TargetShape, DRAFT_RESERVE_MIB};
#[cfg(feature = "gpu")]
use crate::gpu_memory::default_vram_budget_mib_for;
use crate::grammar::{JsonConstraint, JsonState, JsonTokenMasker};
#[cfg(feature = "gpu")]
use crate::keeps::{Both, Vram};
use crate::keeps::{Keeps, Memory};
use crate::kept::FEWEST_TOKENS;
use crate::kv_page::{
    KvPagingRequest, KvPagingStats, RestoreKvFailure, MAX_PAGE_KIB, MIN_PAGE_KIB,
};
use crate::lookahead::{Lookahead, SpeculativeRunner};
#[cfg(not(feature = "gpu"))]
use crate::memory::default_vram_budget_mib_for;
use crate::memory::{
    default_engram_cache_mib_for, default_host_expert_cache_mib_for, effective_low_memory,
    explicit_budget_warning, materialize_budget, HostMemory, LOW_MEMORY_ENGRAM_CACHE_CAP_MIB,
    LOW_MEMORY_HOST_CACHE_CAP_MIB, LOW_MEMORY_MATERIALIZE_CAP_BYTES,
};
use crate::mimo2::config::{Mimo2Config, ARCH as MIMO2_ARCH, TEXT_LAYERS as MIMO2_TEXT_LAYERS};
#[cfg(feature = "gpu")]
use crate::mimo2::gpu::{
    mimo2_gpu_create_shared, mimo2_gpu_plan_layers, mimo2_gpu_shared_create_runner,
    mimo2_gpu_shared_label, mimo2_gpu_storage_limit, Mimo2GpuRunner, Mimo2HybridRunner,
};
use crate::mimo2::runner::Mimo2Runner;
use crate::mimo2::{Mimo2GpuSummary, MAX_HOST_EXPERT_CACHE_MIB, MAX_MIMO2_PREFILL_CHUNK};
use crate::minimaxm3::config::{MinimaxM3Config, ARCH as MINIMAXM3_ARCH, MAX_EXPERT_CACHE_MIB};
use crate::minimaxm3::runner::{default_expert_cache_mib, MinimaxM3Model, MinimaxM3Runner};
#[cfg(feature = "gpu")]
use crate::muse_glimmer::config::MuseGlimmerGpuSummary;
use crate::muse_glimmer::config::{MuseGlimmerConfig, ARCH as MUSE_GLIMMER_ARCH};
#[cfg(feature = "gpu")]
use crate::muse_glimmer::gpu::{
    create_shared as muse_gpu_create_shared, gpu_available as muse_gpu_available,
    is_out_of_memory_error as muse_gpu_is_oom, plan_layers as muse_gpu_plan_layers,
    reduced_prefix_layers as muse_gpu_reduced_prefix,
    shared_create_runner as muse_gpu_shared_create_runner, shared_full_gpu as muse_gpu_shared_full,
    shared_label as muse_gpu_shared_label, shared_layers as muse_gpu_shared_layers,
    storage_limit as muse_gpu_storage_limit, MuseGlimmerGpuRunner, MuseGlimmerHybridRunner,
    DEFAULT_MUSE_VRAM_BUDGET_MIB, MUSE_VRAM_HEADROOM_PERCENT,
};
use crate::muse_glimmer::runner::MuseGlimmerRunner;
use crate::offload::{geometry_from_gguf, plan_offload, OffloadMode, OffloadPolicy, TierPlan};
use crate::parking::Parking;
use crate::planner::{plan_gpu_layers, DEFAULT_VRAM_BUDGET_MIB, MIB};
use crate::qwen4exp::config::{Qwen4ExpConfig, ARCH as QWEN4EXP_ARCH, MAX_QWEN4_EXPERT_CACHE_MIB};
#[cfg(feature = "gpu")]
use crate::qwen4exp::gpu::Qwen4ExpGpuRunner;
use crate::qwen4exp::runner::Qwen4ExpRunner;
use crate::sampler::{
    apply_logit_bias, greedy_token, is_deterministic_greedy, is_plain_greedy, log_softmax_top,
    prepare_logits, sample_from_prepared_logits, sample_token, validate_logit_bias, Rng,
    SamplingParams, TokenLogprobData,
};
use crate::slot_cache::{self, SlotSnapshotInfo, SnapshotBackend, SnapshotFile, SnapshotHeader};
use crate::speculative::{
    is_strong_acceptance, prompt_lookup, round_is_profitable, verify_greedy, DraftGate,
    SpeculativeMode, DEFAULT_DRAFT_MAX, SPEC_MAX_DRAFTS,
};
use crate::vision::IMAGE_NAME;
use crate::EngineError;
/// Default KV-cache capacity when `context_size` is not given explicitly.
pub const DEFAULT_CONTEXT_CAP: usize = 8192;
/// Requested contexts up to this size are reserved at load time. Longer ones are
/// limits: their memory is taken when a conversation needs it.
const MAX_RESERVED_CONTEXT: usize = 65_536;
/// Video memory for a standard model without experts on a card with 16 GB: all that is
/// free. The planner of the layers leaves some of it.
const DEFAULT_DENSE_VRAM_BUDGET_MIB: u64 = 15_360;
/// Most slots without an explicit number.
const MOST_AUTOMATIC_SLOTS: usize = 6;
/// What the Qwen4 runners reserve; their half-float cache takes little memory.
const QWEN4EXP_RESERVED_CONTEXT: usize = 2 * DEFAULT_CONTEXT_CAP;
/// Shortest context that many slots get so that the weights stay on the GPU.
const SHORTEST_CONTEXT: usize = 2048;
/// Positions the decode loop keeps free ahead of the sequence.
const DECODE_ROOM: usize = 64;

/// Cap for the automatic Engram hot-row cache budget (MiB) for DeepSeek-V4.1.
/// The effective default is RAM-aware (`min(2048, RAM/16)`, low-memory cap
/// 256 MiB) via `loki_engine::memory::default_engram_cache_mib_for`.
pub const DEFAULT_DEEPSEEK_V41_ENGRAM_CACHE_MIB: u64 = 2048;
/// Cap for the automatic routed-expert cache budget (MiB) for DeepSeek-V4.1.
/// CPU: recorded/reported (effective default is RAM-aware, `min(57344,
/// RAM/8)`); GPU: host-RAM LRU cap (`min(57344, RAM/8)`).
pub const DEFAULT_DEEPSEEK_V41_EXPERT_CACHE_MIB: u64 = 57_344;
/// Default prefill chunk size (tokens) for DeepSeek-V4.1 (low-memory profile
/// uses 128).
pub const DEFAULT_DEEPSEEK_V41_PREFILL_CHUNK: usize = 512;
/// Prompt tokens between two looks at the cancel flag: a multiple of the batch
/// of every backend, so that the pieces give the result of a single prefill.
const PREFILL_PIECE: usize = 32;
/// Prompt tokens after its last checkpoint. The next turn of a chat repeats the
/// prompt except for the few tokens that open the answer.
const CHECKPOINT_TAIL: usize = 16;
/// Tokens that are worth a checkpoint after them.
const CHECKPOINT_MIN_TOKENS: usize = 32;
/// Tokens between the checkpoints of a long prompt.
const CHECKPOINT_SPACING: usize = 8192;
/// DeepSeek-V4.1 prefill chunk size in the low-memory profile.
pub const LOW_MEMORY_DEEPSEEK_V41_PREFILL_CHUNK: usize = 128;
/// Default DeepSeek-V4.1 expert I/O worker count (recorded; mmap path).
pub const DEFAULT_DEEPSEEK_V41_EXPERT_IO_THREADS: usize = 8;

/// DeepSeek-V4.1-specific load extras passed to [`Engine::load_with_engram`].
///
/// Kept as a separate struct (and defaulted) so existing [`EngineOptions`]
/// literals stay unchanged.
#[derive(Debug, Clone, Default)]
pub struct DeepSeekLoadExtras {
    /// Explicit Engram companion table container. `None` auto-discovers the
    /// deterministic sibling match next to the text container.
    pub engram_table: Option<PathBuf>,
    /// Engram hot-row cache budget in MiB (`None` uses the RAM-aware default
    /// `min(2048, RAM/16)`, low-memory cap 256 MiB).
    pub engram_cache_mib: Option<u64>,
    /// Routed-expert cache budget in MiB. CPU: recorded/reported (`None` uses
    /// 57344; experts are read via v1 mmap demand paging). GPU: budget
    /// of the host-RAM tier (`None` uses the available memory; 0 disables it).
    pub expert_cache_mib: Option<u64>,
    /// Disable Engram contributions (degraded zero-contribution text path).
    pub no_engram: bool,
    /// Prefill chunk size in tokens (`None` uses 512, or 128 in low-memory mode).
    pub prefill_chunk: Option<usize>,
    /// Expert I/O worker count (`None` uses 8; v1 mmap path).
    pub expert_io_threads: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    /// KV cache capacity in tokens. Defaults to `min(model.context_length, 8192)`.
    pub context_size: Option<usize>,
    /// Compute backend: Auto (GPU when available), Cpu, or Gpu.
    pub device: Device,
    /// Number of concurrent sequence slots. Each slot owns one KV cache. 0 takes as
    /// many as the model leaves room for.
    pub max_slots: usize,
    /// Reuse matching prompt prefixes from each slot's previous KV cache.
    pub prompt_cache: bool,
    /// Weight precision stored on the GPU (`f16` default, or `f32`).
    pub gpu_weights: GpuWeightFormat,
    /// Number of transformer layers to offload to the GPU.
    ///
    /// `All` (default) = all layers (full GPU offload); `Fixed(0)` = CPU only;
    /// `Fixed(n)` with `0 < n < n_layer` = hybrid, last `n` layers plus the
    /// output head on the GPU and the first `n_layer - n` layers on the CPU;
    /// `Fixed(n)` with `n >= n_layer` = full GPU offload; `Auto` = largest
    /// number of GPU layers that fits `vram_budget_mib`.
    pub gpu_layers: GpuLayers,
    /// KV cache element format (`f16` default, or `int8`).
    pub kv_type: KvCacheType,
    /// VRAM budget in MiB for `gpu_layers == GpuLayers::Auto`
    /// (`None` uses [`DEFAULT_VRAM_BUDGET_MIB`]).
    pub vram_budget_mib: Option<u64>,
    /// Speculative decoding mode for deterministic greedy requests.
    /// `Auto` uses prompt-lookup drafting, or the draft GGUF model when
    /// `draft_model` is set; `Prompt` forces prompt-lookup; `Draft` requires
    /// `draft_model`.
    pub speculative: SpeculativeMode,
    /// Optional draft GGUF model used by `Auto` (when set) and `Draft` modes.
    /// Loaded on a CPU runner with its own KV cache.
    pub draft_model: Option<PathBuf>,
    /// Optional multimodal-projection (`mmproj`) GGUF sidecar enabling image
    /// input for supported architectures (currently `minimaxm31_sakura`).
    pub mmproj: Option<PathBuf>,
    /// Pixels an input image is scaled down to; `None` chooses by model.
    pub image_max_pixels: Option<u64>,
    /// Maximum draft tokens proposed per speculative round (`1..=8`).
    pub draft_max: usize,
    /// Optional directory for automatic disk persistence of each slot's
    /// prompt KV cache. When set, `<fingerprint>-slot-<id>.lokikv` files are
    /// loaded best-effort at startup and asynchronously persisted by an
    /// engine-owned background worker after each completed generation (and
    /// removed by cache erase/clear). Call [`Engine::flush_persistence`] to
    /// wait until queued autosaves have finished writing.
    pub prompt_cache_dir: Option<PathBuf>,
    /// MiB of main memory for conversations that had to leave their slot, so that many
    /// can take turns. `None` takes a part of the memory that is free, 0 none.
    pub parking_mib: Option<u64>,
    /// Where conversations are kept that outlive the program. `None` keeps none.
    pub disk_cache: Option<DiskCache>,
    /// Optional directory enabling paged / streamed GPU KV cache with a disk
    /// tier (requires the GPU backend; CPU KV paging is not implemented).
    pub kv_page_dir: Option<PathBuf>,
    /// Optional GPU KV page-pool cap in MiB (requires `kv_page_dir`; default
    /// uses all logical pages when they fit GPU buffer limits).
    pub kv_pool_mib: Option<u64>,
    /// Optional KV page target size in KiB (default 64, minimum 4, maximum
    /// 16384; requires `kv_page_dir`).
    pub kv_page_kib: Option<u32>,
    /// Optional GPU MoE expert-cache budget in MiB. `None` uses the VRAM
    /// budget minus dense weights/KV/scratch; `Some(0)` disables GPU MoE
    /// (Auto falls back to CPU, an explicit GPU device errors). For MiniMax-M3
    /// this is the RAM budget of the routed experts: `None` uses the memory that
    /// is available minus a reserve, `Some(0)` reads them from the mapped file.
    pub moe_expert_cache_mib: Option<u64>,
    /// Host-RAM budget in MiB of the routed experts for the GPU `mimo2`,
    /// `glm5-next` and `deepseek_v41` backends, which evaluate them on the CPU:
    /// `None` uses the memory that is available minus a reserve (8 GiB when it
    /// cannot be queried), `Some(0)` disables the tier and streams every expert
    /// from the mapped file to the GPU; positive values must fit one expert.
    pub host_expert_cache_mib: Option<u64>,
    /// MiMo2 GPU batched-prefill chunk size in tokens (`None` uses the
    /// backend default 16; `Some(1)` forces sequential prefill; valid range
    /// 1..=32). Only the `mimo2` GPU/hybrid backend accepts this option;
    /// other architectures reject it explicitly.
    pub mimo2_prefill_chunk: Option<usize>,
    /// GPU MoE expert storage format: `Auto` (default) uses raw GGML blocks
    /// when all layers are supported and block-aligned, else packed
    /// `gpu_weights`; `Raw` requires raw; `F16`/`F32`/`Q8_0` force packed.
    pub moe_expert_format: MoeExpertFormat,
    /// GPU MoE execution strategy (Phase 2B-2 + Phase 2C-1): `Auto` uses
    /// device-side routing + resident fast path when eligible (complete
    /// layer-aligned cache, or a layer-pinned partial prefix for partial
    /// caches); `Off` forces host routing and disables partial pinning/preload.
    pub moe_fast_path: MoeFastPath,
    /// Materialization budget for gathered tensors (e.g. non-adjacent MoE
    /// expert stacking from Hugging Face SafeTensors checkpoints). `None`
    /// uses the RAM-aware default `min(16 GiB, RAM/4)` (`min(1 GiB, RAM/8)` in
    /// the low-memory profile; conservative fallback when RAM is unknown).
    pub max_materialize_bytes: Option<u64>,
    /// Unified offload tiering mode (`--offload-mode`). `Auto` (default) keeps
    /// the existing device/layer behavior and only enables the host/disk expert
    /// tier when explicitly budgeted/configured.
    pub offload_mode: OffloadMode,
    /// General host RAM tier budget in MiB (`--ram-budget-mib`).
    pub ram_budget_mib: Option<u64>,
    /// Host RAM LRU routed-expert cache budget in MiB for standard
    /// llama-family MoE models (`--moe-host-cache-mib`;
    /// `LOKI_MOE_HOST_CACHE_MIB`; `Some(0)` disables the cache; overrides
    /// `ram_budget_mib` for the expert tier). MiMo2's GPU host heap tier uses
    /// [`EngineOptions::host_expert_cache_mib`] instead.
    pub moe_host_cache_mib: Option<u64>,
    /// Directory for the on-disk MoE expert record pack (`--moe-expert-dir`).
    pub moe_expert_dir: Option<PathBuf>,
    /// Prefetch ring depth for disk expert streaming (`--prefetch-slots`,
    /// `0` = default 2; allowed 2..=4).
    pub prefetch_slots: u32,
    /// Use the explicit low-memory profile: caps RAM-aware host default budgets
    /// at their low-memory limits, lowers default VRAM budgets to <= 8 GiB and
    /// uses smaller prefill chunks. Also enabled automatically on systems with
    /// at most 12 GiB physical RAM. Explicit overrides remain allowed with
    /// warnings/errors.
    pub low_memory: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            context_size: None,
            device: Device::Auto,
            max_slots: 1,
            prompt_cache: true,
            gpu_weights: GpuWeightFormat::Auto,
            gpu_layers: GpuLayers::All,
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            speculative: SpeculativeMode::default(),
            draft_model: None,
            mmproj: None,
            image_max_pixels: None,
            draft_max: DEFAULT_DRAFT_MAX,
            prompt_cache_dir: None,
            parking_mib: None,
            disk_cache: None,
            kv_page_dir: None,
            kv_pool_mib: None,
            kv_page_kib: None,
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: MoeExpertFormat::Auto,
            moe_fast_path: MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        }
    }
}

impl EngineOptions {
    /// Whether nothing among the options says that a GPU is wanted.
    #[cfg(feature = "gpu")]
    fn leaves_the_device_open(&self) -> bool {
        let defaults = Self::default();
        self.device == Device::Auto
            && self.gpu_layers == defaults.gpu_layers
            && self.gpu_weights == defaults.gpu_weights
            && self.offload_mode == defaults.offload_mode
            && self.moe_expert_format == defaults.moe_expert_format
            && self.moe_fast_path == defaults.moe_fast_path
            && self.kv_page_dir.is_none()
            && self.vram_budget_mib.is_none()
            && self.moe_expert_cache_mib.is_none()
            && self.host_expert_cache_mib.is_none()
            && self.mimo2_prefill_chunk.is_none()
    }
}

/// Per-slot status exposed by [`Engine::slot_statuses`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SlotStatus {
    pub id: usize,
    pub busy: bool,
    pub cached_tokens: usize,
}

/// Hybrid CPU/GPU execution backend for partial layer offload.
///
/// The first `gpu.first_layer()` transformer layers run on the CPU (mmapped
/// GGUF weights) and the remaining layers plus the output head run on the GPU.
/// CPU and GPU each own a KV cache slice and advance in lockstep.
#[cfg(feature = "gpu")]
struct HybridRunner {
    cpu: Runner,
    gpu: crate::gpu::GpuRunner,
    logits: Vec<f32>,
}

#[cfg(feature = "gpu")]
impl HybridRunner {
    fn new(cpu: Runner, gpu: crate::gpu::GpuRunner) -> Self {
        Self {
            cpu,
            gpu,
            logits: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.cpu.reset();
        self.gpu.reset();
    }

    fn rewind(&mut self, pos: usize) {
        self.cpu.rewind(pos);
        self.gpu.rewind(pos);
    }

    fn position(&self) -> usize {
        debug_assert_eq!(self.cpu.position(), self.gpu.position());
        self.gpu.position()
    }

    fn kv_bytes(&self) -> usize {
        self.cpu.kv_bytes() + self.gpu.kv_bytes()
    }

    fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        let hidden = self
            .cpu
            .forward_prefix_hidden(token, pos, self.gpu.first_layer())?;
        let result = match self.gpu.forward_from_hidden(&hidden, pos, true) {
            Ok(Some(logits)) => {
                self.logits.clear();
                self.logits.extend_from_slice(logits);
                Ok(())
            }
            Ok(None) => Err(EngineError::Inference(
                "GPU backend did not return logits".to_string(),
            )),
            Err(e) => Err(e),
        };
        if let Err(e) = result {
            // Keep CPU and GPU KV positions in sync after a GPU failure.
            self.cpu.rewind(pos);
            self.gpu.rewind(pos);
            return Err(e);
        }
        Ok(&self.logits)
    }

    fn prompt_chunk(&self) -> usize {
        self.gpu.prompt_chunk().max(crate::forward::CPU_BATCH_MAX)
    }

    /// Hybrid prompt prefill: chunks go through the layers on the CPU and then through
    /// the ones on the GPU.
    fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let cpu_pos = self.cpu.position();
        let gpu_pos = self.gpu.position();
        if cpu_pos != start_pos || gpu_pos != start_pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {start_pos}",
                cpu_pos
            )));
        }
        if tokens.is_empty() {
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("KV cache position overflow".to_string()))?;
        let capacity = self.cpu.capacity().min(self.gpu.capacity());
        if end > capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity,
            });
        }
        let n_vocab = self.cpu.config().n_vocab;
        for &token in tokens {
            if token as usize >= n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let n_layers = self.gpu.first_layer();
        let mut pos = start_pos;
        // The GPU works on a chunk while the CPU computes the next one.
        let size = self.prompt_chunk();
        let mut result = None;
        for chunk in tokens.chunks(size) {
            let hidden = self.cpu.forward_prefix_hidden_batch(chunk, pos, n_layers);
            if self.cpu.position() < pos + chunk.len() && hidden.is_ok() {
                self.cpu.rewind(pos);
                return Ok(None);
            }
            let need = need_last_logits && pos + chunk.len() == end;
            let logits = hidden.and_then(|hidden| self.gpu.prefill_from_hidden(&hidden, pos, need));
            match logits {
                Ok(logits) => result = logits,
                Err(error) => {
                    // Both caches stay at the same position.
                    self.cpu.rewind(pos);
                    self.gpu.rewind(pos);
                    return Err(error);
                }
            }
            pos += chunk.len();
        }
        Ok(result)
    }

    /// Hybrid speculative verification: run the CPU-resident prefix layers for
    /// the whole batch at once, then run the GPU-resident suffix
    /// token-by-token from each hidden state, collecting the logits row for
    /// every candidate position (`[tokens.len(), n_vocab]`).
    fn verify_tokens(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>, EngineError> {
        let cpu_pos = self.cpu.position();
        let gpu_pos = self.gpu.position();
        if cpu_pos != start_pos || gpu_pos != start_pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {start_pos}",
                cpu_pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("KV cache position overflow".to_string()))?;
        let capacity = self.cpu.capacity().min(self.gpu.capacity());
        if end > capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity,
            });
        }
        let n_vocab = self.cpu.config().n_vocab;
        for &token in tokens {
            if token as usize >= n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let n_embd = self.cpu.config().n_embd;
        let n_layers = self.gpu.first_layer();
        let hidden = match self
            .cpu
            .forward_prefix_hidden_batch(tokens, start_pos, n_layers)
        {
            Ok(h) => h,
            Err(e) => {
                self.cpu.rewind(start_pos);
                self.gpu.rewind(start_pos);
                return Err(e);
            }
        };
        let mut out = vec![0.0f32; tokens.len() * n_vocab];
        for (j, row) in out.chunks_mut(n_vocab).enumerate() {
            let h = &hidden[j * n_embd..(j + 1) * n_embd];
            match self.gpu.forward_from_hidden(h, start_pos + j, true) {
                Ok(Some(logits)) => row.copy_from_slice(logits),
                Ok(None) => {
                    self.cpu.rewind(start_pos);
                    self.gpu.rewind(start_pos);
                    return Err(EngineError::Inference(
                        "GPU backend did not return logits".to_string(),
                    ));
                }
                Err(e) => {
                    // Roll both caches back to the batch start so the pair
                    // stays consistent after a suffix failure.
                    self.cpu.rewind(start_pos);
                    self.gpu.rewind(start_pos);
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    fn snapshot_kv_prefix(&mut self, rows: usize) -> Result<Vec<u8>, EngineError> {
        let layer_bytes = {
            let cfg = self.cpu.config();
            slot_cache::layer_payload_bytes(cfg, rows, self.cpu.kv_type())
                .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?
        };
        let cpu_layers = self.cpu.kv_layers();
        let cpu_bytes = layer_bytes
            .checked_mul(cpu_layers)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        let gpu_layers = self.gpu.num_layers();
        let gpu_bytes = layer_bytes
            .checked_mul(gpu_layers)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        let mut out = Vec::with_capacity(cpu_bytes + gpu_bytes);
        out.extend_from_slice(&self.cpu.snapshot_kv_prefix(rows)?);
        out.extend_from_slice(&self.gpu.snapshot_kv_prefix(rows)?);
        if out.len() != cpu_bytes + gpu_bytes {
            return Err(EngineError::InvalidSnapshot(
                "hybrid KV snapshot size mismatch between CPU and GPU slices".into(),
            ));
        }
        Ok(out)
    }

    fn restore_kv_prefix(&mut self, rows: usize, payload: &[u8]) -> Result<(), RestoreKvFailure> {
        let validated = (|| -> Result<usize, EngineError> {
            let layer_bytes = {
                let cfg = self.cpu.config();
                slot_cache::layer_payload_bytes(cfg, rows, self.cpu.kv_type()).ok_or_else(|| {
                    EngineError::InvalidSnapshot("KV snapshot size overflow".into())
                })?
            };
            let cpu_layers = self.cpu.kv_layers();
            let gpu_layers = self.gpu.num_layers();
            let cpu_bytes = layer_bytes
                .checked_mul(cpu_layers)
                .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
            let gpu_bytes = layer_bytes
                .checked_mul(gpu_layers)
                .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
            if payload.len() != cpu_bytes + gpu_bytes {
                return Err(EngineError::InvalidSnapshot(format!(
                    "KV payload has {} bytes but hybrid target layout expects {}",
                    payload.len(),
                    cpu_bytes + gpu_bytes
                )));
            }
            Ok(cpu_bytes)
        })();
        let cpu_bytes = validated.map_err(|error| RestoreKvFailure {
            error,
            slot_invalidated: false,
        })?;
        // Validate/mutate the CPU prefix first; its restore validates before
        // mutating, so an error here leaves both halves untouched.
        self.cpu
            .restore_kv_prefix(rows, &payload[..cpu_bytes])
            .map_err(|error| RestoreKvFailure {
                error,
                slot_invalidated: false,
            })?;
        if let Err(failure) = self
            .gpu
            .restore_kv_prefix_checked(rows, &payload[cpu_bytes..])
        {
            // The CPU prefix was already replaced; reset both halves and tell
            // the engine to clear cached tokens.
            self.cpu.reset();
            self.gpu.reset();
            return Err(RestoreKvFailure {
                error: failure.error,
                slot_invalidated: true,
            });
        }
        Ok(())
    }
}

/// Positions in a prompt after which others may go on in another way.
struct Stops<'a> {
    /// Ascending.
    at: Vec<usize>,
    /// Whether the end of the prompt is one of them for want of checkpoints.
    at_the_tail: bool,
    /// Another one that has turned out only now.
    more: &'a dyn Fn() -> Option<usize>,
    /// Called for each of them when it has been read.
    arrived: &'a mut dyn FnMut(&mut RunnerBackend, usize),
}

impl Stops<'_> {
    fn ask(&mut self, pos: usize) {
        if let Some(more) = (self.more)().filter(|more| *more > pos) {
            if let Err(at) = self.at.binary_search(&more) {
                self.at.insert(at, more);
            }
        }
    }

    fn are_at(&self, pos: usize) -> bool {
        self.at.binary_search(&pos).is_ok()
    }

    /// Those after `from` and before `to`, together with `tail`.
    fn between(&self, from: usize, to: usize, tail: Option<usize>) -> Vec<usize> {
        let all = self.at.iter().copied().chain(tail);
        let mut stops: Vec<usize> = all.filter(|&at| from < at && at < to).collect();
        stops.sort_unstable();
        stops.dedup();
        stops
    }
}

/// A folder for what was read of conversations, see [`EngineOptions::disk_cache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskCache {
    pub folder: PathBuf,
    /// MiB that it may take, for all models together.
    pub mib: u64,
    /// What the model reads faster than this is not written.
    pub worth: Duration,
}

impl DiskCache {
    pub fn new(folder: impl Into<PathBuf>, mib: u64) -> Self {
        Self {
            folder: folder.into(),
            mib,
            worth: Duration::from_secs(1),
        }
    }
}

/// CPU, full-GPU or hybrid execution backend behind one engine slot.
enum RunnerBackend {
    Cpu(Runner),
    Qwen4Exp(Box<Qwen4ExpRunner>),
    #[cfg(feature = "gpu")]
    Qwen4ExpGpu(Box<Qwen4ExpGpuRunner>),
    MinimaxM3(Box<MinimaxM3Runner>),
    Mimo2(Box<Mimo2Runner>),
    DeepSeekV41(Box<DeepSeekV41Runner>),
    #[cfg(feature = "gpu")]
    DeepSeekV41Gpu(Box<DeepSeekV41GpuRunner>),
    Glm5Next(Box<Glm5NextRunner>),
    #[cfg(feature = "gpu")]
    Glm5NextGpu(Box<Glm5NextGpuRunner>),
    #[cfg(feature = "gpu")]
    Glm5NextHybrid(Box<Glm5NextHybridRunner>),
    MuseGlimmer(Box<MuseGlimmerRunner>),
    #[cfg(feature = "gpu")]
    MuseGlimmerGpu(Box<MuseGlimmerGpuRunner>),
    #[cfg(feature = "gpu")]
    MuseGlimmerHybrid(Box<MuseGlimmerHybridRunner>),
    #[cfg(feature = "gpu")]
    Mimo2Gpu(Box<Mimo2GpuRunner>),
    #[cfg(feature = "gpu")]
    Mimo2Hybrid(Box<Mimo2HybridRunner>),
    #[cfg(feature = "gpu")]
    Gpu(crate::gpu::GpuRunner),
    #[cfg(feature = "gpu")]
    Hybrid(HybridRunner),
}

impl RunnerBackend {
    fn reset(&mut self) {
        match self {
            RunnerBackend::Cpu(r) => r.reset(),
            RunnerBackend::Qwen4Exp(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.reset(),
            RunnerBackend::MinimaxM3(r) => r.reset(),
            RunnerBackend::Mimo2(r) => r.reset(),
            RunnerBackend::DeepSeekV41(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => r.reset(),
            RunnerBackend::Glm5Next(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => r.reset(),
            RunnerBackend::MuseGlimmer(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => r.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.reset(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.reset(),
        }
    }

    fn rewind(&mut self, pos: usize) {
        match self {
            RunnerBackend::Cpu(r) => r.rewind(pos),
            // The trait method cannot report an error; the qwen4exp/mimo2
            // runners reset themselves on replay failure and the following
            // position check surfaces the mismatch to the caller instead of
            // panicking.
            RunnerBackend::Qwen4Exp(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            // Sliding layers retain only a bounded ring; a refused far rewind
            // resets to position 0 and the engine falls back to a full prefill
            // after checking the resulting position.
            RunnerBackend::MuseGlimmer(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            RunnerBackend::MinimaxM3(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            RunnerBackend::Mimo2(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            RunnerBackend::Glm5Next(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            RunnerBackend::DeepSeekV41(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => {
                if r.rewind(pos).is_err() {
                    r.reset();
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.rewind(pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.rewind(pos),
        }
    }

    fn position(&self) -> usize {
        match self {
            RunnerBackend::Cpu(r) => r.position(),
            RunnerBackend::Qwen4Exp(r) => r.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.position(),
            RunnerBackend::MinimaxM3(r) => r.position(),
            RunnerBackend::Mimo2(r) => r.position(),
            RunnerBackend::DeepSeekV41(r) => r.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => r.position(),
            RunnerBackend::Glm5Next(r) => r.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => r.position(),
            RunnerBackend::MuseGlimmer(r) => r.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => r.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => r.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => r.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.position(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.position(),
        }
    }

    fn kv_bytes(&self) -> usize {
        match self {
            RunnerBackend::Cpu(r) => r.kv_bytes(),
            RunnerBackend::Qwen4Exp(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.kv_bytes(),
            RunnerBackend::MinimaxM3(r) => r.kv_bytes(),
            RunnerBackend::Mimo2(r) => r.kv_bytes(),
            RunnerBackend::DeepSeekV41(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => r.kv_bytes(),
            RunnerBackend::Glm5Next(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => r.kv_bytes(),
            RunnerBackend::MuseGlimmer(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => r.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.kv_bytes(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.kv_bytes(),
        }
    }

    /// Positions that fit into the buffers at hand.
    fn capacity(&self) -> usize {
        match self {
            RunnerBackend::Cpu(r) => r.capacity(),
            RunnerBackend::Qwen4Exp(r) => r.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.capacity(),
            RunnerBackend::MinimaxM3(r) => r.capacity(),
            RunnerBackend::Mimo2(r) => r.capacity(),
            RunnerBackend::DeepSeekV41(r) => r.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => r.capacity(),
            RunnerBackend::Glm5Next(r) => r.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => r.capacity(),
            RunnerBackend::MuseGlimmer(r) => r.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => r.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => r.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => r.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.capacity(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.cpu.capacity().min(h.gpu.capacity()),
        }
    }

    /// Whether [`Self::resize`] works.
    fn can_resize(&self) -> bool {
        match self {
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_)
            | RunnerBackend::DeepSeekV41Gpu(_)
            | RunnerBackend::Mimo2Gpu(_)
            | RunnerBackend::Mimo2Hybrid(_)
            | RunnerBackend::Glm5NextGpu(_)
            | RunnerBackend::Glm5NextHybrid(_)
            | RunnerBackend::MuseGlimmerGpu(_)
            | RunnerBackend::MuseGlimmerHybrid(_) => true,
            RunnerBackend::Qwen4Exp(_)
            | RunnerBackend::DeepSeekV41(_)
            | RunnerBackend::Mimo2(_)
            | RunnerBackend::MinimaxM3(_)
            | RunnerBackend::Glm5Next(_)
            | RunnerBackend::MuseGlimmer(_) => true,
            _ => false,
        }
    }

    /// Change the number of positions that fit, keeping the current sequence.
    fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        match self {
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.resize(capacity),
            RunnerBackend::Qwen4Exp(r) => r.resize(capacity),
            RunnerBackend::MinimaxM3(r) => r.resize(capacity),
            RunnerBackend::DeepSeekV41(r) => r.resize(capacity),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => r.resize(capacity),
            RunnerBackend::Mimo2(r) => r.resize(capacity),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => r.resize(capacity),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => r.resize(capacity),
            RunnerBackend::Glm5Next(r) => r.resize(capacity),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.resize(capacity),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => r.resize(capacity),
            RunnerBackend::MuseGlimmer(r) => r.resize(capacity),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => r.resize(capacity),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.resize(capacity),
            _ => Err(EngineError::UnsupportedFeature(
                "this backend cannot change its context capacity".into(),
            )),
        }
    }

    /// Per-slot state split as `(host_bytes, vram_bytes)` so `MemoryPlan` does
    /// not count GPU-resident KV as anonymous host RAM.
    fn kv_split_bytes(&self) -> (usize, usize) {
        match self {
            RunnerBackend::Cpu(r) => (r.kv_bytes(), 0),
            RunnerBackend::Qwen4Exp(r) => (r.kv_bytes(), 0),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => (0, r.kv_bytes()),
            RunnerBackend::MinimaxM3(r) if r.gpu_attention() => (0, r.kv_bytes()),
            RunnerBackend::MinimaxM3(r) => (r.kv_bytes(), 0),
            RunnerBackend::Mimo2(r) => (r.kv_bytes(), 0),
            RunnerBackend::DeepSeekV41(r) => (r.kv_bytes(), 0),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => (0, r.kv_bytes()),
            RunnerBackend::Glm5Next(r) => (r.kv_bytes(), 0),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => (0, r.kv_bytes()),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => (r.cpu_state_bytes(), r.gpu_state_bytes()),
            RunnerBackend::MuseGlimmer(r) => (r.kv_bytes(), 0),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => (0, r.kv_bytes()),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => {
                let capacity = r.capacity();
                (r.cpu_kv_bytes_at(capacity), r.gpu_kv_bytes_at(capacity))
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => (0, r.kv_bytes()),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => {
                let capacity = r.capacity();
                (r.cpu_kv_bytes_at(capacity), r.gpu_kv_bytes_at(capacity))
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => (0, g.kv_bytes()),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => (h.cpu.kv_bytes(), h.gpu.kv_bytes()),
        }
    }

    /// How the attention cache stores its numbers, for people.
    fn kv_label(&self) -> String {
        match self {
            RunnerBackend::MuseGlimmer(r) => r.kv_type_label().to_string(),
            RunnerBackend::Qwen4Exp(r) => r.kv_type_label().to_string(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.kv_type_label().to_string(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => r.kv_type_label().to_string(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => r.kv_type_label().to_string(),
            _ => self.kv_type().to_string(),
        }
    }

    fn kv_type(&self) -> KvCacheType {
        match self {
            RunnerBackend::Cpu(r) => r.kv_type(),
            RunnerBackend::Qwen4Exp(r) => r.kv_type(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.kv_type(),
            RunnerBackend::MinimaxM3(r) => r.kv_type(),
            RunnerBackend::Mimo2(r) => r.kv_type(),
            RunnerBackend::DeepSeekV41(r) => r.kv_type(),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => r.kv_type(),
            RunnerBackend::Glm5Next(r) => r.kv_type(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.kv_type(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => r.kv_type(),
            RunnerBackend::MuseGlimmer(r) => r.kv_type(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => r.kv_type(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.kv_type(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => r.kv_type(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => r.kv_type(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.kv_type(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.cpu.kv_type(),
        }
    }

    fn snapshot_backend(&self) -> SnapshotBackend {
        match self {
            RunnerBackend::Cpu(_)
            | RunnerBackend::Qwen4Exp(_)
            | RunnerBackend::MinimaxM3(_)
            | RunnerBackend::Mimo2(_)
            | RunnerBackend::Glm5Next(_)
            | RunnerBackend::MuseGlimmer(_)
            | RunnerBackend::DeepSeekV41(_) => SnapshotBackend::Cpu,
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(_) => SnapshotBackend::Cpu,
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_) => SnapshotBackend::Cpu,
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(_) | RunnerBackend::Glm5NextHybrid(_) => {
                SnapshotBackend::Cpu
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(_) | RunnerBackend::MuseGlimmerHybrid(_) => {
                SnapshotBackend::Cpu
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(_) | RunnerBackend::Mimo2Hybrid(_) => SnapshotBackend::Cpu,
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(_) => SnapshotBackend::Gpu,
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(_) => SnapshotBackend::Hybrid,
        }
    }

    /// Leading layers stored with CPU scale semantics / CPU KV storage.
    fn snapshot_cpu_layers(&self) -> usize {
        match self {
            RunnerBackend::Cpu(r) => r.kv_layers(),
            RunnerBackend::Qwen4Exp(_)
            | RunnerBackend::MinimaxM3(_)
            | RunnerBackend::Mimo2(_)
            | RunnerBackend::Glm5Next(_)
            | RunnerBackend::MuseGlimmer(_)
            | RunnerBackend::DeepSeekV41(_) => 0,
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(_) => 0,
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_) => 0,
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(_) | RunnerBackend::Glm5NextHybrid(_) => 0,
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(_) | RunnerBackend::MuseGlimmerHybrid(_) => 0,
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(_) | RunnerBackend::Mimo2Hybrid(_) => 0,
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(_) => 0,
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.cpu.kv_layers(),
        }
    }

    /// Copies of the conversation in this slot. `None` if the backend cannot make any.
    fn keeps<R>(&mut self, then: impl FnOnce(&mut dyn Keeps) -> R) -> Option<R> {
        Some(match self {
            RunnerBackend::Cpu(r) => then(&mut Memory(r)),
            RunnerBackend::Qwen4Exp(r) => then(&mut Memory(&mut **r)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => then(&mut Vram(&mut **r)),
            RunnerBackend::MinimaxM3(r) => return r.keeps(then),
            RunnerBackend::Mimo2(r) => then(&mut Memory(&mut **r)),
            RunnerBackend::DeepSeekV41(r) => then(&mut Memory(&mut **r)),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => then(&mut Vram(&mut **r)),
            RunnerBackend::Glm5Next(r) => then(&mut Memory(&mut **r)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => then(&mut Vram(&mut **r)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => r.keeps(then),
            RunnerBackend::MuseGlimmer(r) => then(&mut Memory(&mut **r)),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => then(&mut Vram(&mut **r)),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.keeps(then),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => then(&mut Vram(&mut **r)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => r.keeps(then),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) if g.is_paged() => return None,
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => then(&mut Vram(g)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) if h.gpu.is_paged() => return None,
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => {
                then(&mut Both(&mut Memory(&mut h.cpu), &mut Vram(&mut h.gpu)))
            }
        })
    }

    fn snapshot_kv_prefix(&mut self, rows: usize) -> Result<Vec<u8>, EngineError> {
        match self {
            RunnerBackend::Cpu(r) => r.snapshot_kv_prefix(rows),
            RunnerBackend::Qwen4Exp(_) => Err(EngineError::UnsupportedFeature(
                "qwen4exp slot snapshots are not implemented on the CPU backend".into(),
            )),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_) => Err(EngineError::UnsupportedFeature(
                "qwen4exp slot snapshots are not implemented on the GPU runner".into(),
            )),
            RunnerBackend::MuseGlimmer(_) => Err(EngineError::UnsupportedFeature(
                "muse-glimmer slot snapshots are not implemented on the CPU backend".into(),
            )),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(_) | RunnerBackend::MuseGlimmerHybrid(_) => {
                Err(EngineError::UnsupportedFeature(
                    "muse-glimmer slot snapshots are not implemented on the GPU backend".into(),
                ))
            }
            RunnerBackend::MinimaxM3(_) => Err(EngineError::UnsupportedFeature(
                "minimaxm3 slot snapshots are not implemented on the CPU backend".into(),
            )),
            RunnerBackend::Mimo2(_) => Err(EngineError::UnsupportedFeature(
                "mimo2 slot snapshots are not implemented on the CPU backend".into(),
            )),
            RunnerBackend::DeepSeekV41(_) => Err(EngineError::UnsupportedFeature(
                "deepseek_v41 slot snapshots are not implemented on the CPU backend".into(),
            )),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(_) => Err(EngineError::UnsupportedFeature(
                "deepseek_v41 slot snapshots are not implemented on the GPU runner".into(),
            )),
            RunnerBackend::Glm5Next(_) => Err(EngineError::UnsupportedFeature(
                "glm5-next slot snapshots are not implemented on the CPU backend".into(),
            )),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(_) | RunnerBackend::Glm5NextHybrid(_) => {
                Err(EngineError::UnsupportedFeature(
                    "glm5-next slot snapshots are not implemented on the GPU/hybrid backend".into(),
                ))
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(_) | RunnerBackend::Mimo2Hybrid(_) => Err(
                EngineError::UnsupportedFeature("mimo2 slot snapshots are not implemented".into()),
            ),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.snapshot_kv_prefix(rows),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.snapshot_kv_prefix(rows),
        }
    }

    fn restore_kv_prefix_checked(
        &mut self,
        rows: usize,
        payload: &[u8],
    ) -> Result<(), RestoreKvFailure> {
        match self {
            RunnerBackend::Cpu(r) => {
                r.restore_kv_prefix(rows, payload)
                    .map_err(|error| RestoreKvFailure {
                        error,
                        slot_invalidated: false,
                    })
            }
            RunnerBackend::Qwen4Exp(_) => Err(RestoreKvFailure {
                error: EngineError::UnsupportedFeature(
                    "qwen4exp slot snapshots are not implemented on the CPU backend".into(),
                ),
                slot_invalidated: false,
            }),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_) => Err(RestoreKvFailure {
                error: EngineError::UnsupportedFeature(
                    "qwen4exp slot snapshots are not implemented on the GPU runner".into(),
                ),
                slot_invalidated: false,
            }),
            RunnerBackend::MuseGlimmer(_) => Err(RestoreKvFailure {
                error: EngineError::UnsupportedFeature(
                    "muse-glimmer slot snapshots are not implemented on the CPU backend".into(),
                ),
                slot_invalidated: false,
            }),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(_) | RunnerBackend::MuseGlimmerHybrid(_) => {
                Err(RestoreKvFailure {
                    error: EngineError::UnsupportedFeature(
                        "muse-glimmer slot snapshots are not implemented on the GPU backend".into(),
                    ),
                    slot_invalidated: false,
                })
            }
            RunnerBackend::MinimaxM3(_) => Err(RestoreKvFailure {
                error: EngineError::UnsupportedFeature(
                    "minimaxm3 slot snapshots are not implemented on the CPU backend".into(),
                ),
                slot_invalidated: false,
            }),
            RunnerBackend::Mimo2(_) => Err(RestoreKvFailure {
                error: EngineError::UnsupportedFeature(
                    "mimo2 slot snapshots are not implemented on the CPU backend".into(),
                ),
                slot_invalidated: false,
            }),
            RunnerBackend::DeepSeekV41(_) => Err(RestoreKvFailure {
                error: EngineError::UnsupportedFeature(
                    "deepseek_v41 slot snapshots are not implemented on the CPU backend".into(),
                ),
                slot_invalidated: false,
            }),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(_) => Err(RestoreKvFailure {
                error: EngineError::UnsupportedFeature(
                    "deepseek_v41 slot snapshots are not implemented on the GPU runner".into(),
                ),
                slot_invalidated: false,
            }),
            RunnerBackend::Glm5Next(_) => Err(RestoreKvFailure {
                error: EngineError::UnsupportedFeature(
                    "glm5-next slot snapshots are not implemented on the CPU backend".into(),
                ),
                slot_invalidated: false,
            }),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(_) | RunnerBackend::Glm5NextHybrid(_) => {
                Err(RestoreKvFailure {
                    error: EngineError::UnsupportedFeature(
                        "glm5-next slot snapshots are not implemented on the GPU/hybrid backend"
                            .into(),
                    ),
                    slot_invalidated: false,
                })
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(_) | RunnerBackend::Mimo2Hybrid(_) => Err(RestoreKvFailure {
                error: EngineError::UnsupportedFeature(
                    "mimo2 slot snapshots are not implemented".into(),
                ),
                slot_invalidated: false,
            }),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.restore_kv_prefix_checked(rows, payload),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.restore_kv_prefix(rows, payload),
        }
    }

    fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        match self {
            RunnerBackend::Cpu(r) => r.forward_token(token, pos),
            RunnerBackend::Qwen4Exp(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.forward_token(token, pos),
            RunnerBackend::MinimaxM3(r) => r.forward_token(token, pos),
            RunnerBackend::Mimo2(r) => r.forward_token(token, pos),
            RunnerBackend::DeepSeekV41(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => r.forward_token(token, pos),
            RunnerBackend::Glm5Next(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => r.forward_token(token, pos),
            RunnerBackend::MuseGlimmer(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => r.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.forward_token(token, pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.forward_token(token, pos),
        }
    }

    /// Prompt tokens to hand over at once. Backends that compute on the CPU read the
    /// weights once for all of them, and look themselves whether the request was
    /// cancelled.
    fn prefill_piece(&self) -> usize {
        match self {
            RunnerBackend::Cpu(_) => crate::forward::CPU_BATCH_MAX,
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(r) => 2 * r.prompt_chunk(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(_) | RunnerBackend::Glm5NextGpu(_) => {
                crate::host_experts::MAX_PROMPT_CHUNK
            }
            RunnerBackend::MinimaxM3(r) => r.prompt_chunk().max(PREFILL_PIECE),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(r) => r.prompt_chunk().max(PREFILL_PIECE),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => r.prompt_chunk().max(PREFILL_PIECE),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => r.prompt_chunk().max(PREFILL_PIECE),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.prompt_chunk().max(PREFILL_PIECE),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.prompt_chunk().max(PREFILL_PIECE),
            _ => PREFILL_PIECE,
        }
    }

    /// Have the next prompt leave a checkpoint when it passes `pos`. Returns
    /// whether the backend is able to; see [`Self::checkpoint`].
    fn checkpoint_at(&mut self, pos: usize) -> bool {
        #[cfg(not(feature = "gpu"))]
        let _ = pos;
        match self {
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => r.checkpoint_at(pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.checkpoint_at(pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => r.checkpoint_at(pos),
            _ => false,
        }
    }

    /// Whether the backend can only return to an earlier position with a copy of
    /// its state; see [`Self::checkpoint`].
    fn keeps_checkpoints(&self) -> bool {
        match self {
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_)
            | RunnerBackend::DeepSeekV41Gpu(_)
            | RunnerBackend::Glm5NextGpu(_)
            | RunnerBackend::MuseGlimmerGpu(_)
            | RunnerBackend::Mimo2Gpu(_) => true,
            _ => false,
        }
    }

    /// Keep a copy of the state at this position for [`Self::wind_back`].
    fn checkpoint(&mut self) {
        match self {
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.checkpoint(),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => r.checkpoint(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.checkpoint(),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => r.checkpoint(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => r.checkpoint(),
            _ => {}
        }
    }

    /// Return to `pos` for a prompt that differs from there on. Backends that
    /// lost its state stop at an earlier position, possibly 0. Returns the
    /// position reached.
    fn wind_back(&mut self, pos: usize) -> Result<usize, EngineError> {
        match self {
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => return r.wind_back(pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => return Ok(r.wind_back(pos)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => return r.wind_back(pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => return Ok(r.wind_back(pos)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => return Ok(r.wind_back(pos)),
            _ => {
                // Reading in batches is faster than replaying token by token.
                let reached = self.keeps(|slot| slot.reach(pos));
                self.rewind(reached.unwrap_or(pos));
            }
        }
        if self.position() > pos {
            // Its sliding window does not reach back that far.
            self.reset();
        }
        Ok(self.position())
    }

    /// Prefill in pieces, so that a cancelled request frees its slot soon. A
    /// cancelled prefill returns no logits; `position` tells how far it came.
    #[allow(clippy::too_many_arguments)]
    fn prefill_unless(
        &mut self,
        cancelled: impl Fn() -> bool,
        tokens: &[u32],
        start_pos: usize,
        embeds: &[(usize, &[f32])],
        positions: &[[u32; 3]],
        router_bias: &[f32],
        stops: &mut Stops<'_>,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let mut pos = start_pos;
        let end = start_pos + tokens.len();
        let tail = end.saturating_sub(CHECKPOINT_TAIL);
        let copies = self.keeps_checkpoints();
        let piece_tokens = self.prefill_piece();
        let mut checkpoint = start_pos;
        while !cancelled() {
            stops.ask(pos);
            let unread = pos - checkpoint;
            let due = pos == tail && unread >= CHECKPOINT_MIN_TOKENS || stops.are_at(pos);
            if copies && (due || unread >= CHECKPOINT_SPACING) {
                self.checkpoint();
                checkpoint = pos;
                // The runner itself has room for a few of them only.
                if stops.at_the_tail && unread >= CHECKPOINT_SPACING {
                    (stops.arrived)(self, pos);
                }
            }
            let mut next = end.min(pos + piece_tokens);
            let tail = Some(tail).filter(|&tail| {
                (copies || stops.at_the_tail) && tail >= checkpoint + CHECKPOINT_MIN_TOKENS
            });
            let mut within = stops.between(pos, next, tail).into_iter();
            if let Some(stop) = within.next() {
                if copies && self.checkpoint_at(stop) {
                    checkpoint = stop;
                    next = within.next().unwrap_or(next);
                } else {
                    next = stop;
                }
            }
            let piece = &tokens[pos - start_pos..next - start_pos];
            let run = || -> Result<Option<Vec<f32>>, EngineError> {
                if embeds.is_empty() && positions.is_empty() {
                    self.prefill_tokens(piece, pos, next == end)
                } else if matches!(self, RunnerBackend::MinimaxM3(_)) {
                    // Takes the rows of the tokens at hand; the other backends keep
                    // those of the whole prompt from the first piece on.
                    let from = embeds.partition_point(|(at, _)| *at < pos);
                    let to = embeds.partition_point(|(at, _)| *at < next);
                    let rows = &embeds[from..to];
                    self.prefill_tokens_with_embeddings(piece, pos, next == end, rows, &[], &[])
                } else if pos == start_pos {
                    self.prefill_tokens_with_embeddings(
                        piece,
                        pos,
                        next == end,
                        embeds,
                        positions,
                        router_bias,
                    )
                } else {
                    self.prefill_tokens(piece, pos, next == end)
                }
            };
            let logits = crate::cancel::scope(&cancelled, run)?;
            if self.position() != next {
                break;
            }
            for stop in stops.between(pos, next + 1, tail.filter(|_| !copies)) {
                (stops.arrived)(self, stop);
            }
            if next == end {
                return Ok(logits);
            }
            pos = next;
        }
        Ok(None)
    }

    fn prefill_tokens_with_embeddings(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
        embeds: &[(usize, &[f32])],
        positions: &[[u32; 3]],
        router_bias: &[f32],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if embeds.is_empty() && positions.is_empty() {
            return self.prefill_tokens(tokens, start_pos, need_last_logits);
        }
        match self {
            RunnerBackend::MinimaxM3(r) => {
                r.prefill_batch_with_embeddings(tokens, start_pos, need_last_logits, embeds)
            }
            RunnerBackend::Qwen4Exp(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds, positions)
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds, positions)
            }
            RunnerBackend::Glm5Next(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds)
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds)
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds)
            }
            RunnerBackend::MuseGlimmer(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds)
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds)
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds)
            }
            RunnerBackend::Mimo2(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds)
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds)
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds)
            }
            RunnerBackend::DeepSeekV41(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds, router_bias)
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => {
                r.prefill_with_images(tokens, start_pos, need_last_logits, embeds, router_bias)
            }
            _ => Err(EngineError::UnsupportedFeature(
                "this backend does not take image embeddings".into(),
            )),
        }
    }

    fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        match self {
            RunnerBackend::Cpu(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            RunnerBackend::Qwen4Exp(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            RunnerBackend::MinimaxM3(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            RunnerBackend::Mimo2(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            RunnerBackend::DeepSeekV41(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => {
                r.prefill_batch(tokens, start_pos, need_last_logits)
            }
            RunnerBackend::Glm5Next(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => {
                r.prefill_batch(tokens, start_pos, need_last_logits)
            }
            RunnerBackend::MuseGlimmer(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => {
                r.prefill_batch(tokens, start_pos, need_last_logits)
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => {
                r.prefill_batch(tokens, start_pos, need_last_logits)
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => r.prefill_batch(tokens, start_pos, need_last_logits),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => {
                if g.has_embed_step() {
                    g.prefill_tokens(tokens, start_pos, need_last_logits)
                } else {
                    prefill_sequential(tokens, start_pos, need_last_logits, |token, pos, want| {
                        if want {
                            Ok(Some(g.forward_token(token, pos)?.to_vec()))
                        } else {
                            g.forward_token_no_logits(token, pos)?;
                            Ok(None)
                        }
                    })
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.prefill_tokens(tokens, start_pos, need_last_logits),
        }
    }

    /// Whether decoding can run through a [`Lookahead`].
    fn supports_lookahead(&self) -> bool {
        match self {
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_) | RunnerBackend::MuseGlimmerGpu(_) => true,
            _ => false,
        }
    }

    /// Whether the model predicts tokens beyond the next one itself.
    fn can_draft(&self) -> bool {
        match self {
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => r.can_draft(),
            _ => false,
        }
    }

    /// Load a draft model that runs next to the large one on the GPU.
    #[cfg(feature = "gpu")]
    fn load_draft(runners: &mut [Self], file: DraftFile) -> Result<(), EngineError> {
        let muse = |runner| match runner {
            &mut RunnerBackend::MuseGlimmerGpu(ref mut runner) => Some(&mut **runner),
            _ => None,
        };
        let slots = runners.len();
        let runners: Vec<_> = runners.iter_mut().filter_map(muse).collect();
        if runners.len() < slots {
            return Err(EngineError::DraftModel(
                "needs all layers of the large model on the GPU".into(),
            ));
        }
        MuseGlimmerGpuRunner::load_draft(runners, file)
    }

    /// Forward the last token of `history` unless `look` already did. Its logits
    /// replace the contents of `logits`, if `look` provides them.
    #[cfg_attr(not(feature = "gpu"), allow(unused_variables))]
    fn advance(
        &mut self,
        look: &mut Lookahead,
        history: &[u32],
        logits: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        fn run(
            runner: &mut impl SpeculativeRunner,
            look: &mut Lookahead,
            history: &[u32],
            logits: &mut Vec<f32>,
        ) -> Result<(), EngineError> {
            look.advance(runner, history)?;
            if look.needs_logits() {
                logits.clear();
                logits.extend_from_slice(look.logits(runner));
            }
            Ok(())
        }
        match self {
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => run(r.as_mut(), look, history, logits),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => run(r.as_mut(), look, history, logits),
            _ => Err(EngineError::UnsupportedFeature(
                "this backend does not decode ahead".into(),
            )),
        }
    }

    /// Feed a batch of candidate tokens at `start_pos..` and return the
    /// vocabulary logits for every candidate position as a row-major
    /// `[tokens.len(), n_vocab]` buffer. On success the runner position is
    /// `start_pos + tokens.len()`; callers rewind to the accepted prefix.
    fn verify_tokens(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>, EngineError> {
        match self {
            RunnerBackend::Cpu(r) => r.verify_batch(tokens, start_pos),
            RunnerBackend::Qwen4Exp(r) => r.verify_batch(tokens, start_pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_) => Err(EngineError::UnsupportedFeature(
                "the qwen4exp GPU runner speculates through `advance` only".into(),
            )),
            RunnerBackend::MuseGlimmer(r) => r.verify_batch(tokens, start_pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(_) | RunnerBackend::MuseGlimmerHybrid(_) => {
                Err(EngineError::UnsupportedFeature(
                    "muse-glimmer speculative verification is not implemented on the GPU backend"
                        .into(),
                ))
            }
            RunnerBackend::MinimaxM3(r) => r.verify_batch(tokens, start_pos),
            RunnerBackend::Mimo2(r) => r.verify_batch(tokens, start_pos),
            RunnerBackend::DeepSeekV41(r) => r.verify_batch(tokens, start_pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(_) => Err(EngineError::UnsupportedFeature(
                "deepseek_v41 speculative verification is not implemented on the GPU runner".into(),
            )),
            RunnerBackend::Glm5Next(r) => r.verify_batch(tokens, start_pos),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(_) | RunnerBackend::Glm5NextHybrid(_) => {
                Err(EngineError::UnsupportedFeature(
                    "glm5-next speculative verification is not implemented on the GPU/hybrid backend"
                        .into(),
                ))
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(_) | RunnerBackend::Mimo2Hybrid(_) => {
                Err(EngineError::UnsupportedFeature(
                    "mimo2 speculative verification is not implemented on the GPU/hybrid backend"
                        .into(),
                ))
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => {
                if g.has_embed_step() {
                    g.verify_tokens(tokens, start_pos)
                } else {
                    Err(EngineError::Inference(
                        "GPU runner has no embedding step for speculative verification".to_string(),
                    ))
                }
            }
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.verify_tokens(tokens, start_pos),
        }
    }

    /// Whether this backend can verify a draft batch exactly. Backends that
    /// cannot (currently the dedicated GPU/hybrid adapters) fall back cleanly
    /// to the non-speculative greedy decode loop instead of failing a request.
    fn supports_verify(&self) -> bool {
        match self {
            RunnerBackend::Cpu(_)
            | RunnerBackend::Qwen4Exp(_)
            | RunnerBackend::Mimo2(_)
            | RunnerBackend::DeepSeekV41(_)
            | RunnerBackend::Glm5Next(_)
            | RunnerBackend::MuseGlimmer(_) => true,
            RunnerBackend::MinimaxM3(r) => !r.uses_gpu(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.has_embed_step(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(_) => true,
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_)
            | RunnerBackend::DeepSeekV41Gpu(_)
            | RunnerBackend::Glm5NextGpu(_)
            | RunnerBackend::Glm5NextHybrid(_)
            | RunnerBackend::MuseGlimmerGpu(_)
            | RunnerBackend::MuseGlimmerHybrid(_)
            | RunnerBackend::Mimo2Gpu(_)
            | RunnerBackend::Mimo2Hybrid(_) => false,
        }
    }

    #[cfg(feature = "gpu")]
    fn qwen4exp_gpu_layout(&self) -> Option<crate::qwen4exp::Qwen4ExpGpuLayout> {
        match self {
            RunnerBackend::Qwen4ExpGpu(r) => Some(r.gpu_layout().clone()),
            _ => None,
        }
    }

    #[cfg(feature = "gpu")]
    fn glm5_gpu_layout(&self) -> Option<crate::glm5_next::Glm5NextGpuLayout> {
        match self {
            RunnerBackend::Glm5NextGpu(r) => Some(r.gpu_layout()),
            RunnerBackend::Glm5NextHybrid(r) => Some(r.gpu_layout()),
            _ => None,
        }
    }

    /// Number of transformer layers resident on the GPU in this backend.
    fn gpu_layers(&self, total_layers: usize) -> usize {
        match self {
            #[cfg(feature = "gpu")]
            RunnerBackend::Gpu(g) => g.num_layers(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Hybrid(h) => h.gpu.num_layers(),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => r.gpu_layout().gpu_layers,
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => r.gpu_layout().gpu_layers,
            RunnerBackend::Cpu(_)
            | RunnerBackend::DeepSeekV41(_)
            | RunnerBackend::MuseGlimmer(_)
            | RunnerBackend::Glm5Next(_) => 0,
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(_) => total_layers,
            // Muse-Glimmer reports the actual GPU prefix (0 on the CPU
            // runner, full count on a full-GPU runner, split on hybrid).
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => r.summary().gpu_layers,
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => r.summary().gpu_layers,
            _ => total_layers,
        }
    }

    #[cfg(feature = "gpu")]
    fn paging_shared(&self) -> Option<Arc<crate::gpu::GpuShared>> {
        match self {
            RunnerBackend::Cpu(_)
            | RunnerBackend::Qwen4Exp(_)
            | RunnerBackend::MuseGlimmer(_)
            | RunnerBackend::MinimaxM3(_)
            | RunnerBackend::Mimo2(_)
            | RunnerBackend::Glm5Next(_)
            | RunnerBackend::DeepSeekV41(_) => None,
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_) => None,
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(_) | RunnerBackend::Glm5NextHybrid(_) => None,
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(_) => None,
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(_) | RunnerBackend::MuseGlimmerHybrid(_) => None,
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(_) | RunnerBackend::Mimo2Hybrid(_) => None,
            RunnerBackend::Gpu(g) => Some(g.shared_handle()),
            RunnerBackend::Hybrid(h) => Some(h.gpu.shared_handle()),
        }
    }

    #[cfg(feature = "gpu")]
    fn moe_shared(&self) -> Option<Arc<crate::gpu::GpuShared>> {
        match self {
            RunnerBackend::Cpu(_)
            | RunnerBackend::Qwen4Exp(_)
            | RunnerBackend::MuseGlimmer(_)
            | RunnerBackend::MinimaxM3(_)
            | RunnerBackend::Mimo2(_)
            | RunnerBackend::Glm5Next(_)
            | RunnerBackend::DeepSeekV41(_) => None,
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_) => None,
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(_) | RunnerBackend::Glm5NextHybrid(_) => None,
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(_) => None,
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(_) | RunnerBackend::MuseGlimmerHybrid(_) => None,
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(_) | RunnerBackend::Mimo2Hybrid(_) => None,
            RunnerBackend::Gpu(g) => {
                let shared = g.shared_handle();
                if shared.moe_cache_stats().is_some() {
                    Some(shared)
                } else {
                    None
                }
            }
            RunnerBackend::Hybrid(h) => {
                let shared = h.gpu.shared_handle();
                if shared.moe_cache_stats().is_some() {
                    Some(shared)
                } else {
                    None
                }
            }
        }
    }

    #[cfg(feature = "gpu")]
    fn mimo2_gpu_summary(&self) -> Option<Mimo2GpuSummary> {
        match self {
            RunnerBackend::Mimo2Gpu(r) => Some(r.summary()),
            RunnerBackend::Mimo2Hybrid(r) => Some(r.summary()),
            _ => None,
        }
    }

    #[cfg(feature = "gpu")]
    fn muse_glimmer_gpu_summary(&self) -> Option<MuseGlimmerGpuSummary> {
        match self {
            RunnerBackend::MuseGlimmerGpu(r) => Some(r.summary()),
            RunnerBackend::MuseGlimmerHybrid(r) => Some(r.summary()),
            _ => None,
        }
    }
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn prefill_sequential<F>(
    tokens: &[u32],
    start_pos: usize,
    need_last_logits: bool,
    mut forward: F,
) -> Result<Option<Vec<f32>>, EngineError>
where
    F: FnMut(u32, usize, bool) -> Result<Option<Vec<f32>>, EngineError>,
{
    let mut last = None;
    for (i, &token) in tokens.iter().enumerate() {
        let want = need_last_logits && i + 1 == tokens.len();
        if let Some(logits) = forward(token, start_pos + i, want)? {
            last = Some(logits);
        }
    }
    Ok(last)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
        }
    }
}

impl std::fmt::Display for FinishReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub tokens_per_second: f64,
    pub finish_reason: FinishReason,
    pub seed: u64,
    /// The caller-supplied stop string that ended generation, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    /// Prompt tokens served from the slot's cached KV prefix instead of prefill.
    #[serde(default)]
    pub cached_prompt_tokens: usize,
    /// Number of speculative verification rounds executed for this request.
    #[serde(default)]
    pub speculative_rounds: usize,
    /// Draft tokens proposed by the drafter and verified by the target.
    #[serde(default)]
    pub draft_tokens_offered: usize,
    /// Draft tokens accepted by the target (verified greedy match).
    #[serde(default)]
    pub draft_tokens_accepted: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationOutput {
    pub content: String,
    pub reasoning: String,
    pub finish_reason: FinishReason,
    pub stats: GenerationStats,
    /// Generated token ids in order (excluding the terminating stop token).
    #[serde(default)]
    pub tokens: Vec<u32>,
    /// Per-generated-token log probabilities captured when
    /// [`GenerateRequest::logprobs`] is set (empty otherwise).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_logprobs: Vec<TokenLogprobEntry>,
}

/// Configuration for per-token log-probability capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LogprobsConfig {
    /// Number of top tokens to return (including the chosen token). `0`
    /// returns only the chosen token's log probability.
    pub top: usize,
}

/// One alternative token in a [`TokenLogprobEntry`] top list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprobTop {
    pub token_id: u32,
    /// Raw decoded bytes of the token piece (first-token SentencePiece aware).
    #[serde(default)]
    pub bytes: Vec<u8>,
    pub logprob: f32,
}

/// Log-probability record for one generated (non-terminating-stop) token.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprobEntry {
    pub token_id: u32,
    /// Raw decoded bytes of the token piece (first-token SentencePiece aware).
    #[serde(default)]
    pub bytes: Vec<u8>,
    /// Log-softmax probability of the chosen token under the effective logits
    /// (after logit bias, grammar mask, and repetition/frequency/presence
    /// penalties, before temperature/top-k/top-p/min-p truncation).
    pub logprob: f32,
    /// Requested most likely tokens (chosen token guaranteed when
    /// `top > 0`), sorted descending by logprob with ties by token id.
    #[serde(default)]
    pub top: Vec<TokenLogprobTop>,
}

impl GenerationOutput {
    pub fn text(&self) -> &str {
        &self.content
    }
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta {
        text: String,
        reasoning: bool,
    },
    /// Emitted once per generated (non-stop) token when logprobs are
    /// requested, before any text delta derived from that token.
    TokenLogprob(TokenLogprobEntry),
    Done(GenerationStats),
}

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    /// Raw prompt text. Ignored when `prompt_tokens` is set.
    pub prompt: String,
    /// Bytes at the beginning of `prompt` that other conversations may have as well, such as
    /// instructions and tools. What was read of them is kept for the others.
    pub beginnings: Vec<usize>,
    /// Pre-tokenized prompt IDs; bypasses tokenization of `prompt`.
    pub prompt_tokens: Option<Vec<u32>>,
    pub params: SamplingParams,
    /// Split `...` reasoning out of the content stream.
    pub parse_reasoning: bool,
    /// Start the reasoning parser inside an open reasoning block. Set only by
    /// chat-rendering callers when the rendered prompt ends with an open
    /// reasoning tag (for example a DeepSeek-V4.1 thinking-mode assistant
    /// header); raw completion prompts must leave this false.
    pub starts_in_reasoning: bool,
    /// Optional constrained-decoding grammar (JSON object/schema).
    pub json_constraint: Option<JsonConstraint>,
    /// Optional token-id logit biases in `[-100, 100]`. Applied to raw logits
    /// before grammar masking/penalties (mask-after-bias), so a positive bias
    /// cannot resurrect a grammar-disallowed token.
    pub logit_bias: Vec<(u32, f32)>,
    /// Optional per-generated-token log-probability capture.
    pub logprobs: Option<LogprobsConfig>,
}

impl GenerateRequest {
    pub fn new(prompt: impl Into<String>, params: SamplingParams) -> Self {
        Self {
            prompt: prompt.into(),
            beginnings: Vec::new(),
            prompt_tokens: None,
            params,
            parse_reasoning: true,
            starts_in_reasoning: false,
            json_constraint: None,
            logit_bias: Vec::new(),
            logprobs: None,
        }
    }
}

/// RAM/VRAM/disk memory plan estimate recorded at load time.
///
/// `state_bytes_per_slot` is the backend's total per-slot KV/recurrent state
/// (host + VRAM); [`Self::host_state_bytes_per_slot`] and
/// [`Self::vram_state_bytes_per_slot`] split it. `host_state_bytes` is
/// `host_state_bytes_per_slot * slots` (host-resident CPU/CPU-tail state only),
/// and `estimated_host_ram_bytes` adds configured host expert/Engram cache
/// budgets. Transient per-forward scratch/temporary buffers and mmap-backed
/// weight/page-cache pages are **not** included (`disk_bytes` reports the model
/// file size). `vram_budget_bytes` is the planned VRAM budget and
/// `estimated_vram_bytes` the most that weights, state and caches take of it;
/// both are 0 on CPU-only backends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MemoryPlan {
    pub total_ram_bytes: Option<u64>,
    pub available_ram_bytes: Option<u64>,
    pub low_memory: bool,
    pub slots: usize,
    /// Total per-slot KV/recurrent state bytes (host + VRAM).
    pub state_bytes_per_slot: u64,
    /// Per-slot host-resident state bytes (CPU layers / CPU-tail state).
    #[serde(default)]
    pub host_state_bytes_per_slot: u64,
    /// Per-slot GPU-resident state bytes (0 on CPU-only backends).
    #[serde(default)]
    pub vram_state_bytes_per_slot: u64,
    /// Host-resident state bytes across all slots (`host_state_bytes_per_slot * slots`).
    pub host_state_bytes: u64,
    /// GPU-resident state bytes across all slots (`vram_state_bytes_per_slot * slots`).
    #[serde(default)]
    pub vram_state_bytes: u64,
    pub host_cache_bytes: u64,
    pub materialize_budget_bytes: u64,
    pub estimated_host_ram_bytes: u64,
    pub vram_budget_bytes: u64,
    pub estimated_vram_bytes: u64,
    pub disk_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub architecture: String,
    pub path: String,
    pub n_params: u64,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub is_moe: bool,
    pub context_length: usize,
    pub context_capacity: usize,
    /// Positions per slot whose memory is reserved from the start. A longer
    /// conversation takes more memory when it gets there.
    #[serde(default)]
    pub context_reserved: usize,
    pub rope_freq_base: f32,
    pub rope_dim: usize,
    pub rope_scaling: String,
    pub rms_eps: f32,
    pub file_type: Option<u32>,
    pub quantization: Vec<String>,
    pub tensor_bytes: u64,
    /// Size of the GGUF file on disk in bytes.
    #[serde(default)]
    pub file_bytes: u64,
    pub kv_cache_bytes: usize,
    pub tokenizer_kind: String,
    pub tokenizer_pre: String,
    pub chat_template: bool,
    /// Active compute backend, e.g. `"cpu"` or `"gpu: NVIDIA GeForce RTX 4080 (Vulkan, DiscreteGpu)"`.
    #[serde(default)]
    pub backend: String,
    /// Number of concurrent sequence slots.
    #[serde(default)]
    pub max_slots: usize,
    /// KV-cache element/state layout: `"f16"` or `"int8"` for standard dense/MoE
    /// models (and `"f16"` for `minimaxm31_sakura`), or `"f32"` for the dedicated
    /// f32-state backends (`qwen4exp`, `mimo2`, `muse-glimmer`, `glm5-next`,
    /// `deepseek_v41`).
    #[serde(default)]
    pub kv_type: String,
    /// Effective speculative decoding mode (`off`, `prompt` or `draft`).
    #[serde(default)]
    pub speculative: String,
    /// Draft GGUF model path when a draft model is loaded.
    #[serde(default)]
    pub draft_model: Option<String>,
    /// Maximum draft tokens proposed per speculative round.
    #[serde(default)]
    pub draft_max: usize,
    /// Architecture-specific summary for `qwen4exp` checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qwen4exp: Option<crate::qwen4exp::Qwen4ExpSummary>,
    /// Architecture-specific summary for `muse-glimmer` checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub muse_glimmer: Option<crate::muse_glimmer::MuseGlimmerSummary>,
    /// Architecture-specific summary for `minimaxm31_sakura` checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimaxm3: Option<crate::minimaxm3::MinimaxM3Summary>,
    /// Architecture-specific summary for `mimo2` checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mimo2: Option<crate::mimo2::Mimo2Summary>,
    /// GPU/hybrid layout for `mimo2` when the GPU backend is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mimo2_gpu: Option<Mimo2GpuSummary>,
    /// Architecture-specific summary for `glm5-next` checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glm5_next: Option<crate::glm5_next::Glm5NextSummary>,
    /// Architecture-specific summary for `deepseek_v41` checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deepseek_v41: Option<DeepSeekV41Summary>,
    /// GPU/hybrid layout for `deepseek_v41` when the wgpu backend is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deepseek_v41_gpu: Option<crate::deepseek_v41::DeepSeekV41GpuSummary>,
    /// Source model format label: `"gguf"`, `"safetensors"`, `"torch_bin"`, or
    /// `"hf-dir"` (for SafeTensors or PyTorch weight directories).
    #[serde(default)]
    pub format: String,
    /// Non-fatal warnings from model synthesis (e.g. ignored duplicate tied
    /// output head, materialization fallbacks).
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Unified tiered-offload plan for standard dense/MoE models: budgets,
    /// active-byte route split and bandwidth roofline estimates. Always `None`
    /// for dedicated architectures (`qwen4exp`, `mimo2`, `minimaxm31_sakura`,
    /// `muse-glimmer`, `glm5-next`, `deepseek_v41`), whose layout is reported
    /// in the architecture-specific summaries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offload: Option<TierPlan>,
    /// Loaded multimodal vision tower summary when `--mmproj`/`LOKI_MMPROJ`
    /// was supplied. `None` for text-only sessions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<loki_formats::VisionSummary>,
    /// RAM/VRAM/disk memory plan estimate (RAM-aware defaults, low-memory
    /// profile, configured host caches and per-slot state).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<MemoryPlan>,
}

struct SlotPool {
    free: Vec<usize>,
    busy: Vec<bool>,
    /// Token prefix currently resident in each slot's KV cache.
    cache_tokens: Vec<Vec<u32>>,
    /// Auto-persist state per slot: `Some(tokens)` means the slot's on-disk auto-persist file is
    /// known to hold exactly this token sequence (an empty vector means no file), so a request
    /// ending with the same tokens can skip the snapshot readback/checksum/write. `None` means
    /// the on-disk state is unknown or stale; the next slot drop queues a rewrite or removal.
    persisted_tokens: Vec<Option<Vec<u32>>>,
    /// Slot is reserved for the background persistence worker after a completed request handed
    /// off an autosave job: `busy` stays true and the slot stays out of `free` until the worker
    /// finishes reading the slot KV / writing (or removing) the auto-persist file and releases
    /// it. While draining, only the worker may lock the slot's runner; manual slot operations
    /// cancel a queued job or wait for an in-flight one before taking the slot.
    draining: Vec<bool>,
    /// Queued autosave jobs (at most one per draining slot, so bounded by the slot count).
    /// `active_job` names the slot currently owned by the worker, if any.
    jobs: VecDeque<PersistJob>,
    active_job: Option<usize>,
    /// Set by [`PersistenceWorker::drop`]: the worker drains remaining queued jobs and exits.
    shutdown: bool,
    /// True while `clear_prompt_cache` is in progress. Completions during clearing do not
    /// enqueue new autosave jobs for the old cache epoch; the clear removes files, clears
    /// tracking/caches, then resets this flag under the pool mutex.
    clearing: bool,
    /// Monotonic cache-clear generation, incremented under the pool mutex when a clear claims
    /// the clearing epoch. Slot operations capture it at reservation so a failed manual restore
    /// cannot requeue a stale-epoch autosave after a clear started or completed.
    clear_epoch: u64,
    /// Number of request-thread synchronous persistence fallbacks currently writing outside
    /// the pool mutex (worker unavailable). `clear_prompt_cache` waits for this to reach 0 so
    /// a late sync write cannot resurrect an auto file after clear removes files.
    sync_persist_inflight: usize,
    /// Set by the worker's exit guard when it exits unexpectedly (not during shutdown), so
    /// liveness checks under the pool mutex report the dead worker even while the thread is
    /// still unwinding and `JoinHandle::is_finished()` is still false.
    worker_exited: bool,
    /// Since when a slot has a conversation that is not kept anywhere else.
    unkept: Vec<Option<Instant>>,
    /// The slot whose conversation is being copied; it is busy for that time only.
    copying: Option<usize>,
    #[cfg(test)]
    acquire_waiters: usize,
    #[cfg(test)]
    reserve_waiters: usize,
    #[cfg(test)]
    flush_waiters: usize,
    #[cfg(test)]
    clear_waiters: usize,
}

/// One queued background autosave: write a snapshot for non-empty `tokens`, or remove the
/// slot's auto-persist file when `tokens` is empty (zero-token cancellation/reset).
struct PersistJob {
    slot: usize,
    tokens: Vec<u32>,
}

/// Shared state handed to the background autosave worker thread. Holds `Arc`s to the engine's
/// slots/pool/warning sink, never `Arc<Inner>`, so `Inner` owning the worker handle cannot form
/// a reference cycle.
struct PersistenceContext {
    slots: Vec<Arc<Mutex<RunnerBackend>>>,
    pool: Arc<Mutex<SlotPool>>,
    pool_cv: Arc<Condvar>,
    warnings: Arc<Mutex<Vec<String>>>,
    config: ModelConfig,
    capacity: usize,
    fingerprint: u64,
    dir: PathBuf,
    #[cfg(test)]
    hooks: Mutex<PersistenceTestHooks>,
}

#[cfg(test)]
#[derive(Default)]
struct PersistenceTestHooks {
    /// Called by the worker after popping a job and before taking the slot's runner lock.
    /// Tests use it to pause, delay, or panic a job deterministically.
    before_job: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    /// Called after the worker locks the slot's runner and before `write_slot_snapshot`.
    /// A panic here poisons the runner mutex and exercises snapshot panic recovery.
    in_write: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    /// Called by the worker after popping a job when `exit_worker` is armed, immediately
    /// before the deliberate outside-catch panic. Tests use it to park waiters before death.
    before_worker_exit: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    /// When set, the worker thread panics outside the per-job `catch_unwind` after popping
    /// its next job, terminating the worker for dead-worker recovery tests.
    exit_worker: bool,
}

impl PersistenceContext {
    fn warn(&self, message: String) {
        warn_sink(&self.warnings, message);
    }

    #[cfg(test)]
    fn before_job(&self, slot: usize) {
        let hook = self
            .hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .before_job
            .clone();
        if let Some(hook) = hook {
            hook(slot);
        }
    }

    #[cfg(test)]
    fn in_write(&self, slot: usize) {
        let hook = self
            .hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .in_write
            .clone();
        if let Some(hook) = hook {
            hook(slot);
        }
    }

    #[cfg(test)]
    fn before_worker_exit(&self, slot: usize) {
        let hook = self
            .hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .before_worker_exit
            .clone();
        if let Some(hook) = hook {
            hook(slot);
        }
    }

    #[cfg(test)]
    fn take_worker_exit(&self) -> bool {
        std::mem::take(
            &mut self
                .hooks
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .exit_worker,
        )
    }
}

/// Engine-owned background autosave worker. Dropping it signals shutdown and joins the thread
/// after the worker has drained all queued jobs (so normal engine shutdown/restart persists
/// completed requests).
struct PersistenceWorker {
    context: Arc<PersistenceContext>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for PersistenceWorker {
    fn drop(&mut self) {
        {
            let mut pool = self.context.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.shutdown = true;
            self.context.pool_cv.notify_all();
        }
        let join_error = match self.handle.take() {
            Some(handle) => match handle.join() {
                Ok(()) => None,
                Err(payload) => Some(panic_payload_message(payload.as_ref())),
            },
            None => None,
        };
        // Normal shutdown drains every queued job before the worker exits. If the worker
        // panicked/exited with persistence work still reserved, best-effort finish those
        // snapshots synchronously and record warnings so shutdown never silently drops them.
        let pending: Vec<(usize, Vec<u32>)> = {
            let mut pool = self.context.pool.lock().unwrap_or_else(|e| e.into_inner());
            let pending: Vec<(usize, Vec<u32>)> = (0..pool.draining.len())
                .filter(|&slot| pool.draining[slot])
                .map(|slot| (slot, pool.cache_tokens[slot].clone()))
                .collect();
            pool.jobs.clear();
            pool.active_job = None;
            for &(slot, _) in &pending {
                pool.draining[slot] = false;
            }
            pending
        };
        if let Some(msg) = &join_error {
            warn_sink(
                &self.context.warnings,
                format!("prompt-cache persistence worker panicked on shutdown: {msg}"),
            );
        }
        if !pending.is_empty() {
            let slots: Vec<usize> = pending.iter().map(|(slot, _)| *slot).collect();
            warn_sink(
                &self.context.warnings,
                format!(
                    "prompt-cache persistence worker exited with unfinished jobs for slots {slots:?}; attempting synchronous flush"
                ),
            );
        }
        for (slot, tokens) in pending {
            let path =
                slot_cache::auto_cache_path(&self.context.dir, self.context.fingerprint, slot);
            // Recovery writes run from Drop (possibly while unwinding): catch panics per slot
            // so one failing snapshot cannot escape Drop, wedge the slot, or abort a double
            // panic. Any recovered slot is still released below.
            let result: Result<(), EngineError> = match std::panic::catch_unwind(
                std::panic::AssertUnwindSafe(|| -> Result<(), EngineError> {
                    if tokens.is_empty() {
                        slot_cache::remove_snapshot_file(&path)
                    } else {
                        let mut runner = self.context.slots[slot]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        #[cfg(test)]
                        self.context.in_write(slot);
                        write_slot_snapshot(
                            &self.context.config,
                            self.context.capacity,
                            self.context.fingerprint,
                            &mut runner,
                            &tokens,
                            &path,
                        )
                        .map(|_| ())
                    }
                }),
            ) {
                Ok(result) => result,
                Err(payload) => Err(EngineError::Inference(format!(
                    "worker shutdown recovery panicked: {}",
                    panic_payload_message(payload.as_ref())
                ))),
            };
            let ok = result.is_ok();
            if let Err(e) = result {
                warn_sink(
                    &self.context.warnings,
                    format!(
                        "failed to flush prompt cache '{}' during worker shutdown recovery: {e}",
                        path.display()
                    ),
                );
            }
            let mut pool = self.context.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.persisted_tokens[slot] = if ok { Some(tokens) } else { None };
            pool.busy[slot] = false;
            if !pool.free.contains(&slot) {
                pool.free.push(slot);
            }
            drop(pool);
            self.context.pool_cv.notify_all();
        }
    }
}

/// Push one prompt-cache warning to both stderr and the engine's warning list. Stderr write
/// errors are ignored so a closed stderr can never panic a worker job.
fn warn_sink(warnings: &Mutex<Vec<String>>, message: String) {
    {
        let mut stderr = std::io::stderr();
        let _ = writeln!(stderr, "loki: prompt cache warning: {message}");
    }
    warnings
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(message);
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn persistence_worker_loop(context: Arc<PersistenceContext>) {
    /// Outer guard for the worker thread: whether the loop exits normally or panics outside
    /// the per-job catch_unwind (for example an injected termination or allocation panic),
    /// an unexpected exit (!shutdown) atomically recovers reserved slots, records the
    /// dead-worker flag under the pool mutex, and wakes every parked waiter via notify_all.
    struct WorkerExitGuard {
        context: Arc<PersistenceContext>,
    }
    impl Drop for WorkerExitGuard {
        fn drop(&mut self) {
            let warning = {
                let mut pool = self.context.pool.lock().unwrap_or_else(|e| e.into_inner());
                if pool.shutdown {
                    None
                } else {
                    let recovered = recover_dead_persistence_slots(&mut pool);
                    pool.worker_exited = true;
                    let message = if recovered.is_empty() {
                        "prompt-cache persistence worker stopped unexpectedly".to_string()
                    } else {
                        format!(
                            "prompt-cache persistence worker stopped unexpectedly; recovered slots {recovered:?}"
                        )
                    };
                    // Record the warning while still holding the pool mutex so any thread that
                    // observes `worker_exited` (or wakes from the notify below) sees the
                    // recovered state and its warning together.
                    self.context
                        .warnings
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(message.clone());
                    Some(message)
                }
            };
            if let Some(message) = warning {
                let mut stderr = std::io::stderr();
                let _ = writeln!(stderr, "loki: prompt cache warning: {message}");
            }
            self.context.pool_cv.notify_all();
        }
    }
    let _exit_guard = WorkerExitGuard {
        context: Arc::clone(&context),
    };
    loop {
        let job = {
            let mut pool = context.pool.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = pool.jobs.pop_front() {
                    pool.active_job = Some(job.slot);
                    break Some(job);
                }
                if pool.shutdown {
                    // Queue is empty: all handed-off jobs were drained.
                    break None;
                }
                pool = context
                    .pool_cv
                    .wait(pool)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(job) = job else { break };
        #[cfg(test)]
        if context.take_worker_exit() {
            // Deliberately outside the per-job catch_unwind: terminates the worker thread
            // with an active job reserved to exercise dead-worker recovery paths. The hook
            // lets tests park waiters while the worker is still alive but about to die.
            context.before_worker_exit(job.slot);
            panic!("injected persistence worker termination");
        }
        process_persist_job(&context, job);
    }
}

/// Execute one queued autosave and always release the slot afterwards. Panics inside the
/// snapshot/removal (including injected test hooks or a backend validation panic) are caught,
/// recorded as a warning, leave `persisted_tokens` unknown so the next completion retries, and
/// keep the worker alive for later jobs.
fn process_persist_job(context: &PersistenceContext, job: PersistJob) {
    let path = slot_cache::auto_cache_path(&context.dir, context.fingerprint, job.slot);
    let outcome: Result<(), EngineError> = match std::panic::catch_unwind(
        std::panic::AssertUnwindSafe(|| -> Result<(), EngineError> {
            #[cfg(test)]
            context.before_job(job.slot);
            if job.tokens.is_empty() {
                slot_cache::remove_snapshot_file(&path)
            } else {
                let mut runner = context.slots[job.slot]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                #[cfg(test)]
                context.in_write(job.slot);
                write_slot_snapshot(
                    &context.config,
                    context.capacity,
                    context.fingerprint,
                    &mut runner,
                    &job.tokens,
                    &path,
                )
                .map(|_| ())
            }
        }),
    ) {
        Ok(result) => result,
        Err(payload) => Err(EngineError::Inference(format!(
            "persistence worker panicked: {}",
            panic_payload_message(payload.as_ref())
        ))),
    };
    let ok = outcome.is_ok();
    if let Err(e) = &outcome {
        // Record the warning before waking `flush_persistence` waiters so a flush that
        // returns after this job can observe the failure in `persistence_warnings()`.
        context.warn(format!(
            "failed to persist prompt cache '{}': {e}",
            path.display()
        ));
    }
    {
        let mut pool = context.pool.lock().unwrap_or_else(|e| e.into_inner());
        pool.persisted_tokens[job.slot] = if ok { Some(job.tokens.clone()) } else { None };
        pool.draining[job.slot] = false;
        if pool.active_job == Some(job.slot) {
            pool.active_job = None;
        }
        pool.busy[job.slot] = false;
        if !pool.free.contains(&job.slot) {
            pool.free.push(job.slot);
        }
        drop(pool);
        context.pool_cv.notify_all();
    }
}

/// Mutable state of the optional draft GGUF model (CPU runner, own KV cache).
struct DraftRunner {
    runner: Runner,
    /// Accepted token prefix currently resident in the draft KV cache.
    /// `committed.len() == runner.position()` outside of draft proposal.
    committed: Vec<u32>,
    /// Draft logits for the next token after `committed`.
    logits: Vec<f32>,
    logits_ok: bool,
}

impl DraftRunner {
    /// Start a request: reuse the longest cached draft prefix (when prompt
    /// caching is enabled) and prefill the remaining prompt tokens.
    fn begin_request(&mut self, prompt_ids: &[u32], prompt_cache: bool) -> Result<(), EngineError> {
        let mut reused = 0usize;
        if prompt_cache && !self.committed.is_empty() {
            let lcp = common_prefix_len(&self.committed, prompt_ids);
            reused = lcp
                .min(prompt_ids.len().saturating_sub(1))
                .min(self.runner.position());
        }
        self.runner.rewind(reused);
        self.committed.truncate(reused);
        self.logits_ok = false;
        let tail = &prompt_ids[reused..];
        let last = self.runner.prefill_batch(tail, reused, true)?;
        self.committed.extend_from_slice(tail);
        match last {
            Some(l) => {
                self.logits = l;
                self.logits_ok = true;
                Ok(())
            }
            None => Err(EngineError::Inference(
                "draft model prefill did not produce logits".to_string(),
            )),
        }
    }

    /// Feed accepted history tokens `history[committed.len()..up_to]` into the
    /// draft KV cache (skipped for tokens already resident).
    fn sync_to(&mut self, history: &[u32], up_to: usize) -> Result<(), EngineError> {
        if up_to < self.committed.len() || history.len() < up_to {
            return Err(EngineError::Inference(format!(
                "draft model sync out of range: committed {}, target {up_to}, history {}",
                self.committed.len(),
                history.len()
            )));
        }
        if up_to == self.committed.len() {
            if !self.logits_ok {
                // Recompute the logits of the last committed token so the
                // draft distribution corresponds to position `up_to`.
                let pos = up_to.checked_sub(1).ok_or_else(|| {
                    EngineError::Inference("draft model has no prompt tokens".to_string())
                })?;
                let tok = history[pos];
                self.runner.rewind(pos);
                self.committed.truncate(pos);
                let l = self.runner.forward_token(tok, pos)?.to_vec();
                self.committed.push(tok);
                self.logits = l;
                self.logits_ok = true;
            }
            return Ok(());
        }
        for i in self.committed.len()..up_to {
            let tok = history[i];
            let l = self.runner.forward_token(tok, i)?.to_vec();
            self.committed.push(tok);
            self.logits = l;
        }
        self.logits_ok = true;
        Ok(())
    }

    /// Propose up to `max_drafts` greedy draft tokens starting at `pos` (the
    /// draft must already be synced to `pos`). Every proposed draft is fed
    /// into the draft KV cache, so accepted drafts remain resident and
    /// rejected ones are discarded by [`DraftRunner::accept_and_rewind`].
    fn propose(&mut self, pos: usize, max_drafts: usize) -> Result<Vec<u32>, EngineError> {
        let params = SamplingParams::greedy(1);
        let mut drafts = Vec::with_capacity(max_drafts);
        for i in 0..max_drafts {
            let draft = greedy_token(&mut self.logits, &[], &params)?;
            drafts.push(draft);
            let l = self.runner.forward_token(draft, pos + i)?.to_vec();
            self.logits = l;
        }
        self.logits_ok = false;
        Ok(drafts)
    }

    /// After target verification accepted `accepted_drafts` (out of the
    /// proposed batch fed into the draft KV), commit those tokens and rewind
    /// the draft KV past the rejected draft rows.
    fn accept_and_rewind(&mut self, accepted_drafts: &[u32], keep: usize) {
        debug_assert_eq!(self.committed.len() + accepted_drafts.len(), keep);
        self.committed.extend_from_slice(accepted_drafts);
        let keep = keep.min(self.committed.len());
        self.committed.truncate(keep);
        self.runner.rewind(keep);
        self.logits_ok = false;
    }

    /// Shrink the committed draft prefix (used when generation stops before
    /// every accepted draft was forwarded) and discard trailing draft rows.
    fn truncate_to(&mut self, keep: usize) {
        let keep = keep.min(self.committed.len());
        self.committed.truncate(keep);
        self.runner.rewind(keep);
        self.logits_ok = false;
    }
}

/// Shared draft model handle (single CPU runner + KV cache, mutex-protected).
struct DraftModel {
    runner: Mutex<DraftRunner>,
    path: String,
}

impl DraftModel {
    fn load(
        path: &Path,
        target_tokenizer: &Tokenizer,
        target_vocab: usize,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        let err = |msg: String| EngineError::DraftModel(msg);
        let opened = loki_formats::open_model(path).map_err(|e| {
            err(format!(
                "failed to open draft model '{}': {e}",
                path.display()
            ))
        })?;
        let gguf = Arc::new(opened.gguf);
        let tokenizer = Tokenizer::from_gguf(&gguf).map_err(|e| {
            err(format!(
                "failed to load draft tokenizer '{}': {e}",
                path.display()
            ))
        })?;
        let config = ModelConfig::from_gguf(&gguf).map_err(|e| {
            err(format!(
                "failed to read draft model config '{}': {e}",
                path.display()
            ))
        })?;
        if tokenizer.vocab_size() != config.n_vocab {
            return Err(err(format!(
                "draft model '{}': tokenizer has {} tokens but the embedding table has {} rows",
                path.display(),
                tokenizer.vocab_size(),
                config.n_vocab
            )));
        }
        if config.n_vocab != target_vocab {
            return Err(err(format!(
                "draft model '{}' is incompatible with the target model: vocabulary size {} differs from target vocabulary size {}",
                path.display(),
                config.n_vocab,
                target_vocab
            )));
        }
        if let Some(reason) = target_tokenizer.vocab_mismatch(&tokenizer) {
            return Err(err(format!(
                "draft model '{}' is incompatible with the target model tokenizer: {reason}",
                path.display()
            )));
        }
        // The draft model runs on a CPU runner with an f16 KV cache: int8 KV
        // would only add quantization noise to proposals that the target
        // verifies exactly anyway.
        let runner =
            Runner::new(Arc::clone(&gguf), config, capacity, KvCacheType::F16).map_err(|e| {
                err(format!(
                    "failed to initialize draft model '{}': {e}",
                    path.display()
                ))
            })?;
        Ok(Self {
            runner: Mutex::new(DraftRunner {
                runner,
                committed: Vec::new(),
                logits: Vec::new(),
                logits_ok: false,
            }),
            path: path.display().to_string(),
        })
    }
}

struct Inner {
    slots: Vec<Arc<Mutex<RunnerBackend>>>,
    pool: Arc<Mutex<SlotPool>>,
    pool_cv: Arc<Condvar>,
    prompt_cache: bool,
    /// Longest possible context.
    capacity: usize,
    /// Positions per slot whose memory is reserved from the start.
    reserved: usize,
    fingerprint: u64,
    prompt_cache_dir: Option<PathBuf>,
    parking: Arc<Parking>,
    /// Goes before the slots do.
    keeper: Option<Keeper>,
    warnings: Arc<Mutex<Vec<String>>>,
    tokenizer: Tokenizer,
    config: ModelConfig,
    /// Snapshot layout of every slot runner (identical across slots); used to
    /// validate a manual restore before reserving the slot / touching its
    /// pending autosave job.
    snapshot_backend: SnapshotBackend,
    snapshot_cpu_layers: usize,
    kv_type: KvCacheType,
    chat_template: Option<String>,
    info: ModelInfo,
    /// Effective speculative mode (`Off`, `Prompt` or `Draft`).
    speculative: SpeculativeMode,
    draft_max: usize,
    /// Draft GGUF model; present only when the effective mode is `Draft`.
    draft: Option<Arc<DraftModel>>,
    /// Background autosave worker when automatic prompt-cache persistence is enabled.
    persistence: Option<PersistenceWorker>,
    #[cfg(test)]
    waiter_cv: Condvar,
    #[cfg(test)]
    sync_persist_hook: Mutex<Option<Arc<dyn Fn(usize) + Send + Sync>>>,
    #[cfg(test)]
    clear_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    #[cfg(test)]
    clear_after_wipe_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    #[cfg(test)]
    reserve_wake_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    #[cfg(test)]
    restore_apply_hook: Mutex<Option<Arc<dyn Fn(usize) -> Result<(), EngineError> + Send + Sync>>>,
    /// Shared GPU context handle used to read paged KV / MoE cache statistics
    /// without locking a generation slot.
    #[cfg(feature = "gpu")]
    paging: Option<Arc<crate::gpu::GpuShared>>,
    #[cfg(feature = "gpu")]
    moe_shared: Option<Arc<crate::gpu::GpuShared>>,
    /// Shared host-RAM/disk routed-expert tier, if enabled.
    offload_tier: Option<Arc<crate::expert_tier::ExpertTier>>,
    /// Loaded multimodal vision runtime (`--mmproj`), if any.
    vision: Option<crate::vision::VisionRuntime>,
    /// RAII claim on the process-wide host-RAM coordinator for active host
    /// tiers (released when the engine is dropped).
    _host_budget_guard: Option<crate::ram_budget::HostBudgetGuard>,
    /// Optional explicit dense host-RAM LRU weight tier.
    dense_tier: Option<Arc<crate::dense_tier::DenseHostTier>>,
    /// The last field, as fields are dropped in this order.
    #[cfg(feature = "gpu")]
    _release: crate::gpu::DeviceRelease,
}

/// Thread-safe handle to a loaded model. Generation requests are serialized.
#[derive(Clone)]
pub struct Engine {
    inner: Arc<Inner>,
}

static SEED_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Test-only: makes the next `Engine::load` on this thread fail to spawn the
    /// persistence worker, exercising the synchronous persistence fallback.
    static FORCE_PERSISTENCE_WORKER_SPAWN_FAILURE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

fn random_seed() -> u64 {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let c = SEED_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
    (t ^ c.wrapping_mul(0x9E37_79B9_7F4A_7C15)).rotate_left(17) | 1
}

fn extract_template(gguf: &GgufFile) -> Option<String> {
    if let Some(t) = gguf.get_str("tokenizer.chat_template") {
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    for (k, v) in gguf.metadata() {
        if k.starts_with("tokenizer.chat_template.") {
            if let Some(s) = v.as_str() {
                if !s.is_empty() {
                    return Some(s.to_string());
                }
            }
        }
    }
    None
}

struct WeightStats {
    n_params: u64,
    tensor_bytes: u64,
    quantization: Vec<String>,
}

/// Deferred construction parameters for the standard-MoE host/disk expert
/// tier. The tier (and any first-use pack build) is created lazily only when a
/// CPU or hybrid prefix runner is actually constructed, after backend
/// validation/GPU initialization.
#[derive(Clone, Debug)]
struct ExpertTierSpec {
    host_cache_bytes: u64,
    disk_dir: Option<PathBuf>,
    prefetch_slots: u32,
}

fn build_expert_tier(
    gguf: &Arc<GgufFile>,
    config: &ModelConfig,
    spec: Option<&ExpertTierSpec>,
    defer_disk: bool,
    tier_out: &mut Option<Arc<crate::expert_tier::ExpertTier>>,
) -> Result<Option<Arc<crate::expert_tier::ExpertTier>>, EngineError> {
    let Some(spec) = spec else {
        return Ok(tier_out.clone());
    };
    if !config.is_moe() {
        return Ok(tier_out.clone());
    }
    if spec.host_cache_bytes == 0 && spec.disk_dir.is_none() {
        return Ok(tier_out.clone());
    }
    if tier_out.is_none() {
        let tier = if defer_disk {
            crate::expert_tier::ExpertTier::new_deferred_disk(
                Arc::clone(gguf),
                config,
                spec.host_cache_bytes,
                spec.disk_dir.as_deref(),
                spec.prefetch_slots,
            )?
        } else {
            crate::expert_tier::ExpertTier::new(
                Arc::clone(gguf),
                config,
                spec.host_cache_bytes,
                spec.disk_dir.as_deref(),
                spec.prefetch_slots,
            )?
        };
        *tier_out = Some(Arc::new(tier));
    }
    Ok(tier_out.clone())
}

#[allow(clippy::too_many_arguments)]
fn cpu_backends(
    gguf: &Arc<GgufFile>,
    config: &ModelConfig,
    capacity: usize,
    slots: usize,
    kv_type: KvCacheType,
    tier_spec: Option<&ExpertTierSpec>,
    tier_out: &mut Option<Arc<crate::expert_tier::ExpertTier>>,
    memory: &HostMemory,
    low_memory: bool,
    dense_tier: Option<&Arc<crate::dense_tier::DenseHostTier>>,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let per_slot = config
        .kv_cache_bytes(capacity, config.n_layer, kv_type)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| EngineError::Inference("KV cache size overflow".into()))?;
    check_host_state(
        memory,
        low_memory,
        per_slot,
        slots,
        &format!(
            "{} CPU state for {slots} slot(s) at {capacity} tokens",
            config.arch
        ),
    )?;
    let expert_tier = build_expert_tier(gguf, config, tier_spec, false, tier_out)?;
    let mut runners = Vec::with_capacity(slots);
    for _ in 0..slots {
        runners.push(RunnerBackend::Cpu(
            Runner::new_with_expert_tier(
                Arc::clone(gguf),
                config.clone(),
                capacity,
                kv_type,
                config.n_layer,
                expert_tier.clone(),
            )?
            .with_dense_tier(dense_tier.cloned()),
        ));
    }
    let label = if kv_type == KvCacheType::Int8 {
        "cpu, kv int8".to_string()
    } else {
        "cpu".to_string()
    };
    Ok((runners, label))
}

fn kv_label_suffix(kv_type: KvCacheType) -> &'static str {
    if kv_type == KvCacheType::Int8 {
        ", kv int8"
    } else {
        ""
    }
}

#[cfg(feature = "gpu")]
fn load_gpu_backends(
    gguf: &Arc<GgufFile>,
    config: &ModelConfig,
    capacity: usize,
    slots: usize,
    required: bool,
    gpu_weights: GpuWeightFormat,
    gpu_layers: GpuLayers,
    kv_type: KvCacheType,
    plan: Option<&crate::planner::GpuPlan>,
    paging: Option<&KvPagingRequest>,
    fingerprint: u64,
    moe_expert_cache_mib: Option<u64>,
    vram_budget_mib: Option<u64>,
    planned_moe_cache_bytes: Option<u64>,
    moe_expert_format: MoeExpertFormat,
    moe_storage: Option<crate::moe_cache::ExpertStorageMode>,
    moe_fast_path: MoeFastPath,
    tier_spec: Option<&ExpertTierSpec>,
    tier_out: &mut Option<Arc<crate::expert_tier::ExpertTier>>,
    memory: &HostMemory,
    low_memory: bool,
    dense_tier: Option<&Arc<crate::dense_tier::DenseHostTier>>,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let total_layers = config.n_layer;
    let count = match gpu_layers {
        GpuLayers::All | GpuLayers::Auto => total_layers,
        GpuLayers::Fixed(n) => n.min(total_layers),
    };
    if count == 0 {
        return cpu_backends(
            gguf, config, capacity, slots, kv_type, tier_spec, tier_out, memory, low_memory,
            dense_tier,
        );
    }
    if count < total_layers {
        // Hybrid suffix: only the CPU prefix layers own host KV state. Full-GPU
        // KV lives in VRAM; paged GPU KV is bounded by the paged pool.
        let cpu_layers = total_layers - count;
        let per_slot = config
            .kv_cache_bytes(capacity, cpu_layers, kv_type)
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| EngineError::Inference("KV cache size overflow".into()))?;
        check_host_state(
            memory,
            low_memory,
            per_slot,
            slots,
            &format!(
                "{} CPU-prefix KV state ({cpu_layers} layers) for {slots} slot(s) at {capacity} tokens",
                config.arch
            ),
        )?;
    }
    let mut moe_cache_bytes = 0u64;
    let mut moe_storage = moe_storage;
    if config.is_moe() {
        if moe_expert_cache_mib == Some(0) {
            return Err(EngineError::Inference(
                "GPU MoE execution is disabled by --moe-expert-cache-mib 0; use --device cpu, --gpu-layers 0, or a positive cache budget".to_string(),
            ));
        }
        if paging.is_some() {
            return Err(EngineError::KvPaging(
                "MoE models are not supported with paged KV in Phase 1; omit --kv-page-dir"
                    .to_string(),
            ));
        }
        if moe_storage.is_none() {
            moe_storage = Some(crate::moe_cache::resolve_expert_storage(
                gguf,
                config,
                moe_expert_format,
                gpu_weights,
            )?);
        }
        let budget_mib = vram_budget_mib.unwrap_or_else(|| {
            default_vram_budget_mib_for(memory, DEFAULT_VRAM_BUDGET_MIB, low_memory)
        });
        moe_cache_bytes = match planned_moe_cache_bytes {
            Some(bytes) => bytes,
            None => crate::planner::plan_moe_cache_bytes_with_format(
                gguf.as_ref(),
                config,
                capacity,
                slots,
                gpu_weights,
                kv_type,
                count,
                budget_mib,
                moe_expert_cache_mib,
                moe_expert_format,
            )?,
        };
    }
    let kv_suffix = kv_label_suffix(kv_type);
    let result: Result<(Vec<RunnerBackend>, String), String> = if count >= total_layers {
        // Full-GPU MoE can still consume the host-RAM/disk expert tier
        // (`gpu+ram`/`gpu+disk`/auto with host or disk flags). Disk packs are
        // opened/built lazily on first actual disk use so a cache that never
        // misses never builds a pack.
        build_expert_tier(gguf, config, tier_spec, true, tier_out)
            .map_err(|e| e.to_string())
            .and_then(|full_tier| {
                crate::gpu::create_gpu_runners_with_tier(
                    gguf,
                    config,
                    capacity,
                    slots,
                    gpu_weights,
                    kv_type,
                    paging,
                    fingerprint,
                    moe_cache_bytes,
                    moe_storage,
                    moe_fast_path,
                    full_tier,
                )
                .map(|(runners, label)| {
                    let backends: Vec<RunnerBackend> =
                        runners.into_iter().map(RunnerBackend::Gpu).collect();
                    let backend = if let Some(p) = plan {
                        format!(
                            "gpu(auto): {} GPU layers on {label} within {} MiB budget [{}]{}",
                            p.gpu_layers,
                            p.budget_bytes / MIB,
                            p.breakdown(),
                            kv_suffix
                        )
                    } else {
                        format!("gpu: {label}{kv_suffix}")
                    };
                    (backends, backend)
                })
            })
    } else {
        let cpu_layers = total_layers - count;
        // Construct the shared tier (with deferred disk pack build) before the
        // GPU suffix so both the GPU suffix's routed-expert misses and the CPU
        // prefix's routed experts share one host/disk tier. A rejected GPU
        // configuration still never touches the pack directory.
        build_expert_tier(gguf, config, tier_spec, true, tier_out)
            .map_err(|e| e.to_string())
            .and_then(|expert_tier| {
                crate::gpu::create_gpu_runners_partial_with_tier(
                    gguf,
                    config,
                    capacity,
                    slots,
                    gpu_weights,
                    count,
                    kv_type,
                    paging,
                    fingerprint,
                    moe_cache_bytes,
                    moe_storage,
                    moe_fast_path,
                    expert_tier.clone(),
                )
                .and_then(|(gpu_runners, label)| {
                    let mut backends = Vec::with_capacity(gpu_runners.len());
                    for gpu in gpu_runners {
                        let cpu = Runner::new_with_expert_tier(
                            Arc::clone(gguf),
                            config.clone(),
                            capacity,
                            kv_type,
                            cpu_layers,
                            expert_tier.clone(),
                        )
                        .map_err(|e| e.to_string())?
                        .with_dense_tier(dense_tier.cloned());
                        backends.push(RunnerBackend::Hybrid(HybridRunner::new(cpu, gpu)));
                    }
                    let backend = if let Some(p) = plan {
                        format!(
                            "hybrid(auto): {count} GPU layers (last) + {cpu_layers} CPU layers on {label} within {} MiB budget [{}]{}",
                            p.budget_bytes / MIB,
                            p.breakdown(),
                            kv_suffix
                        )
                    } else {
                        format!(
                            "hybrid: {count} GPU layers (last) + {cpu_layers} CPU layers on {label}{kv_suffix}"
                        )
                    };
                    Ok((backends, backend))
                })
            })
    };
    match result {
        Ok(v) => Ok(v),
        Err(msg) if paging.is_some() => Err(EngineError::KvPaging(msg)),
        Err(msg) if required => Err(EngineError::Inference(format!(
            "GPU backend requested but failed to initialize: {msg}"
        ))),
        Err(msg) => Err(EngineError::Inference(msg)),
    }
}

#[cfg(not(feature = "gpu"))]
fn load_gpu_backends(
    _gguf: &Arc<GgufFile>,
    _config: &ModelConfig,
    _capacity: usize,
    _slots: usize,
    required: bool,
    _gpu_weights: GpuWeightFormat,
    _gpu_layers: GpuLayers,
    _kv_type: KvCacheType,
    _plan: Option<&crate::planner::GpuPlan>,
    paging: Option<&KvPagingRequest>,
    _fingerprint: u64,
    _moe_expert_cache_mib: Option<u64>,
    _vram_budget_mib: Option<u64>,
    _planned_moe_cache_bytes: Option<u64>,
    _moe_expert_format: MoeExpertFormat,
    _moe_storage: Option<crate::moe_cache::ExpertStorageMode>,
    _moe_fast_path: MoeFastPath,
    _tier_spec: Option<&ExpertTierSpec>,
    _tier_out: &mut Option<Arc<crate::expert_tier::ExpertTier>>,
    _memory: &HostMemory,
    _low_memory: bool,
    _dense_tier: Option<&Arc<crate::dense_tier::DenseHostTier>>,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    if paging.is_some() {
        return Err(EngineError::KvPaging(
            "KV paging requires the GPU backend (GPU support is not compiled in)".to_string(),
        ));
    }
    let msg =
        "GPU support is not compiled in (build loki-engine with the `gpu` feature)".to_string();
    if required {
        Err(EngineError::Inference(format!(
            "GPU backend requested but unavailable: {msg}"
        )))
    } else {
        Err(EngineError::Inference(msg))
    }
}

fn qwen4exp_cpu_backends(
    gguf: &Arc<GgufFile>,
    cfg: &Qwen4ExpConfig,
    capacity: usize,
    slots: usize,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let per_slot = u64::try_from(crate::qwen4exp::state::state_bytes(cfg, capacity))
        .map_err(|_| EngineError::Inference("qwen4exp state size overflow".into()))?;
    check_host_state(
        memory,
        low_memory,
        per_slot,
        slots,
        &format!("qwen4exp CPU state for {slots} slot(s) at {capacity} tokens"),
    )?;
    let mut runners = Vec::with_capacity(slots);
    for _ in 0..slots {
        runners.push(RunnerBackend::Qwen4Exp(Box::new(Qwen4ExpRunner::new(
            Arc::clone(gguf),
            cfg.clone(),
            capacity,
        )?)));
    }
    Ok((runners, "cpu (qwen4exp)".to_string()))
}

#[allow(clippy::too_many_arguments)]
fn qwen4exp_backends(
    gguf: &Arc<GgufFile>,
    cfg: &Qwen4ExpConfig,
    capacity: usize,
    slots: usize,
    device: Device,
    gpu_layers: GpuLayers,
    vram_budget_mib: Option<u64>,
    moe_expert_cache_mib: Option<u64>,
    options: &EngineOptions,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let use_cpu = device == Device::Cpu || gpu_layers == GpuLayers::Fixed(0);
    if use_cpu {
        return qwen4exp_cpu_backends(gguf, cfg, capacity, slots, memory, low_memory);
    }
    if let GpuLayers::Fixed(n) = gpu_layers {
        if n > 0 && n < cfg.n_layer {
            return Err(EngineError::UnsupportedFeature(format!(
                "qwen4exp: partial GPU layer offload ({n} of {} text layers) is not implemented; the wgpu runner executes the full text stack as a hybrid (dense weights in VRAM + VRAM routed-expert cache + host RAM/mmap remainder); use --gpu-layers all, auto or 0",
                cfg.n_layer
            )));
        }
    }
    #[cfg(feature = "gpu")]
    {
        if !crate::qwen4exp::gpu::gpu_available() {
            if device == Device::Auto {
                validate_qwen4exp_auto_cpu_fallback(options)?;
                let (runners, _) =
                    qwen4exp_cpu_backends(gguf, cfg, capacity, slots, memory, low_memory)?;
                return Ok((
                    runners,
                    "cpu (qwen4exp; auto: no GPU adapter available)".to_string(),
                ));
            }
            return Err(EngineError::Inference(
                "qwen4exp GPU runner requested but no suitable GPU adapter is available (set LOKI_GPU_ADAPTER or use --device cpu)".into(),
            ));
        }
        let effective_vram = vram_budget_mib.or_else(|| {
            low_memory.then(|| {
                default_vram_budget_mib_for(
                    memory,
                    crate::qwen4exp::gpu::DEFAULT_QWEN4_VRAM_BUDGET_MIB,
                    true,
                )
            })
        });
        let shared = match crate::qwen4exp::gpu::Qwen4ExpGpuShared::new(
            Arc::clone(gguf),
            cfg.clone(),
            capacity,
            slots,
            effective_vram,
            moe_expert_cache_mib,
            !matches!(
                options.speculative,
                SpeculativeMode::Off | SpeculativeMode::Prompt
            ),
        ) {
            Ok(shared) => shared,
            Err(error) if device == Device::Auto => {
                let text = error.to_string();
                if text.contains("no suitable GPU adapter")
                    || text.contains("request_device failed")
                {
                    validate_qwen4exp_auto_cpu_fallback(options)?;
                    let (runners, _) =
                        qwen4exp_cpu_backends(gguf, cfg, capacity, slots, memory, low_memory)?;
                    return Ok((
                        runners,
                        format!("cpu (qwen4exp; auto: GPU unavailable: {error})"),
                    ));
                }
                return Err(error);
            }
            Err(error) => return Err(error),
        };
        let layout = shared.layout().clone();
        let mut runners = Vec::with_capacity(slots);
        for _ in 0..slots {
            runners.push(RunnerBackend::Qwen4ExpGpu(Box::new(
                crate::qwen4exp::gpu::Qwen4ExpGpuRunner::from_shared(
                    Arc::clone(&shared),
                    capacity,
                )?,
            )));
        }
        let label = format!(
            "gpu (qwen4exp hybrid: {} {}; dense {:.2} GiB + expert cache {} slots/{:.2} GiB in VRAM, PLE table gather on CPU; GPU routing)",
            layout.adapter,
            layout.api,
            layout.dense_vram_bytes as f64 / 1073741824.0,
            layout.expert_cache_slots,
            layout.expert_cache_bytes as f64 / 1073741824.0,
        );
        Ok((runners, label))
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (
            vram_budget_mib,
            moe_expert_cache_mib,
            options,
            memory,
            low_memory,
        );
        if device == Device::Auto {
            validate_qwen4exp_auto_cpu_fallback(options)?;
            let (runners, _) =
                qwen4exp_cpu_backends(gguf, cfg, capacity, slots, memory, low_memory)?;
            return Ok((
                runners,
                "cpu (qwen4exp; auto: GPU support is not compiled in)".to_string(),
            ));
        }
        Err(EngineError::Inference(
            "qwen4exp GPU runner requested but GPU support is not compiled in (build loki-engine with the `gpu` feature); use --device cpu".into(),
        ))
    }
}

/// Whether the dense MiniMax-M3 weights should go to the GPU: always when it is
/// required, otherwise when an adapter is present and they fit the VRAM budget.
fn minimaxm3_wants_gpu(
    gguf: &GgufFile,
    cfg: &MinimaxM3Config,
    device: Device,
    gpu_layers: GpuLayers,
    vram_budget_mib: Option<u64>,
) -> bool {
    match device {
        Device::Cpu => false,
        _ if gpu_layers == GpuLayers::Fixed(0) => false,
        Device::Gpu => true,
        #[cfg(feature = "gpu")]
        Device::Auto => crate::minimaxm3::gpu::usable(gguf, cfg, vram_budget_mib),
        #[cfg(not(feature = "gpu"))]
        Device::Auto => {
            let _ = (gguf, cfg, vram_budget_mib);
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn minimaxm3_backends(
    gguf: &Arc<GgufFile>,
    cfg: &MinimaxM3Config,
    capacity: usize,
    slots: usize,
    device: Device,
    gpu_layers: GpuLayers,
    vram_budget_mib: Option<u64>,
    expert_cache_mib: Option<u64>,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let per_slot = u64::try_from(cfg.validate_capacity(capacity)?)
        .map_err(|_| EngineError::Inference("minimaxm3 state size overflow".into()))?;
    check_host_state(
        memory,
        low_memory,
        per_slot,
        slots,
        &format!("minimaxm3 CPU state for {slots} slot(s) at {capacity} tokens"),
    )?;
    let wants_gpu = minimaxm3_wants_gpu(gguf, cfg, device, gpu_layers, vram_budget_mib);
    let cache_mib =
        expert_cache_mib.unwrap_or_else(|| default_expert_cache_mib(gguf, wants_gpu, low_memory));
    let model = if wants_gpu {
        #[cfg(feature = "gpu")]
        let loaded =
            MinimaxM3Model::with_gpu(Arc::clone(gguf), cfg.clone(), cache_mib, vram_budget_mib);
        #[cfg(not(feature = "gpu"))]
        let loaded: Result<MinimaxM3Model, _> = Err(EngineError::UnsupportedFeature(
            "minimaxm3: the wgpu GPU backend is not compiled in (enable the gpu feature); use --device cpu".into(),
        ));
        match loaded {
            Ok(model) => Some(model),
            Err(error) if device == Device::Gpu => return Err(error),
            // `auto` falls back to the CPU, which keeps the dense weights in RAM.
            Err(_) => None,
        }
    } else {
        None
    };
    let model = match model {
        Some(model) => model,
        None => {
            let cache_mib = if wants_gpu {
                cache_mib.min(default_expert_cache_mib(gguf, false, low_memory))
            } else {
                cache_mib
            };
            MinimaxM3Model::new(Arc::clone(gguf), cfg.clone(), cache_mib)?
        }
    };
    #[cfg(feature = "gpu")]
    let gpu = model.gpu_weights().map(|(adapter, bytes)| {
        let on_cpu = if model.gpu_attention() {
            "routed experts"
        } else {
            "attention and routed experts"
        };
        format!(
            "gpu (minimaxm3 hybrid: {adapter}; dense weights {:.2} GiB in VRAM, {on_cpu} on the CPU)",
            bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        )
    });
    #[cfg(not(feature = "gpu"))]
    let gpu: Option<String> = None;
    let label = gpu.unwrap_or_else(|| "cpu (minimaxm3)".to_string());
    let model = Arc::new(model);
    let mut runners = Vec::with_capacity(slots);
    for _ in 0..slots {
        runners.push(RunnerBackend::MinimaxM3(Box::new(MinimaxM3Runner::new(
            Arc::clone(&model),
            capacity,
        )?)));
    }
    Ok((runners, label))
}

/// Reject options whose backend paths are not implemented for MiniMax-M3 yet.
pub fn validate_minimaxm3_options(options: &EngineOptions) -> Result<(), EngineError> {
    let unsupported =
        |msg: &str| EngineError::UnsupportedFeature(format!("minimaxm31_sakura: {msg}"));
    reject_standard_offload_flags("minimaxm31_sakura", options, false)?;
    if options.host_expert_cache_mib.is_some() {
        return Err(unsupported(
            "--host-expert-cache-mib is only supported by the mimo2, deepseek_v41 and glm5-next GPU backends",
        ));
    }
    if options.mimo2_prefill_chunk.is_some() {
        return Err(unsupported(
            "GPU prefill chunk option is only supported by the mimo2 backend",
        ));
    }
    if let GpuLayers::Fixed(n) = options.gpu_layers {
        if n > 0 {
            return Err(unsupported(
                "partial GPU layer offload is not implemented; omit --gpu-layers to keep all dense weights on the GPU or pass --gpu-layers 0 for the CPU",
            ));
        }
        if options.device == Device::Gpu {
            return Err(unsupported("--device gpu conflicts with --gpu-layers 0"));
        }
    }
    if options.gpu_layers == GpuLayers::Auto {
        return Err(unsupported(
            "GPU layer planning is not implemented; omit --gpu-layers or pass --gpu-layers 0",
        ));
    }
    if options.speculative == SpeculativeMode::Mtp {
        return Err(unsupported(
            "the model's own draft blocks are not executed; use --speculative prompt or off",
        ));
    }
    if options.prompt_cache_dir.is_some() {
        return Err(unsupported(
            "persistent prompt-cache snapshots are not implemented; omit --prompt-cache-dir",
        ));
    }
    if options.kv_page_dir.is_some()
        || options.kv_pool_mib.is_some()
        || options.kv_page_kib.is_some()
    {
        return Err(unsupported(
            "paged KV cache is not implemented; omit --kv-page-dir",
        ));
    }
    if options.kv_type != KvCacheType::F16 {
        return Err(unsupported(
            "minimaxm3 uses an f16 K/V cache with f32 indexer keys; the int8 KV option is not implemented",
        ));
    }
    if options.moe_expert_format != MoeExpertFormat::Auto
        || options.moe_fast_path != MoeFastPath::Auto
    {
        return Err(unsupported(
            "GPU MoE expert format/fast-path options are not supported on the CPU backend",
        ));
    }
    if let Some(mib) = options.moe_expert_cache_mib {
        if mib > MAX_EXPERT_CACHE_MIB {
            return Err(unsupported(&format!(
                "expert cache budget {mib} MiB exceeds the supported maximum {MAX_EXPERT_CACHE_MIB} MiB"
            )));
        }
    }
    if options.vram_budget_mib.is_some() || !options.gpu_weights.allows_stored() {
        return Err(unsupported(
            "GPU memory/weight options are not supported on the CPU backend",
        ));
    }
    Ok(())
}

fn mimo2_cpu_runners(
    gguf: &Arc<GgufFile>,
    cfg: &Mimo2Config,
    capacity: usize,
    slots: usize,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<Vec<RunnerBackend>, EngineError> {
    let per_slot = u64::try_from(crate::mimo2::state::state_bytes_for(cfg, capacity))
        .map_err(|_| EngineError::Inference("mimo2 state size overflow".into()))?;
    check_host_state(
        memory,
        low_memory,
        per_slot,
        slots,
        &format!("mimo2 CPU state for {slots} slot(s) at {capacity} tokens"),
    )?;
    let mut runners = Vec::with_capacity(slots);
    for _ in 0..slots {
        runners.push(RunnerBackend::Mimo2(Box::new(Mimo2Runner::new(
            Arc::clone(gguf),
            cfg.clone(),
            capacity,
        )?)));
    }
    Ok(runners)
}

#[allow(clippy::too_many_arguments)]
fn mimo2_backends(
    gguf: &Arc<GgufFile>,
    capacity: usize,
    slots: usize,
    device: Device,
    gpu_layers: GpuLayers,
    vram_budget_mib: Option<u64>,
    moe_expert_cache_mib: Option<u64>,
    host_expert_cache_mib: Option<u64>,
    mimo2_prefill_chunk: Option<usize>,
    moe_expert_format: MoeExpertFormat,
    moe_fast_path: MoeFastPath,
    options: &EngineOptions,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let cfg = Mimo2Config::from_gguf(gguf)?;
    let cpu_path = device == Device::Cpu || gpu_layers == GpuLayers::Fixed(0);
    if cpu_path {
        let runners = mimo2_cpu_runners(gguf, &cfg, capacity, slots, memory, low_memory)?;
        return Ok((runners, "cpu (mimo2)".to_string()));
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (
            vram_budget_mib,
            moe_expert_cache_mib,
            host_expert_cache_mib,
            mimo2_prefill_chunk,
            moe_expert_format,
            moe_fast_path,
            gpu_layers,
            memory,
            low_memory,
        );
        if device == Device::Gpu {
            return Err(EngineError::Inference(
                "GPU backend requested but support is not compiled in (build loki-engine with the `gpu` feature)".to_string(),
            ));
        }
        validate_mimo2_auto_cpu_fallback(options)?;
        let runners = mimo2_cpu_runners(gguf, &cfg, capacity, slots, memory, low_memory)?;
        Ok((runners, "cpu (mimo2)".to_string()))
    }
    #[cfg(feature = "gpu")]
    {
        let budget_mib = vram_budget_mib.unwrap_or_else(|| {
            default_vram_budget_mib_for(memory, DEFAULT_VRAM_BUDGET_MIB, low_memory)
        });
        // Probe adapter limits up front. Falling back to the CPU backend is
        // reserved for genuine adapter unavailability; option/budget/init
        // errors below surface clearly to the caller instead of silently
        // running CPU.
        let kv_buffer_limit = match mimo2_gpu_storage_limit() {
            Ok(limit) => limit,
            Err(e) => {
                if device == Device::Gpu {
                    return Err(EngineError::Inference(format!(
                        "GPU backend requested but failed to initialize: {e}"
                    )));
                }
                validate_mimo2_auto_cpu_fallback(options)?;
                let runners = mimo2_cpu_runners(gguf, &cfg, capacity, slots, memory, low_memory)?;
                return Ok((runners, "cpu (mimo2)".to_string()));
            }
        };
        let resolved = match gpu_layers {
            GpuLayers::All => cfg.text_layers,
            GpuLayers::Fixed(n) => {
                if n == 0 || n > cfg.text_layers {
                    return Err(EngineError::Inference(format!(
                        "mimo2 GPU layer count {n} is outside 1..={}",
                        cfg.text_layers
                    )));
                }
                n
            }
            GpuLayers::Auto => {
                let explicit_cache_bytes = match moe_expert_cache_mib {
                    Some(mib) => Some(mib.checked_mul(MIB).ok_or_else(|| {
                        EngineError::Inference("mimo2: expert cache budget overflow".into())
                    })?),
                    None => None,
                };
                match mimo2_gpu_plan_layers(
                    gguf.as_ref(),
                    &cfg,
                    capacity,
                    slots,
                    budget_mib,
                    explicit_cache_bytes,
                    kv_buffer_limit,
                ) {
                    Ok(0) => {
                        if device == Device::Gpu {
                            return Err(EngineError::Inference(format!(
                                "mimo2 auto GPU layer planner selected 0 layers within {} MiB budget; use --device cpu or raise --vram-budget-mib",
                                budget_mib
                            )));
                        }
                        validate_mimo2_auto_cpu_fallback(options)?;
                        let runners =
                            mimo2_cpu_runners(gguf, &cfg, capacity, slots, memory, low_memory)?;
                        return Ok((
                            runners,
                            format!(
                                "cpu (mimo2 auto: 0/{} GPU layers fit within {} MiB budget)",
                                cfg.text_layers, budget_mib
                            ),
                        ));
                    }
                    Ok(n) => n,
                    Err(e) => return Err(e),
                }
            }
        };
        if resolved == 0 {
            validate_mimo2_auto_cpu_fallback(options)?;
            let runners = mimo2_cpu_runners(gguf, &cfg, capacity, slots, memory, low_memory)?;
            return Ok((runners, "cpu (mimo2)".to_string()));
        }
        if resolved < cfg.text_layers {
            let per_slot = u64::try_from(crate::mimo2::state::state_bytes_from_layer(
                &cfg, capacity, resolved,
            ))
            .map_err(|_| EngineError::Inference("mimo2 CPU-tail state size overflow".into()))?;
            check_host_state(
                memory,
                low_memory,
                per_slot,
                slots,
                &format!(
                    "mimo2 CPU-tail state ({} layers) for {slots} slot(s) at {capacity} tokens",
                    cfg.text_layers - resolved
                ),
            )?;
        }
        let _ = moe_expert_format;
        let cpu_kv_bytes = if resolved < cfg.text_layers {
            crate::mimo2::state::state_bytes_from_layer(&cfg, capacity, resolved)
        } else {
            0
        };
        let prefill_chunk = mimo2_prefill_chunk.unwrap_or(if low_memory {
            crate::mimo2::LOW_MEMORY_PREFILL_CHUNK
        } else {
            crate::mimo2::DEFAULT_MIMO2_PREFILL_CHUNK
        });
        let shared = mimo2_gpu_create_shared(
            Arc::clone(gguf),
            cfg.clone(),
            capacity,
            slots,
            resolved,
            budget_mib,
            moe_expert_cache_mib,
            moe_fast_path,
            cpu_kv_bytes,
            host_expert_cache_mib,
            prefill_chunk,
            low_memory,
        )
        .map_err(|e| {
            EngineError::Inference(format!("mimo2 GPU backend failed to initialize: {e}"))
        })?;
        let label = mimo2_gpu_shared_label(&shared);
        let mut runners = Vec::with_capacity(slots);
        if resolved == cfg.text_layers {
            for _ in 0..slots {
                let gpu = mimo2_gpu_shared_create_runner(&shared)?;
                runners.push(RunnerBackend::Mimo2Gpu(Box::new(gpu)));
            }
        } else {
            for _ in 0..slots {
                let gpu = mimo2_gpu_shared_create_runner(&shared)?;
                let cpu = Mimo2Runner::new(Arc::clone(gguf), cfg.clone(), capacity)?;
                runners.push(RunnerBackend::Mimo2Hybrid(Box::new(
                    Mimo2HybridRunner::from_parts(gpu, cpu, resolved, capacity),
                )));
            }
        }
        Ok((runners, label))
    }
}

/// Validate engine options for the `mimo2` backend.
///
/// The CPU path (`--device cpu` or `--gpu-layers 0`) keeps rejecting all GPU
/// and expert-cache options. GPU/hybrid options accept `--device gpu|auto`,
/// `--gpu-layers all|auto|N|0`, `--vram-budget-mib`, raw/Auto expert format,
/// the VRAM expert-cache budget and `--moe-fast-path auto|off` (Off disables
/// host read-ahead staging). Deferred features (speculative/MTP, paged KV,
/// persistent snapshots, int8/f32 KV selection and packed GPU weight formats)
/// are still rejected explicitly.
///
/// Public so tooling and header-only real-checkpoint tests can verify option
/// validation without materializing tensor payloads.
pub fn validate_mimo2_options(options: &EngineOptions) -> Result<(), EngineError> {
    let unsupported = |msg: &str| EngineError::UnsupportedFeature(format!("mimo2: {msg}"));
    reject_standard_offload_flags("mimo2", options, false)?;
    if options.speculative == SpeculativeMode::Mtp {
        return Err(unsupported(
            "the model's own draft blocks are not executed; use --speculative prompt or off",
        ));
    }
    if options.prompt_cache_dir.is_some() {
        return Err(unsupported(
            "persistent prompt-cache snapshots are not implemented; omit --prompt-cache-dir",
        ));
    }
    if options.kv_page_dir.is_some()
        || options.kv_pool_mib.is_some()
        || options.kv_page_kib.is_some()
    {
        return Err(unsupported(
            "paged KV cache is not implemented; omit --kv-page-dir",
        ));
    }
    if options.kv_type != KvCacheType::F16 {
        return Err(unsupported(
            "mimo2 uses an f32 KV cache; the int8 KV option is not implemented",
        ));
    }
    if !options.gpu_weights.allows_stored() {
        return Err(unsupported(
            "GPU memory/weight formats other than the default raw GGUF storage (f16) are not supported",
        ));
    }
    if let GpuLayers::Fixed(n) = options.gpu_layers {
        if n > MIMO2_TEXT_LAYERS {
            return Err(unsupported(&format!(
                "--gpu-layers {n} exceeds mimo2 text layers ({MIMO2_TEXT_LAYERS})"
            )));
        }
    }
    let gpu_enabled = options.device != Device::Cpu && options.gpu_layers != GpuLayers::Fixed(0);
    if !gpu_enabled {
        if let GpuLayers::Fixed(n) = options.gpu_layers {
            if n > 0 {
                return Err(unsupported(
                    "hybrid/GPU layer offload is not implemented on the CPU backend; use --device auto|gpu or omit --gpu-layers",
                ));
            }
        }
        if options.gpu_layers == GpuLayers::Auto {
            return Err(unsupported(
                "GPU layer planning is not implemented on the CPU backend; use --device auto|gpu",
            ));
        }
        if options.vram_budget_mib.is_some() {
            return Err(unsupported(
                "GPU memory/weight options are not supported on the CPU backend",
            ));
        }
        if options.moe_expert_cache_mib.is_some()
            || options.host_expert_cache_mib.is_some()
            || options.moe_expert_format != MoeExpertFormat::Auto
            || options.moe_fast_path != MoeFastPath::Auto
        {
            return Err(unsupported(
                "MoE expert cache options are not supported on the CPU backend",
            ));
        }
        if options.mimo2_prefill_chunk.is_some() {
            return Err(unsupported(
                "GPU prefill chunk option is not supported on the CPU backend",
            ));
        }
        return Ok(());
    }
    if let Some(mib) = options.vram_budget_mib {
        crate::planner::budget_bytes_from_mib(mib)?;
    }
    if let Some(mib) = options.moe_expert_cache_mib {
        if mib > MAX_EXPERT_CACHE_MIB {
            return Err(unsupported(&format!(
                "expert cache budget {mib} MiB exceeds the supported maximum {MAX_EXPERT_CACHE_MIB} MiB"
            )));
        }
    }
    if let Some(mib) = options.host_expert_cache_mib {
        if mib > MAX_HOST_EXPERT_CACHE_MIB {
            return Err(unsupported(&format!(
                "host expert cache budget {mib} MiB exceeds the supported maximum {MAX_HOST_EXPERT_CACHE_MIB} MiB"
            )));
        }
    }
    if let Some(chunk) = options.mimo2_prefill_chunk {
        if chunk == 0 || chunk > MAX_MIMO2_PREFILL_CHUNK {
            return Err(unsupported(&format!(
                "prefill chunk {chunk} is outside 1..={MAX_MIMO2_PREFILL_CHUNK}"
            )));
        }
    }
    match options.moe_expert_format {
        MoeExpertFormat::Auto | MoeExpertFormat::Raw => {}
        other => {
            return Err(unsupported(&format!(
                "MoE expert cache format {} is not supported by the GPU/hybrid backend; raw GGUF expert storage is used (auto|raw)",
                other
            )));
        }
    }
    Ok(())
}

/// Validate the CPU-cloned options used when `--device auto` falls back to
/// the CPU runner because no GPU adapter/plan is available (explicit
/// GPU-only budget/cache/format flags must be rejected rather than silently
/// ignored).
fn validate_mimo2_auto_cpu_fallback(options: &EngineOptions) -> Result<(), EngineError> {
    let mut cpu = options.clone();
    cpu.device = Device::Cpu;
    cpu.gpu_layers = GpuLayers::Fixed(0);
    validate_mimo2_options(&cpu)
}

fn glm5_next_cpu_runners(
    gguf: &Arc<GgufFile>,
    cfg: &Glm5NextConfig,
    capacity: usize,
    slots: usize,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<Vec<RunnerBackend>, EngineError> {
    let per_slot = u64::try_from(crate::glm5_next::state::SlotState::state_bytes_at(
        cfg, capacity,
    ))
    .map_err(|_| EngineError::Inference("glm5-next state size overflow".into()))?;
    check_host_state(
        memory,
        low_memory,
        per_slot,
        slots,
        &format!("glm5-next CPU state for {slots} slot(s) at {capacity} tokens"),
    )?;
    let mut runners = Vec::with_capacity(slots);
    for _ in 0..slots {
        runners.push(RunnerBackend::Glm5Next(Box::new(Glm5NextRunner::new(
            Arc::clone(gguf),
            cfg.clone(),
            capacity,
        )?)));
    }
    Ok(runners)
}

#[allow(clippy::too_many_arguments)]
fn glm5_next_backends(
    gguf: &Arc<GgufFile>,
    cfg: &Glm5NextConfig,
    capacity: usize,
    slots: usize,
    device: Device,
    gpu_layers: GpuLayers,
    vram_budget_mib: Option<u64>,
    moe_expert_cache_mib: Option<u64>,
    host_expert_cache_mib: Option<u64>,
    moe_fast_path: MoeFastPath,
    options: &EngineOptions,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let cpu_path = device == Device::Cpu || gpu_layers == GpuLayers::Fixed(0);
    if cpu_path {
        let runners = glm5_next_cpu_runners(gguf, cfg, capacity, slots, memory, low_memory)?;
        return Ok((runners, "cpu (glm5-next)".to_string()));
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (
            vram_budget_mib,
            moe_expert_cache_mib,
            host_expert_cache_mib,
            moe_fast_path,
            gpu_layers,
            memory,
            low_memory,
        );
        if device == Device::Gpu {
            return Err(EngineError::Inference(
                "GPU backend requested but support is not compiled in (build loki-engine with the `gpu` feature)".to_string(),
            ));
        }
        validate_glm5_next_auto_cpu_fallback(options)?;
        let runners = glm5_next_cpu_runners(gguf, cfg, capacity, slots, memory, low_memory)?;
        Ok((runners, "cpu (glm5-next)".to_string()))
    }
    #[cfg(feature = "gpu")]
    {
        let budget_mib = vram_budget_mib.unwrap_or_else(|| {
            default_vram_budget_mib_for(memory, DEFAULT_GLM5_VRAM_BUDGET_MIB, low_memory)
        });
        if let Err(e) = glm5_gpu_storage_limit() {
            if device == Device::Gpu {
                return Err(EngineError::Inference(format!(
                    "GPU backend requested but failed to initialize: {e}"
                )));
            }
            validate_glm5_next_auto_cpu_fallback(options)?;
            let runners = glm5_next_cpu_runners(gguf, cfg, capacity, slots, memory, low_memory)?;
            return Ok((
                runners,
                format!("cpu (glm5-next; auto: GPU unavailable: {e})"),
            ));
        }
        let resolved = match gpu_layers {
            GpuLayers::All => cfg.text_layers,
            GpuLayers::Fixed(n) => {
                if n == 0 || n > cfg.text_layers {
                    return Err(EngineError::Inference(format!(
                        "glm5-next GPU layer count {n} is outside 1..={}",
                        cfg.text_layers
                    )));
                }
                n
            }
            GpuLayers::Auto => {
                match glm5_gpu_plan_layers(
                    gguf.as_ref(),
                    cfg,
                    capacity,
                    slots,
                    budget_mib,
                    moe_expert_cache_mib,
                ) {
                    Ok(0) => {
                        if device == Device::Gpu {
                            return Err(EngineError::Inference(format!(
                                "glm5-next auto GPU layer planner selected 0 layers within {} MiB budget; use --device cpu or raise --vram-budget-mib",
                                budget_mib
                            )));
                        }
                        validate_glm5_next_auto_cpu_fallback(options)?;
                        let runners =
                            glm5_next_cpu_runners(gguf, cfg, capacity, slots, memory, low_memory)?;
                        return Ok((
                            runners,
                            format!(
                                "cpu (glm5-next auto: 0/{} GPU layers fit within {} MiB budget)",
                                cfg.text_layers, budget_mib
                            ),
                        ));
                    }
                    Ok(n) => n,
                    Err(e) => return Err(e),
                }
            }
        };
        if resolved == 0 {
            let runners = glm5_next_cpu_runners(gguf, cfg, capacity, slots, memory, low_memory)?;
            return Ok((runners, "cpu (glm5-next)".to_string()));
        }
        if resolved < cfg.text_layers {
            let per_slot = u64::try_from(crate::glm5_next::state::SlotState::byte_size_range(
                cfg,
                capacity,
                resolved,
                cfg.text_layers,
            ))
            .map_err(|_| EngineError::Inference("glm5-next CPU-tail state size overflow".into()))?;
            check_host_state(
                memory,
                low_memory,
                per_slot,
                slots,
                &format!(
                    "glm5-next CPU-tail state ({} layers) for {slots} slot(s) at {capacity} tokens",
                    cfg.text_layers - resolved
                ),
            )?;
        }
        let options = Glm5NextGpuOptions {
            vram_budget_mib: vram_budget_mib.or_else(|| low_memory.then_some(budget_mib)),
            expert_cache_mib: moe_expert_cache_mib,
            host_expert_cache_mib,
            prefetch: moe_fast_path == MoeFastPath::Auto,
            low_memory,
        };
        let shared = Glm5NextGpuShared::new(
            Arc::clone(gguf),
            cfg.clone(),
            capacity,
            slots,
            resolved,
            options,
        )?;
        let label = glm5_gpu_shared_label(shared.layout());
        let mut runners = Vec::with_capacity(slots);
        if resolved == cfg.text_layers {
            for _ in 0..slots {
                let gpu = Glm5NextGpuRunner::from_shared(Arc::clone(&shared), capacity)?;
                runners.push(RunnerBackend::Glm5NextGpu(Box::new(gpu)));
            }
        } else {
            for _ in 0..slots {
                let hybrid = Glm5NextHybridRunner::new(Arc::clone(&shared), capacity)?;
                runners.push(RunnerBackend::Glm5NextHybrid(Box::new(hybrid)));
            }
        }
        Ok((runners, label))
    }
}

/// Validate the CPU-cloned options used when `--device auto` falls back to
/// the CPU runner because no GPU adapter is available (explicit GPU-only
/// budget/cache/format flags must be rejected rather than silently ignored).
fn validate_glm5_next_auto_cpu_fallback(options: &EngineOptions) -> Result<(), EngineError> {
    let mut cpu = options.clone();
    cpu.device = Device::Cpu;
    cpu.gpu_layers = GpuLayers::Fixed(0);
    validate_glm5_next_options(&cpu)
}

/// Reject standard full-stack offload flags on dedicated architectures.
/// `glm5-next` accepts `--moe-host-cache-mib` as its GPU host-cache alias;
/// every other dedicated backend rejects it with the rest of the generic
/// offload flags.
fn reject_standard_offload_flags(
    arch: &str,
    options: &EngineOptions,
    allow_moe_host_alias: bool,
) -> Result<(), EngineError> {
    if options.offload_mode != OffloadMode::Auto
        || options.ram_budget_mib.is_some()
        || options.moe_expert_dir.is_some()
        || options.prefetch_slots != 0
        || (!allow_moe_host_alias && options.moe_host_cache_mib.is_some())
    {
        return Err(EngineError::UnsupportedFeature(format!(
            "{arch}: fullstack offload flags (--offload-mode/--ram-budget-mib/--moe-host-cache-mib/--moe-expert-dir/--prefetch-slots) are implemented for standard llama/qwen2/qwen3/qwen3moe/mixtral models only; this architecture has dedicated backend options"
        )));
    }
    Ok(())
}

/// Validate engine options for the `glm5-next` backend.
///
/// The CPU path (`--device cpu` or `--gpu-layers 0`) keeps rejecting all GPU
/// and expert-cache options. The wgpu GPU/hybrid path accepts
/// `--device gpu|auto`, `--gpu-layers all|auto|N|0` (N = GPU prefix
/// `0..=45`), `--vram-budget-mib`, `--moe-expert-cache-mib`,
/// `--host-expert-cache-mib` (or its `--moe-host-cache-mib` alias),
/// raw/Auto expert format and `--moe-fast-path auto|off`. Deferred features
/// (speculative/MTP, paged KV, persistent snapshots, int8/f32 KV selection,
/// packed GPU weight formats, GPU+disk expert packs) are rejected explicitly.
///
/// Public so tooling and header-only real-checkpoint tests can verify option
/// validation without materializing tensor payloads.
pub fn validate_glm5_next_options(options: &EngineOptions) -> Result<(), EngineError> {
    let unsupported = |msg: &str| EngineError::UnsupportedFeature(format!("glm5-next: {msg}"));
    reject_standard_offload_flags("glm5-next", options, true)?;
    if options.speculative == SpeculativeMode::Mtp {
        return Err(unsupported(
            "the model's own draft blocks are not executed; use --speculative prompt or off",
        ));
    }
    if options.prompt_cache_dir.is_some() {
        return Err(unsupported(
            "persistent prompt-cache snapshots are not implemented; omit --prompt-cache-dir",
        ));
    }
    if options.kv_page_dir.is_some()
        || options.kv_pool_mib.is_some()
        || options.kv_page_kib.is_some()
    {
        return Err(unsupported(
            "paged KV cache is not implemented; omit --kv-page-dir",
        ));
    }
    if options.kv_type != KvCacheType::F16 {
        return Err(unsupported(
            "glm5-next uses an f32 latent/recurrent cache; the int8 KV option is not implemented",
        ));
    }
    if !options.gpu_weights.allows_stored() {
        return Err(unsupported(
            "GPU memory/weight formats other than the default raw GGUF storage (f16) are not supported",
        ));
    }
    if options.mimo2_prefill_chunk.is_some() {
        return Err(unsupported(
            "GPU prefill chunk option is only supported by the mimo2 backend",
        ));
    }
    if let GpuLayers::Fixed(n) = options.gpu_layers {
        if n > GLM5_TEXT_LAYERS {
            return Err(unsupported(&format!(
                "--gpu-layers {n} exceeds glm5-next text layers ({GLM5_TEXT_LAYERS})"
            )));
        }
    }
    let gpu_enabled = options.device != Device::Cpu && options.gpu_layers != GpuLayers::Fixed(0);
    if !gpu_enabled {
        if let GpuLayers::Fixed(n) = options.gpu_layers {
            if n > 0 {
                return Err(unsupported(
                    "hybrid/GPU layer offload is not implemented on the CPU backend; use --device auto|gpu or omit --gpu-layers",
                ));
            }
        }
        if options.gpu_layers == GpuLayers::Auto {
            return Err(unsupported(
                "GPU layer planning is not implemented on the CPU backend; use --device auto|gpu",
            ));
        }
        if options.vram_budget_mib.is_some() {
            return Err(unsupported(
                "GPU memory/weight options are not supported on the CPU backend",
            ));
        }
        if options.moe_expert_cache_mib.is_some()
            || options.host_expert_cache_mib.is_some()
            || options.moe_host_cache_mib.is_some()
            || options.moe_expert_format != MoeExpertFormat::Auto
            || options.moe_fast_path != MoeFastPath::Auto
        {
            return Err(unsupported(
                "MoE expert cache options are not supported on the CPU backend",
            ));
        }
        return Ok(());
    }
    if let Some(mib) = options.vram_budget_mib {
        crate::planner::budget_bytes_from_mib(mib)?;
    }
    if let Some(mib) = options.moe_expert_cache_mib {
        if mib > MAX_GLM5_EXPERT_CACHE_MIB {
            return Err(unsupported(&format!(
                "expert cache budget {mib} MiB exceeds the supported maximum {MAX_GLM5_EXPERT_CACHE_MIB} MiB"
            )));
        }
    }
    for mib in [options.host_expert_cache_mib, options.moe_host_cache_mib]
        .into_iter()
        .flatten()
    {
        if mib > MAX_HOST_EXPERT_CACHE_MIB {
            return Err(unsupported(&format!(
                "host expert cache budget {mib} MiB exceeds the supported maximum {MAX_HOST_EXPERT_CACHE_MIB} MiB"
            )));
        }
    }
    if let (Some(a), Some(b)) = (options.host_expert_cache_mib, options.moe_host_cache_mib) {
        if a != b {
            return Err(unsupported(
                "--host-expert-cache-mib and --moe-host-cache-mib disagree; pass only one host expert cache budget for glm5-next",
            ));
        }
    }
    match options.moe_expert_format {
        MoeExpertFormat::Auto | MoeExpertFormat::Raw => {}
        other => {
            return Err(unsupported(&format!(
                "MoE expert cache format {} is not supported by the GPU/hybrid backend; raw GGUF expert storage is used (auto|raw)",
                other
            )));
        }
    }
    Ok(())
}

fn muse_glimmer_cpu_runners(
    gguf: Arc<GgufFile>,
    cfg: &MuseGlimmerConfig,
    capacity: usize,
    slots: usize,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<Vec<RunnerBackend>, EngineError> {
    let per_slot = u64::try_from(crate::muse_glimmer::state::SlotState::byte_size(
        cfg, capacity,
    ))
    .map_err(|_| EngineError::Inference("muse-glimmer state size overflow".into()))?;
    check_host_state(
        memory,
        low_memory,
        per_slot,
        slots,
        &format!("muse-glimmer CPU state for {slots} slot(s) at {capacity} tokens"),
    )?;
    let mut runners = Vec::with_capacity(slots);
    for _ in 0..slots {
        runners.push(RunnerBackend::MuseGlimmer(Box::new(
            MuseGlimmerRunner::new(Arc::clone(&gguf), cfg.clone(), capacity)?,
        )));
    }
    Ok(runners)
}

#[allow(clippy::too_many_arguments)]
fn muse_glimmer_backends(
    gguf: &Arc<GgufFile>,
    capacity: usize,
    slots: usize,
    device: Device,
    gpu_layers: GpuLayers,
    vram_budget_mib: Option<u64>,
    options: &EngineOptions,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let cfg = MuseGlimmerConfig::from_gguf(gguf)?;
    let cpu_path = device == Device::Cpu || gpu_layers == GpuLayers::Fixed(0);
    if cpu_path {
        let runners =
            muse_glimmer_cpu_runners(Arc::clone(gguf), &cfg, capacity, slots, memory, low_memory)?;
        return Ok((runners, "cpu (muse-glimmer)".to_string()));
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (device, gpu_layers, vram_budget_mib, memory, low_memory);
        if device == Device::Gpu {
            return Err(EngineError::Inference(
                "muse-glimmer GPU runner requested but GPU support is not compiled in (build loki-engine with the `gpu` feature); use --device cpu".to_string(),
            ));
        }
        validate_muse_auto_cpu_fallback(options)?;
        let runners =
            muse_glimmer_cpu_runners(Arc::clone(gguf), &cfg, capacity, slots, memory, low_memory)?;
        return Ok((
            runners,
            "cpu (muse-glimmer; auto: GPU support is not compiled in)".to_string(),
        ));
    }
    #[cfg(feature = "gpu")]
    {
        let budget_mib = vram_budget_mib.unwrap_or_else(|| {
            default_vram_budget_mib_for(memory, DEFAULT_MUSE_VRAM_BUDGET_MIB, low_memory)
        });
        crate::planner::budget_bytes_from_mib(budget_mib)?;
        let resolved = match gpu_layers {
            GpuLayers::Fixed(n) => {
                if n == 0 || n > cfg.n_layer {
                    return Err(EngineError::Inference(format!(
                        "muse-glimmer GPU layer count {n} is outside 1..={}",
                        cfg.n_layer
                    )));
                }
                n
            }
            GpuLayers::All | GpuLayers::Auto => {
                if !muse_gpu_available() {
                    if device == Device::Gpu {
                        return Err(EngineError::Inference(
                            "muse-glimmer GPU runner requested but no suitable GPU adapter is available (set LOKI_GPU_ADAPTER or use --device cpu)".into(),
                        ));
                    }
                    validate_muse_auto_cpu_fallback(options)?;
                    let runners = muse_glimmer_cpu_runners(
                        Arc::clone(gguf),
                        &cfg,
                        capacity,
                        slots,
                        memory,
                        low_memory,
                    )?;
                    return Ok((
                        runners,
                        "cpu (muse-glimmer; auto: no GPU adapter available)".to_string(),
                    ));
                }
                let kv_limit = match muse_gpu_storage_limit() {
                    Ok(limit) => limit,
                    Err(error) => {
                        if device == Device::Gpu {
                            return Err(error);
                        }
                        validate_muse_auto_cpu_fallback(options)?;
                        let runners = muse_glimmer_cpu_runners(
                            Arc::clone(gguf),
                            &cfg,
                            capacity,
                            slots,
                            memory,
                            low_memory,
                        )?;
                        return Ok((
                            runners,
                            format!("cpu (muse-glimmer; auto: GPU unavailable: {error})"),
                        ));
                    }
                };
                let planned = muse_gpu_plan_layers(
                    gguf.as_ref(),
                    &cfg,
                    capacity,
                    slots,
                    budget_mib,
                    kv_limit,
                )?;
                if planned == 0 {
                    return Err(EngineError::Inference(format!(
                        "muse-glimmer GPU planner selected 0/{0} layers within the {budget_mib} MiB VRAM budget (after headroom, {slots} slot(s), per-layer KV buffer limit {kv_limit} MiB); lower --ctx-size/--max-slots, use --device cpu or --gpu-layers 0, or raise --vram-budget-mib",
                        cfg.n_layer,
                        kv_limit = kv_limit / MIB
                    )));
                }
                planned
            }
        };
        let auto_layers = matches!(gpu_layers, GpuLayers::All | GpuLayers::Auto);
        let mut attempt_layers = resolved;
        let shared = loop {
            match muse_gpu_create_shared(
                Arc::clone(gguf),
                cfg.clone(),
                capacity,
                slots,
                attempt_layers,
                budget_mib,
            ) {
                Ok(shared) => break shared,
                Err(error)
                    if device == Device::Auto
                        && auto_layers
                        && vram_budget_mib.is_none()
                        && muse_gpu_is_oom(&error)
                        && muse_gpu_reduced_prefix(attempt_layers).is_some() =>
                {
                    // The default 15,360 MiB budget assumes a 16 GB card; on a
                    // smaller adapter the automatic plan can exceed what the
                    // driver/user can allocate. Drop the failed shared context
                    // (already released) and retry with a halved GPU prefix.
                    attempt_layers = muse_gpu_reduced_prefix(attempt_layers).unwrap_or(1);
                }
                Err(error) if device == Device::Auto => {
                    let text = error.to_string();
                    if text.contains("no suitable GPU adapter")
                        || text.contains("request_device failed")
                    {
                        validate_muse_auto_cpu_fallback(options)?;
                        let runners = muse_glimmer_cpu_runners(
                            Arc::clone(gguf),
                            &cfg,
                            capacity,
                            slots,
                            memory,
                            low_memory,
                        )?;
                        return Ok((
                            runners,
                            format!("cpu (muse-glimmer; auto: GPU unavailable: {error})"),
                        ));
                    }
                    return Err(error);
                }
                Err(error) => return Err(error),
            }
        };
        let label = muse_gpu_shared_label(&shared);
        let full = muse_gpu_shared_full(&shared);
        if !full {
            let layers = muse_gpu_shared_layers(&shared);
            let per_slot = u64::try_from(crate::muse_glimmer::state::SlotState::byte_size_range(
                &cfg,
                capacity,
                layers,
                cfg.n_layer,
            ))
            .map_err(|_| EngineError::Inference("muse-glimmer CPU-tail state overflow".into()))?;
            check_host_state(
                memory,
                low_memory,
                per_slot,
                slots,
                &format!(
                    "muse-glimmer CPU-tail state ({} layers) for {slots} slot(s) at {capacity} tokens",
                    cfg.n_layer.saturating_sub(layers)
                ),
            )?;
        }
        let mut runners = Vec::with_capacity(slots);
        if full {
            for _ in 0..slots {
                let gpu = muse_gpu_shared_create_runner(&shared)?;
                runners.push(RunnerBackend::MuseGlimmerGpu(Box::new(gpu)));
            }
        } else {
            let layers = muse_gpu_shared_layers(&shared);
            for _ in 0..slots {
                let gpu = muse_gpu_shared_create_runner(&shared)?;
                let cpu =
                    MuseGlimmerRunner::new_range(Arc::clone(gguf), cfg.clone(), capacity, layers)?;
                runners.push(RunnerBackend::MuseGlimmerHybrid(Box::new(
                    MuseGlimmerHybridRunner::from_parts(gpu, cpu, capacity),
                )));
            }
        }
        Ok((runners, label))
    }
}

/// Reject options whose backend paths are not implemented for `muse-glimmer`.
///
/// GPU/hybrid execution accepts `--device gpu|auto`, `--gpu-layers
/// all|auto|N` (prefix hybrid for `1 <= N < n_layer`, full GPU for `N >=
/// n_layer`; `all`/omitted/`auto` all use the VRAM planner) and
/// `--vram-budget-mib`. The CPU path (`--device cpu` or `--gpu-layers 0`)
/// accepts the default-compatible `--gpu-layers all` no-op but rejects
/// `Fixed(N > 0)`, `Auto` and `--vram-budget-mib`. Paged KV, persistent
/// prompt caches, speculative decoding, int8 KV, MoE expert-cache flags and
/// non-default GPU weight formats stay rejected on both paths.
pub fn validate_muse_options(options: &EngineOptions) -> Result<(), EngineError> {
    let unsupported = |msg: &str| EngineError::UnsupportedFeature(format!("muse-glimmer: {msg}"));
    reject_standard_offload_flags("muse-glimmer", options, false)?;
    if options.host_expert_cache_mib.is_some() {
        return Err(unsupported(
            "--host-expert-cache-mib is only supported by the mimo2, deepseek_v41 and glm5-next GPU backends",
        ));
    }
    if options.mimo2_prefill_chunk.is_some() {
        return Err(unsupported(
            "GPU prefill chunk option is only supported by the mimo2 backend",
        ));
    }
    if options.speculative == SpeculativeMode::Mtp {
        return Err(unsupported(
            "the model's own draft blocks are not executed; use --speculative prompt or off",
        ));
    }
    if options.prompt_cache_dir.is_some() {
        return Err(unsupported(
            "persistent prompt-cache snapshots are not implemented; omit --prompt-cache-dir",
        ));
    }
    if options.kv_page_dir.is_some()
        || options.kv_pool_mib.is_some()
        || options.kv_page_kib.is_some()
    {
        return Err(unsupported(
            "paged KV cache is not implemented; omit --kv-page-dir",
        ));
    }
    if options.kv_type != KvCacheType::F16 {
        return Err(unsupported(
            "muse-glimmer uses an f32 KV cache; the int8 KV option is not implemented",
        ));
    }
    if options.moe_expert_cache_mib.is_some()
        || options.moe_expert_format != MoeExpertFormat::Auto
        || options.moe_fast_path != MoeFastPath::Auto
    {
        return Err(unsupported(
            "MoE expert cache options are not supported by the dense muse-glimmer backend",
        ));
    }
    if !options.gpu_weights.allows_stored() {
        return Err(unsupported(
            "GPU weight-format selection is not supported; muse-glimmer executes the stored F32/IQ4_XS/Q5_K/Q6_K weights directly",
        ));
    }
    let gpu_enabled = options.device != Device::Cpu && options.gpu_layers != GpuLayers::Fixed(0);
    if gpu_enabled {
        if let Some(mib) = options.vram_budget_mib {
            crate::planner::budget_bytes_from_mib(mib)?;
        }
        if let GpuLayers::Fixed(n) = options.gpu_layers {
            if n > 0 && n > crate::muse_glimmer::config::MAX_LAYERS {
                return Err(unsupported(&format!(
                    "--gpu-layers {n} exceeds the supported layer count"
                )));
            }
        }
        return Ok(());
    }
    if let GpuLayers::Fixed(n) = options.gpu_layers {
        if n > 0 {
            return Err(unsupported(
                "hybrid/GPU layer offload is not implemented on the CPU backend; use --device auto|gpu or omit --gpu-layers",
            ));
        }
    }
    if options.gpu_layers == GpuLayers::Auto {
        return Err(unsupported(
            "GPU layer planning is not implemented on the CPU backend; use --device auto|gpu",
        ));
    }
    if options.vram_budget_mib.is_some() {
        return Err(unsupported(
            "GPU memory options are not supported on the CPU backend",
        ));
    }
    Ok(())
}

/// Validate the CPU-cloned options used when `--device auto` falls back to
/// the CPU runner because no GPU adapter is available (explicit GPU-only
/// flags must be rejected rather than silently ignored).
fn validate_muse_auto_cpu_fallback(options: &EngineOptions) -> Result<(), EngineError> {
    let mut cpu = options.clone();
    cpu.device = Device::Cpu;
    cpu.gpu_layers = GpuLayers::Fixed(0);
    validate_muse_options(&cpu)
}

/// Validate options for the `qwen4exp` architecture.
///
/// GPU/hybrid execution (`--device gpu|auto` with `--gpu-layers all|auto` or
/// `N >= n_layer`, or the default `Auto`/`All`) accepts `--vram-budget-mib`
/// and `--moe-expert-cache-mib`. The pure CPU path keeps rejecting those
/// GPU-only options and speculative decoding, and paged KV, snapshots, int8 KV,
/// GPU weight-format selection and MoE expert format/fast-path flags stay
/// rejected on both paths.
pub fn validate_qwen4exp_options(options: &EngineOptions) -> Result<(), EngineError> {
    let unsupported = |msg: &str| EngineError::UnsupportedFeature(format!("qwen4exp: {msg}"));
    reject_standard_offload_flags("qwen4exp", options, false)?;
    if options.host_expert_cache_mib.is_some() {
        return Err(unsupported(
            "--host-expert-cache-mib is only supported by the mimo2, deepseek_v41 and glm5-next GPU backends",
        ));
    }
    if options.mimo2_prefill_chunk.is_some() {
        return Err(unsupported(
            "GPU prefill chunk option is only supported by the mimo2 backend",
        ));
    }
    let on_cpu = options.device == Device::Cpu || options.gpu_layers == GpuLayers::Fixed(0);
    if on_cpu && options.speculative == SpeculativeMode::Mtp {
        return Err(unsupported(
            "the model's own draft block needs the GPU backend; use --speculative prompt or off",
        ));
    }
    if !on_cpu && (options.speculative == SpeculativeMode::Draft || options.draft_model.is_some()) {
        return Err(unsupported(
            "a separate draft model is only used by the CPU backend; use --speculative mtp or prompt",
        ));
    }
    if options.prompt_cache_dir.is_some() {
        return Err(unsupported(
            "persistent prompt-cache snapshots are not implemented; omit --prompt-cache-dir",
        ));
    }
    if options.kv_page_dir.is_some()
        || options.kv_pool_mib.is_some()
        || options.kv_page_kib.is_some()
    {
        return Err(unsupported(
            "paged KV cache is not implemented; omit --kv-page-dir",
        ));
    }
    if options.kv_type != KvCacheType::F16 {
        return Err(unsupported(
            "qwen4exp uses an f32 KV cache; the int8 KV option is not implemented",
        ));
    }
    if options.moe_expert_format != MoeExpertFormat::Auto
        || options.moe_fast_path != MoeFastPath::Auto
    {
        return Err(unsupported(
            "MoE expert format/fast-path flags are not supported by the qwen4exp raw-expert cache",
        ));
    }
    if !options.gpu_weights.allows_stored() {
        return Err(unsupported(
            "GPU weight-format selection is not supported; qwen4exp executes the stored Q8_0/F32/k-quant weights directly",
        ));
    }
    let gpu_selected = options.device != Device::Cpu && options.gpu_layers != GpuLayers::Fixed(0);
    if gpu_selected {
        if let Some(0) = options.moe_expert_cache_mib {
            return Err(unsupported(
                "a zero expert cache budget cannot execute the routed-expert hybrid; use --device cpu or a positive --moe-expert-cache-mib",
            ));
        }
        if let Some(mib) = options.moe_expert_cache_mib {
            if mib > MAX_QWEN4_EXPERT_CACHE_MIB {
                return Err(unsupported(&format!(
                    "--moe-expert-cache-mib {mib} exceeds the supported maximum {MAX_QWEN4_EXPERT_CACHE_MIB} MiB"
                )));
            }
        }
        if let Some(0) = options.vram_budget_mib {
            return Err(unsupported("--vram-budget-mib must be positive"));
        }
        if let Some(mib) = options.vram_budget_mib {
            crate::planner::budget_bytes_from_mib(mib)?;
        }
        return Ok(());
    }
    if let GpuLayers::Fixed(n) = options.gpu_layers {
        if n > 0 {
            return Err(unsupported(
                "hybrid/GPU layer offload is not implemented on the CPU-only path; omit --gpu-layers or pass --gpu-layers 0, or select --device gpu",
            ));
        }
    }
    if options.gpu_layers == GpuLayers::Auto {
        return Err(unsupported(
            "GPU layer planning is not implemented on the CPU-only path; omit --gpu-layers or pass --gpu-layers 0, or select --device gpu",
        ));
    }
    if options.moe_expert_cache_mib.is_some() {
        return Err(unsupported(
            "MoE expert cache options are not supported on the CPU backend",
        ));
    }
    if options.vram_budget_mib.is_some() {
        return Err(unsupported(
            "GPU memory/weight options are not supported on the CPU backend",
        ));
    }
    Ok(())
}

/// Validate the CPU-cloned options used when `--device auto` falls back to
/// the CPU runner because no GPU adapter is available (explicit GPU-only
/// flags must be rejected rather than silently ignored).
fn validate_qwen4exp_auto_cpu_fallback(options: &EngineOptions) -> Result<(), EngineError> {
    let mut cpu = options.clone();
    cpu.device = Device::Cpu;
    cpu.gpu_layers = GpuLayers::Fixed(0);
    validate_qwen4exp_options(&cpu)
}

/// Reject engine options whose backend paths are not implemented for
/// `deepseek_v41` (speculative/paged/snapshot/int8 options are deferred; the
/// CPU backend rejects GPU-only flags, the wgpu hybrid backend is selected for
/// `--device gpu`/`auto` with `--gpu-layers all|auto` and supports an explicit
/// host-RAM expert cache and VRAM budget).
///
/// Public so tooling and header-only real-checkpoint tests can verify option
/// rejection without materializing tensor payloads.
pub fn validate_deepseek_v41_options(options: &EngineOptions) -> Result<(), EngineError> {
    let unsupported = |msg: &str| EngineError::UnsupportedFeature(format!("deepseek_v41: {msg}"));
    reject_standard_offload_flags("deepseek_v41", options, false)?;
    if options.mimo2_prefill_chunk.is_some() {
        return Err(unsupported(
            "GPU prefill chunk option is only supported by the mimo2 backend",
        ));
    }
    if options.speculative == SpeculativeMode::Mtp {
        return Err(unsupported(
            "the model's own draft blocks are not executed; use --speculative prompt or off",
        ));
    }
    if options.prompt_cache_dir.is_some() {
        return Err(unsupported(
            "persistent prompt-cache snapshots are not implemented; omit --prompt-cache-dir",
        ));
    }
    if options.kv_page_dir.is_some()
        || options.kv_pool_mib.is_some()
        || options.kv_page_kib.is_some()
    {
        return Err(unsupported(
            "paged KV cache is not implemented; omit --kv-page-dir",
        ));
    }
    if options.kv_type != KvCacheType::F16 {
        return Err(unsupported(
            "deepseek_v41 uses an f32 latent KV cache; the int8 KV option is not implemented",
        ));
    }
    let cpu_backend = options.device == Device::Cpu || options.gpu_layers == GpuLayers::Fixed(0);
    if cpu_backend {
        if options.device == Device::Cpu {
            if let GpuLayers::Fixed(n) = options.gpu_layers {
                if n > 0 {
                    return Err(unsupported(
                        "hybrid/GPU layer offload is not implemented for the CPU backend; omit --gpu-layers or pass --gpu-layers 0",
                    ));
                }
            }
            if options.gpu_layers == GpuLayers::Auto {
                return Err(unsupported(
                    "GPU layer planning is not implemented for the CPU backend; omit --gpu-layers or pass --gpu-layers 0",
                ));
            }
        }
        if options.moe_expert_cache_mib.is_some()
            || options.host_expert_cache_mib.is_some()
            || options.moe_expert_format != MoeExpertFormat::Auto
            || options.moe_fast_path != MoeFastPath::Auto
        {
            return Err(unsupported(
                "GPU MoE expert cache options are not supported on the CPU backend",
            ));
        }
        if options.vram_budget_mib.is_some() || !options.gpu_weights.allows_stored() {
            return Err(unsupported(
                "GPU memory/weight options are not supported on the CPU backend",
            ));
        }
        return Ok(());
    }
    // GPU/hybrid path (selected for --device gpu or --device auto when an
    // adapter is available; --gpu-layers 0/--device cpu remain the CPU path).
    if let GpuLayers::Fixed(n) = options.gpu_layers {
        if n > 0 && n < CANONICAL_GEOMETRY_LAYERS {
            return Err(unsupported(&format!(
                "partial layer offload (--gpu-layers {n}) is not implemented; use --gpu-layers all, auto, 0, or a value >= {CANONICAL_GEOMETRY_LAYERS}"
            )));
        }
    }
    if options.moe_expert_format != MoeExpertFormat::Auto
        && options.moe_expert_format != MoeExpertFormat::Raw
    {
        return Err(unsupported(
            "GPU MoE expert cache options: packed --moe-expert-format values are not supported; container raw blocks are executed directly",
        ));
    }
    if options.moe_fast_path != MoeFastPath::Auto || options.moe_expert_cache_mib.is_some() {
        return Err(unsupported(
            "GPU MoE expert cache options: VRAM expert caching and fast-path staging flags are not implemented; use --host-expert-cache-mib / --expert-cache-mib for the host-RAM expert tier",
        ));
    }
    if options.vram_budget_mib == Some(0) {
        return Err(unsupported("--vram-budget-mib must be positive"));
    }
    if let Some(mib) = options.vram_budget_mib {
        crate::planner::budget_bytes_from_mib(mib)?;
    }
    if !options.gpu_weights.allows_stored() {
        return Err(unsupported(
            "GPU memory/weight options: container weights are executed directly; --gpu-weights must remain the default",
        ));
    }
    if let Some(mib) = options.host_expert_cache_mib {
        if mib > MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB {
            return Err(unsupported(&format!(
                "--host-expert-cache-mib {mib} exceeds the supported maximum {MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB} MiB"
            )));
        }
    }
    Ok(())
}

/// Validate the CPU-cloned options used when `--device auto` falls back to
/// the CPU runner because no GPU adapter is available (explicit GPU-only
/// flags must be rejected rather than silently ignored).
fn validate_deepseek_v41_auto_cpu_fallback(options: &EngineOptions) -> Result<(), EngineError> {
    let mut cpu = options.clone();
    cpu.device = Device::Cpu;
    cpu.gpu_layers = GpuLayers::Fixed(0);
    validate_deepseek_v41_options(&cpu)
}

struct DeepSeekRuntime {
    engram_cache_mib: u64,
    engram_cache_rows: u64,
    engram_seeded_rows: u64,
    engram_disabled: bool,
    expert_cache_mib: u64,
    prefill_chunk: usize,
    expert_io_threads: usize,
    gpu_summary: Option<DeepSeekV41GpuSummary>,
}

#[allow(clippy::too_many_arguments)]
fn deepseek_v41_backends(
    gguf: &Arc<GgufFile>,
    cfg: &DeepSeekV41Config,
    capacity: usize,
    slots: usize,
    extras: &DeepSeekLoadExtras,
    companion: Option<&loki_formats::engram_companion::EngramCompanionInfo>,
    options: &EngineOptions,
    container_path: Option<&Path>,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<(Vec<RunnerBackend>, String, DeepSeekRuntime), EngineError> {
    let prefill_chunk = extras.prefill_chunk.unwrap_or(if low_memory {
        LOW_MEMORY_DEEPSEEK_V41_PREFILL_CHUNK
    } else {
        DEFAULT_DEEPSEEK_V41_PREFILL_CHUNK
    });
    if prefill_chunk == 0 {
        return Err(EngineError::UnsupportedFeature(
            "deepseek_v41: prefill_chunk must be positive".into(),
        ));
    }
    let expert_io_threads = extras
        .expert_io_threads
        .unwrap_or(DEFAULT_DEEPSEEK_V41_EXPERT_IO_THREADS);
    if expert_io_threads == 0 {
        return Err(EngineError::UnsupportedFeature(
            "deepseek_v41: expert_io_threads must be positive".into(),
        ));
    }
    let engram_cache_mib = extras
        .engram_cache_mib
        .unwrap_or_else(|| default_engram_cache_mib_for(memory, low_memory));
    #[allow(unused_mut)]
    let mut expert_cache_mib = extras.expert_cache_mib.unwrap_or_else(|| {
        default_host_expert_cache_mib_for(
            memory,
            DEFAULT_DEEPSEEK_V41_EXPERT_CACHE_MIB,
            low_memory,
            1,
        )
    });
    let engram_enabled = !extras.no_engram && cfg.table_attached;
    let table = if engram_enabled {
        let info = companion.ok_or_else(|| {
            EngineError::Inference(
                "deepseek_v41: Engram table is attached but companion info could not be resolved"
                    .into(),
            )
        })?;
        let cache_bytes = engram_cache_mib.saturating_mul(1024 * 1024);
        Some(Arc::new(EngramTable::new(
            Arc::clone(gguf),
            cfg,
            cache_bytes,
            info.hot_profile
                .as_ref()
                .map(|hp| (info.path.as_path(), hp)),
        )?))
    } else {
        None
    };
    let stats = table.as_ref().map(|t| t.stats());
    let mut runners = Vec::with_capacity(slots);
    let mut label = "cpu (deepseek_v41)".to_string();
    #[allow(unused_mut)]
    let mut gpu_summary: Option<DeepSeekV41GpuSummary> = None;
    #[cfg(not(feature = "gpu"))]
    let _ = container_path;
    let gpu_selected = options.device != Device::Cpu && options.gpu_layers != GpuLayers::Fixed(0);
    #[cfg(feature = "gpu")]
    if gpu_selected {
        if deepseek_v41_gpu_available() {
            let host_cache_mib = options.host_expert_cache_mib.or(extras.expert_cache_mib);
            let shared = DeepSeekV41GpuShared::new(
                Arc::clone(gguf),
                cfg.clone(),
                capacity,
                slots,
                DeepSeekV41GpuOptions {
                    vram_budget_mib: options.vram_budget_mib.or_else(|| {
                        low_memory.then(|| {
                            default_vram_budget_mib_for(
                                memory,
                                crate::deepseek_v41::DEFAULT_DEEPSEEK_V41_VRAM_BUDGET_MIB,
                                true,
                            )
                        })
                    }),
                    host_expert_cache_mib: host_cache_mib,
                    container_path: container_path.map(|p| p.to_path_buf()),
                    low_memory,
                },
            )?;
            for _ in 0..slots {
                runners.push(RunnerBackend::DeepSeekV41Gpu(Box::new(
                    shared.create_runner(table.clone(), prefill_chunk)?,
                )));
            }
            let mut s = shared.summary().clone();
            s.prefill_chunk = prefill_chunk;
            expert_cache_mib = s.host_expert_cache_bytes / MIB;
            label = format!(
                "gpu (deepseek_v41 hybrid: {} {}; {} GPU layers / 0 CPU layers, dense {:.2} GiB + expert cache {} slots/{:.2} GiB in VRAM, host tier {} experts/{:.2} GiB, experts {}, kv f32 latent)",
                s.adapter,
                s.api,
                s.gpu_layers,
                s.dense_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                s.vram_expert_cache_slots,
                s.vram_expert_cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                s.host_expert_cache_slots,
                s.host_expert_cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                s.expert_format,
            );
            gpu_summary = Some(s);
        } else if options.device == Device::Gpu {
            return Err(EngineError::UnsupportedFeature(
                "deepseek_v41: --device gpu requested but no GPU adapter is available; set LOKI_GPU_ADAPTER or use --device cpu (the wgpu GPU feature must be enabled)".into(),
            ));
        } else {
            validate_deepseek_v41_auto_cpu_fallback(options)?;
            label = "cpu (deepseek_v41; auto: GPU unavailable)".to_string();
        }
    }
    #[cfg(not(feature = "gpu"))]
    if gpu_selected {
        if options.device == Device::Gpu {
            return Err(EngineError::UnsupportedFeature(
                "deepseek_v41: the wgpu GPU backend is not compiled in (enable the gpu feature) or use --device cpu".into(),
            ));
        }
        validate_deepseek_v41_auto_cpu_fallback(options)?;
        label = "cpu (deepseek_v41; auto: GPU unavailable: gpu feature disabled)".to_string();
    }
    if runners.is_empty() {
        let per_slot = u64::try_from(crate::deepseek_v41::state::SlotState::state_bytes_at(
            cfg, capacity,
        ))
        .map_err(|_| EngineError::Inference("deepseek_v41 state size overflow".into()))?;
        check_host_state(
            memory,
            low_memory,
            per_slot,
            slots,
            &format!("deepseek_v41 CPU state for {slots} slot(s) at {capacity} tokens"),
        )?;
        for _ in 0..slots {
            runners.push(RunnerBackend::DeepSeekV41(Box::new(
                DeepSeekV41Runner::new(
                    Arc::clone(gguf),
                    cfg.clone(),
                    capacity,
                    table.clone(),
                    prefill_chunk,
                )?,
            )));
        }
    }
    let runtime = DeepSeekRuntime {
        engram_cache_mib,
        engram_cache_rows: stats.as_ref().map(|s| s.capacity_rows as u64).unwrap_or(0),
        engram_seeded_rows: stats.as_ref().map(|s| s.seeded_rows as u64).unwrap_or(0),
        engram_disabled: !engram_enabled,
        expert_cache_mib,
        prefill_chunk,
        expert_io_threads,
        gpu_summary,
    };
    Ok((runners, label, runtime))
}

#[allow(clippy::too_many_arguments)]
fn load_backends(
    gguf: &Arc<GgufFile>,
    config: &ModelConfig,
    capacity: usize,
    slots: usize,
    device: Device,
    gpu_weights: GpuWeightFormat,
    gpu_layers: GpuLayers,
    kv_type: KvCacheType,
    vram_budget_mib: Option<u64>,
    paging: Option<&KvPagingRequest>,
    fingerprint: u64,
    moe_expert_cache_mib: Option<u64>,
    host_expert_cache_mib: Option<u64>,
    moe_host_cache_mib: Option<u64>,
    mimo2_prefill_chunk: Option<usize>,
    moe_expert_format: MoeExpertFormat,
    moe_fast_path: MoeFastPath,
    tier_spec: Option<&ExpertTierSpec>,
    tier_out: &mut Option<Arc<crate::expert_tier::ExpertTier>>,
    dense_tier: Option<&Arc<crate::dense_tier::DenseHostTier>>,
    options: &EngineOptions,
    memory: &HostMemory,
    low_memory: bool,
) -> Result<(Vec<RunnerBackend>, String), EngineError> {
    let slots = slots.max(1);
    if gguf.architecture() == Some(MIMO2_ARCH) {
        return mimo2_backends(
            gguf,
            capacity,
            slots,
            device,
            gpu_layers,
            vram_budget_mib,
            moe_expert_cache_mib,
            host_expert_cache_mib,
            mimo2_prefill_chunk,
            moe_expert_format,
            moe_fast_path,
            options,
            memory,
            low_memory,
        );
    }
    if gguf.architecture() == Some(QWEN4EXP_ARCH) {
        let qcfg = Qwen4ExpConfig::from_gguf(gguf)?;
        return qwen4exp_backends(
            gguf,
            &qcfg,
            capacity,
            slots,
            device,
            gpu_layers,
            vram_budget_mib,
            moe_expert_cache_mib,
            options,
            memory,
            low_memory,
        );
    }
    if gguf.architecture() == Some(GLM5_NEXT_ARCH) {
        let gcfg = Glm5NextConfig::from_gguf(gguf)?;
        let effective_host_cache = host_expert_cache_mib.or(moe_host_cache_mib);
        return glm5_next_backends(
            gguf,
            &gcfg,
            capacity,
            slots,
            device,
            gpu_layers,
            vram_budget_mib,
            moe_expert_cache_mib,
            effective_host_cache,
            moe_fast_path,
            options,
            memory,
            low_memory,
        );
    }
    if gguf.architecture() == Some(MINIMAXM3_ARCH) {
        let cfg = MinimaxM3Config::from_gguf(gguf)?;
        cfg.validate_tensors(gguf)?;
        return minimaxm3_backends(
            gguf,
            &cfg,
            capacity,
            slots,
            device,
            gpu_layers,
            vram_budget_mib,
            moe_expert_cache_mib,
            memory,
            low_memory,
        );
    }
    if gguf.architecture() == Some(MUSE_GLIMMER_ARCH) {
        return muse_glimmer_backends(
            gguf,
            capacity,
            slots,
            device,
            gpu_layers,
            vram_budget_mib,
            options,
            memory,
            low_memory,
        );
    }
    if kv_type == KvCacheType::F32 {
        return Err(EngineError::UnsupportedFeature(
            "f32 KV cache is only implemented by the dedicated qwen4exp/mimo2/muse-glimmer/glm5-next CPU runners; pass --kv-type f16|int8 for standard models".into(),
        ));
    }
    // Validate an explicit VRAM budget up front (rejecting 0 and overflow) so
    // the CPU / 0-layer / disabled-cache early returns below validate budgets
    // consistently with the GPU planning paths.
    if let Some(mib) = vram_budget_mib {
        crate::planner::budget_bytes_from_mib(mib)?;
    }
    if gpu_layers == GpuLayers::Fixed(0) || device == Device::Cpu {
        if paging.is_some() {
            return Err(EngineError::KvPaging(
                "KV paging requires the GPU backend; CPU KV paging is not implemented".to_string(),
            ));
        }
        return cpu_backends(
            gguf, config, capacity, slots, kv_type, tier_spec, tier_out, memory, low_memory,
            dense_tier,
        );
    }
    // Resolve `auto` before initializing the GPU so the plan is deterministic
    // and `Device::Gpu` can report a clear error when nothing fits.
    let mut plan: Option<crate::planner::GpuPlan> = None;
    let mut planned_moe_cache_bytes: Option<u64> = None;
    let mut planned_moe_storage: Option<crate::moe_cache::ExpertStorageMode> = None;
    let budget_mib =
        vram_budget_mib.unwrap_or_else(|| standard_budget_mib(config, memory, low_memory));
    // Memory that the card does not have would end in a lost device, so `all` means as
    // many layers as fit. The planner does not know about pages of the cache.
    let experts_fit = || {
        let cache = crate::planner::plan_moe_cache_bytes_with_format(
            gguf.as_ref(),
            config,
            capacity,
            slots,
            gpu_weights,
            kv_type,
            config.n_layer,
            budget_mib,
            moe_expert_cache_mib,
            moe_expert_format,
        );
        cache.is_ok()
    };
    let all = gpu_layers == GpuLayers::All && paging.is_none();
    let gpu_layers = if all && !(config.is_moe() && experts_fit()) {
        GpuLayers::Auto
    } else {
        gpu_layers
    };
    let resolved = match gpu_layers {
        GpuLayers::Auto => {
            let p = if config.is_moe() {
                if moe_expert_cache_mib == Some(0) {
                    if paging.is_some() {
                        return Err(EngineError::KvPaging(
                            "MoE models are not supported with paged KV in Phase 1; omit --kv-page-dir".to_string(),
                        ));
                    }
                    if device == Device::Gpu {
                        return Err(EngineError::Inference(
                            "GPU MoE execution is disabled by --moe-expert-cache-mib 0; use --device cpu, --gpu-layers 0, or a positive cache budget".to_string(),
                        ));
                    }
                    let (runners, _) = cpu_backends(
                        gguf, config, capacity, slots, kv_type, tier_spec, tier_out, memory,
                        low_memory, dense_tier,
                    )?;
                    return Ok((
                        runners,
                        format!(
                            "cpu (auto: GPU MoE disabled by --moe-expert-cache-mib 0){}",
                            kv_label_suffix(kv_type)
                        ),
                    ));
                }
                let mp = crate::planner::plan_moe_gpu_layers_with_format(
                    gguf.as_ref(),
                    config,
                    capacity,
                    slots,
                    gpu_weights,
                    kv_type,
                    budget_mib,
                    moe_expert_cache_mib,
                    moe_expert_format,
                )?;
                planned_moe_storage = mp.plan.moe_storage;
                planned_moe_cache_bytes = Some(mp.cache_bytes);
                mp.plan
            } else {
                plan_gpu_layers(
                    gguf.as_ref(),
                    config,
                    capacity,
                    slots,
                    gpu_weights,
                    kv_type,
                    budget_mib,
                )?
            };
            if p.gpu_layers == 0 {
                if paging.is_some() {
                    return Err(EngineError::KvPaging(format!(
                        "auto GPU layer planner selected 0 GPU layers ({}); KV paging requires the GPU backend",
                        p.summary()
                    )));
                }
                // The checks below tell what the experts would need.
                if device == Device::Gpu && !(all && config.is_moe()) {
                    return Err(EngineError::Inference(format!(
                        "auto GPU layer planner selected 0 GPU layers ({}); use --device cpu or raise --vram-budget-mib",
                        p.summary()
                    )));
                }
            }
            if p.gpu_layers == 0 && device != Device::Gpu {
                let (runners, _) = cpu_backends(
                    gguf, config, capacity, slots, kv_type, tier_spec, tier_out, memory,
                    low_memory, dense_tier,
                )?;
                let next = p
                    .next_total_bytes
                    .map(|b| format!("{:.1} MiB", b as f64 / MIB as f64))
                    .unwrap_or_else(|| "an unknown amount".to_string());
                let label = format!(
                    "cpu (auto: 0/{} GPU layers fit within {} MiB budget; 1 layer would need {}{})",
                    config.n_layer,
                    budget_mib,
                    next,
                    kv_label_suffix(kv_type)
                );
                return Ok((runners, label));
            }
            let layers = p.gpu_layers;
            if all && (layers == config.n_layer || layers == 0) {
                planned_moe_cache_bytes = None;
                GpuLayers::All
            } else {
                plan = Some(p);
                GpuLayers::Fixed(layers)
            }
        }
        other => other,
    };
    // Validate/complete the MoE expert-cache budget before dispatching to a
    // GPU device so explicit budget misconfiguration is reported clearly for
    // fixed layer counts too (and never silently over-commits VRAM).
    if config.is_moe() && device != Device::Cpu {
        let count = match resolved {
            GpuLayers::All | GpuLayers::Auto => config.n_layer,
            GpuLayers::Fixed(n) => n.min(config.n_layer),
        };
        if count > 0 {
            if paging.is_some() {
                return Err(EngineError::KvPaging(
                    "MoE models are not supported with paged KV in Phase 1; omit --kv-page-dir"
                        .to_string(),
                ));
            }
            if moe_expert_cache_mib == Some(0) {
                if device == Device::Gpu {
                    return Err(EngineError::Inference(
                        "GPU MoE execution is disabled by --moe-expert-cache-mib 0; use --device cpu, --gpu-layers 0, or a positive cache budget".to_string(),
                    ));
                }
                let (runners, _) = cpu_backends(
                    gguf, config, capacity, slots, kv_type, tier_spec, tier_out, memory,
                    low_memory, dense_tier,
                )?;
                return Ok((
                    runners,
                    format!(
                        "cpu (auto: GPU MoE disabled by --moe-expert-cache-mib 0){}",
                        kv_label_suffix(kv_type)
                    ),
                ));
            }
            if planned_moe_storage.is_none() {
                planned_moe_storage = Some(crate::moe_cache::resolve_expert_storage(
                    gguf,
                    config,
                    moe_expert_format,
                    gpu_weights,
                )?);
            }
            if planned_moe_cache_bytes.is_none() {
                planned_moe_cache_bytes = Some(crate::planner::plan_moe_cache_bytes_with_format(
                    gguf.as_ref(),
                    config,
                    capacity,
                    slots,
                    gpu_weights,
                    kv_type,
                    count,
                    budget_mib,
                    moe_expert_cache_mib,
                    moe_expert_format,
                )?);
            }
        }
    }
    match device {
        Device::Cpu => cpu_backends(
            gguf, config, capacity, slots, kv_type, tier_spec, tier_out, memory, low_memory,
            dense_tier,
        ),
        Device::Gpu => load_gpu_backends(
            gguf,
            config,
            capacity,
            slots,
            true,
            gpu_weights,
            resolved,
            kv_type,
            plan.as_ref(),
            paging,
            fingerprint,
            moe_expert_cache_mib,
            vram_budget_mib,
            planned_moe_cache_bytes,
            moe_expert_format,
            planned_moe_storage,
            moe_fast_path,
            tier_spec,
            tier_out,
            memory,
            low_memory,
            dense_tier,
        ),
        Device::Auto => {
            match load_gpu_backends(
                gguf,
                config,
                capacity,
                slots,
                false,
                gpu_weights,
                resolved,
                kv_type,
                plan.as_ref(),
                paging,
                fingerprint,
                moe_expert_cache_mib,
                vram_budget_mib,
                planned_moe_cache_bytes,
                moe_expert_format,
                planned_moe_storage,
                moe_fast_path,
                tier_spec,
                tier_out,
                memory,
                low_memory,
                dense_tier,
            ) {
                Ok(gpu) => Ok(gpu),
                Err(e) if paging.is_some() => Err(e),
                Err(_) => cpu_backends(
                    gguf, config, capacity, slots, kv_type, tier_spec, tier_out, memory,
                    low_memory, dense_tier,
                ),
            }
        }
    }
}

/// Actual GPU MoE pool/upload-ring residency of the loaded standard backend.
#[cfg(feature = "gpu")]
fn runner_moe_residency(runners: &[RunnerBackend]) -> Option<crate::offload::MoeGpuResidency> {
    let shared = runners.first()?.moe_shared()?;
    let stats = shared.moe_cache_stats()?;
    let slot_bytes = stats.slot_bytes.unwrap_or(0);
    Some(crate::offload::MoeGpuResidency {
        pool_bytes: u64::from(stats.slots).saturating_mul(slot_bytes),
        upload_ring_bytes: stats.upload_ring_bytes.unwrap_or(0),
    })
}

#[cfg(not(feature = "gpu"))]
fn runner_moe_residency(_runners: &[RunnerBackend]) -> Option<crate::offload::MoeGpuResidency> {
    None
}

fn collect_weight_stats(gguf: &GgufFile) -> WeightStats {
    let mut n_params = 0u64;
    let mut tensor_bytes = 0u64;
    let mut quant = BTreeSet::new();
    for t in gguf.tensors() {
        n_params = n_params.saturating_add(t.numel);
        tensor_bytes = tensor_bytes.saturating_add(t.byte_len as u64);
        quant.insert(format!("{:?}", t.ty));
    }
    WeightStats {
        n_params,
        tensor_bytes,
        quantization: quant.into_iter().collect(),
    }
}

pub(crate) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Release every slot reserved by a persistence worker that exited unexpectedly and mark
/// their on-disk state unknown so the next completion retries. Must be called with the pool
/// mutex held. Returns the recovered slot ids.
fn recover_dead_persistence_slots(pool: &mut SlotPool) -> Vec<usize> {
    pool.jobs.clear();
    pool.active_job = None;
    let mut recovered = Vec::new();
    for slot in 0..pool.draining.len() {
        if pool.draining[slot] {
            pool.draining[slot] = false;
            pool.busy[slot] = false;
            if !pool.free.contains(&slot) {
                pool.free.push(slot);
            }
            pool.persisted_tokens[slot] = None;
            recovered.push(slot);
        }
    }
    recovered
}

impl Inner {
    fn warn(&self, message: String) {
        warn_sink(&self.warnings, message);
    }

    /// True while the engine-owned persistence worker is usable. Must be called with the
    /// pool mutex held so the worker's exit guard's `worker_exited` flag is observed
    /// atomically with wait predicates (the flag is set while the thread unwinds, before
    /// `JoinHandle::is_finished()` becomes true).
    fn persistence_worker_alive(&self, pool: &SlotPool) -> bool {
        !pool.worker_exited
            && self
                .persistence
                .as_ref()
                .and_then(|worker| worker.handle.as_ref())
                .is_some_and(|handle| !handle.is_finished())
    }

    /// Release every slot reserved by a persistence worker that exited unexpectedly.
    fn recover_dead_persistence_locked(&self, pool: &mut SlotPool) -> Vec<usize> {
        recover_dead_persistence_slots(pool)
    }

    #[cfg(test)]
    fn call_sync_persist_hook(&self, slot: usize) {
        let hook = self
            .sync_persist_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(hook) = hook {
            hook(slot);
        }
    }

    #[cfg(test)]
    fn call_clear_hook(&self) {
        let hook = self
            .clear_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(hook) = hook {
            hook();
        }
    }

    #[cfg(test)]
    fn call_clear_after_wipe_hook(&self) {
        let hook = self
            .clear_after_wipe_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(hook) = hook {
            hook();
        }
    }

    #[cfg(test)]
    fn call_reserve_wake_hook(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        self.reserve_wake_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    #[cfg(test)]
    fn call_restore_apply_hook(&self, slot: usize) -> Option<Result<(), EngineError>> {
        let hook = self
            .restore_apply_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        hook.map(|hook| hook(slot))
    }
}

fn pool_has_persistence_work(pool: &SlotPool) -> bool {
    !pool.jobs.is_empty() || pool.active_job.is_some() || pool.draining.iter().any(|&d| d)
}

/// RAII owner of the `clearing` cache epoch: resets the flag and wakes parked waiters even if
/// a panic unwinds out of `clear_prompt_cache`.
struct ClearingGuard<'a> {
    inner: &'a Inner,
    armed: bool,
}

impl ClearingGuard<'_> {
    /// End the clearing epoch while the caller still holds the pool mutex that performed the
    /// final wipe/tracking update. The final wipe and `clearing = false` are therefore atomic
    /// with respect to slot commits; `Drop` becomes a no-op after disarming.
    fn disarm_locked(&mut self, pool: &mut SlotPool) {
        if self.armed {
            pool.clearing = false;
            self.armed = false;
        }
    }
}

impl Drop for ClearingGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.clearing = false;
            drop(pool);
            self.inner.pool_cv.notify_all();
        }
    }
}

struct SlotGuard<'a> {
    inner: &'a Inner,
    index: usize,
    runner: Option<MutexGuard<'a, RunnerBackend>>,
    cached: Vec<u32>,
    kv_tokens: Vec<u32>,
    /// The prompt as caches know it, if it has images: what the model keeps depends on them,
    /// not just on the token ids. See [`crate::vision::PreparedVisionBatch::named`].
    named: Option<Vec<u32>>,
    /// Set once the request has run to its end. A request that fails or panics
    /// midway can leave recurrent state that no longer matches `kv_tokens`, so
    /// its slot is not offered as a cached prefix.
    finished: bool,
}

impl<'a> SlotGuard<'a> {
    fn runner_mut(&mut self) -> &mut RunnerBackend {
        self.runner
            .as_mut()
            .expect("slot runner is only taken when the guard is dropped")
    }

    /// Make room for `positions` tokens (at most the context limit), giving up
    /// the cached conversations of idle slots if memory is short.
    fn make_room(&mut self, positions: usize) -> Result<(), EngineError> {
        let inner = self.inner;
        let runner = self.runner_mut();
        let needed = positions.min(inner.capacity);
        if needed <= runner.capacity() || !runner.can_resize() {
            return Ok(());
        }
        // Some more, so that copying the cache stays rare.
        let roomy = (needed + needed / 8 + 4096)
            .next_multiple_of(1024)
            .min(inner.capacity);
        let Err(first) = runner.resize(roomy) else {
            return Ok(());
        };
        if !matches!(first, EngineError::ContextMemory(_)) {
            return Err(first);
        }
        shrink_idle_slots(inner);
        let runner = self.runner_mut();
        runner.resize(roomy).or_else(|_| runner.resize(needed))
    }

    /// Return the memory of an earlier, longer conversation. The runner is empty.
    fn give_back_room(&mut self, positions: usize) -> Result<(), EngineError> {
        let reserved = self.inner.reserved;
        let runner = self.runner_mut();
        if runner.can_resize() && runner.capacity() > reserved && positions <= reserved {
            runner.resize(reserved)?;
        }
        Ok(())
    }

    fn runner_ref(&self) -> &RunnerBackend {
        self.runner
            .as_ref()
            .expect("slot runner is only taken when the guard is dropped")
    }
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        // The files of `--prompt-cache-dir` have no room for the names of images.
        let lost = self.named.is_some() && self.inner.prompt_cache_dir.is_some();
        let tokens = if lost || !self.finished {
            Vec::new()
        } else {
            let mut tokens = std::mem::take(&mut self.kv_tokens);
            for (token, name) in tokens.iter_mut().zip(self.named.iter().flatten()) {
                *token = *name;
            }
            tokens
        };
        let mut runner = self.runner.take();
        let mut async_queued = false;
        let mut sync_persist = false;
        let mut recovered = Vec::new();
        // Decide whether the slot's auto-persist file is out of date and update the in-memory
        // cached prefix under the pool mutex. No GPU readback, hashing, fsync or rename runs on
        // the request thread when the background worker is available: the slot is reserved
        // (`draining`, still busy, not in `free`) and handed to the worker, which snapshots it
        // without holding the pool mutex and releases it afterwards. Liveness is sampled under
        // the pool mutex so a dead worker's reserved slots are recovered atomically with the
        // enqueue/fallback decision.
        {
            let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
            let worker_alive = self.inner.persistence_worker_alive(&pool);
            if pool_has_persistence_work(&pool) && !worker_alive {
                recovered = self.inner.recover_dead_persistence_locked(&mut pool);
            }
            if self.inner.prompt_cache {
                pool.unkept[self.index] = (!tokens.is_empty()).then(Instant::now);
                pool.cache_tokens[self.index] = tokens.clone();
                if let Some(_dir) = &self.inner.prompt_cache_dir {
                    if pool.clearing {
                        // `clear_prompt_cache` is removing auto files for this cache epoch:
                        // never enqueue an old-epoch job; the file is unknown/removed and the
                        // clear's final pass clears tracking and cache tokens.
                        pool.persisted_tokens[self.index] = None;
                    } else {
                        let up_to_date = matches!(
                            &pool.persisted_tokens[self.index],
                            Some(saved) if saved == &tokens
                        );
                        if !up_to_date {
                            if worker_alive {
                                pool.draining[self.index] = true;
                                pool.jobs.push_back(PersistJob {
                                    slot: self.index,
                                    tokens: tokens.clone(),
                                });
                                async_queued = true;
                            } else {
                                // The worker could not be started (or stopped unexpectedly):
                                // preserve durability by falling back to the synchronous
                                // snapshot/removal path. Publish the inflight marker so a
                                // concurrent clear waits for this write and cannot let it
                                // resurrect an auto file after removal.
                                pool.sync_persist_inflight += 1;
                                sync_persist = true;
                            }
                        }
                    }
                }
            } else {
                pool.cache_tokens[self.index].clear();
            }
            if !async_queued && !sync_persist {
                pool.busy[self.index] = false;
                pool.free.push(self.index);
            }
        }
        if !recovered.is_empty() {
            self.inner.warn(format!(
                "prompt-cache persistence worker stopped unexpectedly; recovered slots {recovered:?}"
            ));
        }
        if async_queued {
            // Release the runner lock before waking the worker so it can snapshot immediately.
            // The slot stays reserved (busy + draining) until the worker finishes.
            drop(runner.take());
            self.inner.pool_cv.notify_all();
            return;
        }
        if sync_persist {
            #[cfg(test)]
            self.inner.call_sync_persist_hook(self.index);
            let dir = self
                .inner
                .prompt_cache_dir
                .as_ref()
                .expect("synchronous persistence requires prompt_cache_dir");
            let path = slot_cache::auto_cache_path(dir, self.inner.fingerprint, self.index);
            let result = if tokens.is_empty() {
                slot_cache::remove_snapshot_file(&path)
            } else {
                write_slot_snapshot(
                    &self.inner.config,
                    self.inner.capacity,
                    self.inner.fingerprint,
                    runner
                        .as_mut()
                        .expect("runner present for synchronous persistence"),
                    &tokens,
                    &path,
                )
                .map(|_| ())
            };
            let mut file_ok = result.is_ok();
            if let Err(e) = result {
                self.inner.warn(format!(
                    "failed to persist prompt cache '{}': {e}",
                    path.display()
                ));
            }
            drop(runner.take());
            // If clear_prompt_cache began while this synchronous fallback was writing, remove
            // the file before releasing the inflight marker so clear's removal/final pass is
            // coherent and no late auto file can be resurrected after clear returns.
            let clearing_now = self
                .inner
                .pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clearing;
            if clearing_now && file_ok {
                if let Err(e) = slot_cache::remove_snapshot_file(&path) {
                    self.inner.warn(format!(
                        "failed to remove prompt cache '{}' after clear raced with synchronous persistence: {e}",
                        path.display()
                    ));
                }
                file_ok = false;
            }
            let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
            if pool.clearing {
                pool.persisted_tokens[self.index] = None;
            } else {
                pool.persisted_tokens[self.index] = if file_ok { Some(tokens) } else { None };
            }
            pool.sync_persist_inflight = pool.sync_persist_inflight.saturating_sub(1);
            pool.busy[self.index] = false;
            if !pool.free.contains(&self.index) {
                pool.free.push(self.index);
            }
            drop(pool);
            self.inner.pool_cv.notify_all();
            return;
        }
        self.inner.pool_cv.notify_all();
    }
}

fn slot_snapshot_info(header: &SnapshotHeader, file_bytes: u64) -> SlotSnapshotInfo {
    SlotSnapshotInfo {
        tokens: header.tokens as usize,
        capacity: header.capacity as usize,
        layers: header.n_layer as usize,
        kv_type: header.kv_type.to_string(),
        backend: header.backend.as_str().to_string(),
        bytes: file_bytes,
        payload_bytes: header.payload_len,
    }
}

/// Write a complete snapshot file (header + token ids + KV rows) for the given runner and
/// cached token prefix to `path` (sibling temp file + fsync + atomic replace).
///
/// The token table and the KV payload are streamed as separate segments by
/// [`slot_cache::write_snapshot_parts`], so the KV bytes are never copied into an intermediate
/// payload buffer or file-sized output buffer. Returns the header (with checksum) and total file
/// size.
fn write_slot_snapshot(
    config: &ModelConfig,
    capacity: usize,
    fingerprint: u64,
    runner: &mut RunnerBackend,
    tokens: &[u32],
    path: &Path,
) -> Result<(SnapshotHeader, u64), EngineError> {
    if tokens.is_empty() {
        return Err(EngineError::InvalidSnapshot(
            "cannot save an empty slot cache".into(),
        ));
    }
    if tokens.iter().any(|token| token & IMAGE_NAME != 0) {
        return Err(EngineError::UnsupportedFeature(
            "a conversation with images cannot be saved to a file".into(),
        ));
    }
    let position = runner.position();
    if position != tokens.len() {
        return Err(EngineError::Inference(format!(
            "slot KV position {position} does not match cached token count {}",
            tokens.len()
        )));
    }
    if tokens.len() > capacity {
        return Err(EngineError::ContextLengthExceeded {
            needed: tokens.len(),
            capacity,
        });
    }
    let kv_type = runner.kv_type();
    let kv_payload = runner.snapshot_kv_prefix(tokens.len())?;
    let expected_kv = slot_cache::expected_payload_bytes(config, tokens.len(), kv_type)
        .ok_or_else(|| EngineError::InvalidSnapshot("snapshot size overflow".into()))?;
    if kv_payload.len() != expected_kv {
        return Err(EngineError::InvalidSnapshot(format!(
            "backend KV snapshot has {} bytes, expected {expected_kv}",
            kv_payload.len()
        )));
    }
    let token_bytes_len = tokens
        .len()
        .checked_mul(4)
        .ok_or_else(|| EngineError::InvalidSnapshot("snapshot payload size overflow".into()))?;
    let total_payload = token_bytes_len
        .checked_add(kv_payload.len())
        .ok_or_else(|| EngineError::InvalidSnapshot("snapshot payload size overflow".into()))?;
    let header = SnapshotHeader::new(
        runner.snapshot_backend(),
        kv_type,
        fingerprint,
        config,
        runner.snapshot_cpu_layers(),
        capacity,
        tokens.len(),
        total_payload as u64,
    )?;
    let mut token_bytes = Vec::with_capacity(token_bytes_len);
    for &token in tokens {
        token_bytes.extend_from_slice(&token.to_le_bytes());
    }
    slot_cache::write_snapshot_parts(path, header, &[&token_bytes, &kv_payload])
}

/// Validate a snapshot header against the current engine/model/runner layout.
fn validate_snapshot_target(
    cfg: &ModelConfig,
    capacity: usize,
    fingerprint: u64,
    backend: SnapshotBackend,
    cpu_layers: usize,
    kv_type: KvCacheType,
    header: &SnapshotHeader,
) -> Result<(), EngineError> {
    if header.fingerprint != fingerprint {
        return Err(EngineError::InvalidSnapshot(format!(
            "snapshot is for a different model (snapshot fingerprint {:016x}, current {:016x})",
            header.fingerprint, fingerprint
        )));
    }
    if header.backend != backend {
        return Err(EngineError::InvalidSnapshot(format!(
            "snapshot backend '{}' does not match the current backend '{}'",
            header.backend.as_str(),
            backend.as_str()
        )));
    }
    if header.kv_type != kv_type {
        return Err(EngineError::InvalidSnapshot(format!(
            "snapshot KV type '{}' does not match the current KV type '{}'",
            header.kv_type, kv_type
        )));
    }
    if header.n_layer as usize != cfg.n_layer || header.cpu_layers as usize != cpu_layers {
        return Err(EngineError::InvalidSnapshot(format!(
            "snapshot layer layout (n_layer {}, cpu_layers {}) does not match current layout (n_layer {}, cpu_layers {cpu_layers})",
            header.n_layer, header.cpu_layers, cfg.n_layer
        )));
    }
    if header.n_head as usize != cfg.n_head
        || header.n_head_kv as usize != cfg.n_head_kv
        || header.key_len as usize != cfg.key_len
        || header.value_len as usize != cfg.value_len
        || header.n_embd as usize != cfg.n_embd
    {
        return Err(EngineError::InvalidSnapshot(
            "snapshot attention/embedding dimensions do not match the current model".into(),
        ));
    }
    let tokens = header.tokens as usize;
    if tokens > capacity {
        return Err(EngineError::InvalidSnapshot(format!(
            "snapshot has {tokens} cached tokens but the engine capacity is {capacity}"
        )));
    }
    let expected_kv = slot_cache::expected_payload_bytes(cfg, tokens, kv_type)
        .ok_or_else(|| EngineError::InvalidSnapshot("snapshot size overflow".into()))?;
    let expected_total = tokens
        .checked_mul(4)
        .and_then(|n| n.checked_add(expected_kv))
        .ok_or_else(|| EngineError::InvalidSnapshot("snapshot size overflow".into()))?;
    if expected_total as u64 != header.payload_len {
        return Err(EngineError::InvalidSnapshot(format!(
            "snapshot payload length {} does not match the current model layout (expected {expected_total})",
            header.payload_len
        )));
    }
    Ok(())
}

/// Fully validated snapshot file payload, ready to apply to an idle runner.
struct ValidatedSnapshot {
    info: SlotSnapshotInfo,
    tokens: Vec<u32>,
    payload: Vec<u8>,
    token_bytes: usize,
}

/// Read and validate a snapshot file against the engine's model/layout metadata
/// without touching any slot runner or the slot pool. All validation (header,
/// checksum, token ids, payload shape) completes here; a failure reports
/// `slot_invalidated: false` and leaves pending autosave jobs untouched.
fn validate_snapshot_file(
    inner: &Inner,
    path: &Path,
) -> Result<ValidatedSnapshot, RestoreKvFailure> {
    let validated = (|| -> Result<ValidatedSnapshot, EngineError> {
        let file = SnapshotFile::open(path)?;
        let header = file.header;
        validate_snapshot_target(
            &inner.config,
            inner.capacity,
            inner.fingerprint,
            inner.snapshot_backend,
            inner.snapshot_cpu_layers,
            inner.kv_type,
            &header,
        )?;
        let payload = file.read_payload(path)?;
        let rows = header.tokens as usize;
        let token_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| EngineError::InvalidSnapshot("snapshot token table overflow".into()))?;
        if payload.len() != header.payload_len as usize || payload.len() < token_bytes {
            return Err(EngineError::InvalidSnapshot(
                "snapshot payload length is inconsistent with the token table".into(),
            ));
        }
        let mut tokens = Vec::with_capacity(rows);
        for chunk in payload[..token_bytes].chunks_exact(4) {
            let token = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if token as usize >= inner.config.n_vocab {
                return Err(EngineError::InvalidSnapshot(format!(
                    "snapshot token id {token} is outside the model vocabulary ({})",
                    inner.config.n_vocab
                )));
            }
            tokens.push(token);
        }
        let kv_payload = &payload[token_bytes..];
        let expected_kv =
            slot_cache::expected_payload_bytes(&inner.config, rows, header.kv_type)
                .ok_or_else(|| EngineError::InvalidSnapshot("snapshot size overflow".into()))?;
        if kv_payload.len() != expected_kv {
            return Err(EngineError::InvalidSnapshot(format!(
                "snapshot KV payload has {} bytes, expected {expected_kv}",
                kv_payload.len()
            )));
        }
        Ok(ValidatedSnapshot {
            info: slot_snapshot_info(&header, file.file_len),
            tokens,
            payload,
            token_bytes,
        })
    })();
    validated.map_err(|error| RestoreKvFailure {
        error,
        slot_invalidated: false,
    })
}

/// Apply a validated snapshot's KV rows to an idle runner. Once backend restore
/// starts, a failure may have invalidated backend state (for example a paged
/// container write failure): the backend resets its position and returns
/// `slot_invalidated: true`, and the caller must clear the slot's cached
/// tokens/persisted tracking.
fn apply_validated_snapshot(
    runner: &mut RunnerBackend,
    validated: &ValidatedSnapshot,
) -> Result<(), RestoreKvFailure> {
    let rows = validated.tokens.len();
    runner.restore_kv_prefix_checked(rows, &validated.payload[validated.token_bytes..])
}

/// Validate and restore a snapshot file into an idle runner without touching
/// the slot pool (used for startup auto-load).
fn restore_snapshot_into(
    inner: &Inner,
    runner: &mut RunnerBackend,
    path: &Path,
) -> Result<(SlotSnapshotInfo, Vec<u32>), RestoreKvFailure> {
    let validated = validate_snapshot_file(inner, path)?;
    apply_validated_snapshot(runner, &validated)?;
    Ok((validated.info, validated.tokens))
}

/// Panic-safe reservation of one idle slot for a non-generation operation
/// (save/restore/erase).
///
/// Reserving marks the slot busy and removes it from the free list. The slot is released when
/// this guard is dropped: on success [`commit`](Self::commit) records the new cached token list
/// (and optional auto-persist tracking state) first, while on an early `?` error or during panic
/// unwinding the guard still clears `busy`, returns the slot to the free list, wakes a waiting
/// request, and leaves the cached tokens unchanged. Without the guard, a panicking backend (for
/// example an uncaptured wgpu validation error inside a snapshot readback) would skip the
/// completion bookkeeping and wedge a single-slot engine forever.
struct SlotOpGuard<'a> {
    inner: &'a Inner,
    slot: usize,
    runner: Option<MutexGuard<'a, RunnerBackend>>,
    cache_update: Option<Vec<u32>>,
    persisted_update: Option<Option<Vec<u32>>>,
    /// Job removed from the queue in `Supersede` mode, retained so an operation that fails
    /// without changing slot state (e.g. non-invalidating backend restore error) can requeue it.
    cancelled_job: Option<PersistJob>,
    requeue_job: Option<PersistJob>,
    /// `SlotPool::clear_epoch` observed when this guard reserved the slot; a canceled autosave
    /// may only be requeued while no clear has claimed a new epoch since then.
    reserved_epoch: u64,
}

/// How [`SlotOpGuard::reserve`] treats a slot that is draining for background autosave.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ReserveMode {
    /// Preserve completed-request persistence: wait for the queued or in-flight autosave
    /// job to finish before taking the slot (used by manual `save_slot_to`).
    WaitPersistence,
    /// Supersede the pending autosave (the operation changes or clears slot state):
    /// cancel a not-yet-started queued job immediately; wait for an in-flight job.
    Supersede,
}

impl<'a> SlotOpGuard<'a> {
    fn reserve(inner: &'a Inner, slot: usize, mode: ReserveMode) -> Result<Self, EngineError> {
        let mut pool = inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        let slots = inner.slots.len();
        if slot >= slots {
            return Err(EngineError::SlotOutOfRange { slot, slots });
        }
        let mut canceled_job = false;
        let mut cancelled_job = None;
        loop {
            if pool.draining[slot] {
                // A background autosave for this slot is queued or in flight. In Supersede
                // mode cancel a queued job (the file is removed/reconciled by this operation);
                // otherwise wait for the worker so no completed-request persistence is lost.
                if mode == ReserveMode::Supersede {
                    if let Some(pos) = pool.jobs.iter().position(|job| job.slot == slot) {
                        cancelled_job = Some(pool.jobs.remove(pos).expect("job position valid"));
                        pool.draining[slot] = false;
                        // Keep the slot reserved for this operation (busy stays true, not free).
                        canceled_job = true;
                        break;
                    }
                }
                let worker_alive = inner.persistence_worker_alive(&pool);
                if !worker_alive {
                    let recovered = inner.recover_dead_persistence_locked(&mut pool);
                    drop(pool);
                    if !recovered.is_empty() {
                        inner.warn(format!(
                            "prompt-cache persistence worker stopped unexpectedly; recovered slots {recovered:?}"
                        ));
                        inner.pool_cv.notify_all();
                    }
                    pool = inner.pool.lock().unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                #[cfg(test)]
                {
                    pool.reserve_waiters += 1;
                    inner.waiter_cv.notify_all();
                }
                pool = inner.pool_cv.wait(pool).unwrap_or_else(|e| e.into_inner());
                #[cfg(test)]
                {
                    pool.reserve_waiters -= 1;
                    inner.waiter_cv.notify_all();
                    // Test hook: pause this waiter after it wakes (with the pool lock released)
                    // so a test can let another waiter take the released slot first and verify
                    // the documented SlotBusy wake-race outcome.
                    if let Some(hook) = inner.call_reserve_wake_hook() {
                        drop(pool);
                        hook();
                        pool = inner.pool.lock().unwrap_or_else(|e| e.into_inner());
                    }
                }
                continue;
            }
            if pool.copying == Some(slot) {
                pool = inner.pool_cv.wait(pool).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            if pool.busy[slot] {
                return Err(EngineError::SlotBusy { slot });
            }
            pool.busy[slot] = true;
            if let Some(pos) = pool.free.iter().position(|&i| i == slot) {
                pool.free.remove(pos);
            }
            break;
        }
        let reserved_epoch = pool.clear_epoch;
        drop(pool);
        if canceled_job {
            // Canceling the job may have emptied the queue; wake any `flush_persistence` waiter.
            inner.pool_cv.notify_all();
        }
        let runner = inner.slots[slot].lock().unwrap_or_else(|e| e.into_inner());
        Ok(Self {
            inner,
            slot,
            runner: Some(runner),
            cache_update: None,
            persisted_update: None,
            cancelled_job,
            requeue_job: None,
            reserved_epoch,
        })
    }

    fn runner(&mut self) -> &mut RunnerBackend {
        self.runner
            .as_mut()
            .expect("slot operation runner is only taken in release")
    }

    /// Commit the operation's outcome and release the slot: `cache_update` replaces the cached
    /// token list when `Some`; `persisted_update` replaces the auto-persist tracking state when
    /// `Some(Some(tokens))` (file known to hold `tokens`; empty = no file) or `Some(None)`
    /// (unknown/stale).
    fn commit(
        mut self,
        cache_update: Option<Vec<u32>>,
        persisted_update: Option<Option<Vec<u32>>>,
    ) {
        self.cache_update = cache_update;
        self.persisted_update = persisted_update;
    }

    /// On an operation failure that left slot state unchanged (for example a non-invalidating
    /// backend restore error after a queued autosave was canceled in `Supersede` mode), hand the
    /// canceled completed-request autosave job back to the worker when it is released.
    fn requeue_previous_persistence(&mut self) {
        self.requeue_job = self.cancelled_job.take();
    }

    fn release(&mut self) {
        // Release the slot lock before touching the pool so a woken request can acquire it.
        drop(self.runner.take());
        let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(job) = self.requeue_job.take() {
            if self.cache_update.is_none()
                && !pool.clearing
                && pool.clear_epoch == self.reserved_epoch
                && self.inner.persistence_worker_alive(&pool)
            {
                // Slot state is unchanged, no clear claimed a new epoch, and the worker is
                // alive: restore the canceled queued autosave so completed-request persistence
                // is not lost. The slot stays busy and draining (out of `free`) until the
                // worker finishes it.
                pool.draining[self.slot] = true;
                pool.jobs.push_back(job);
                drop(pool);
                self.inner.pool_cv.notify_all();
                return;
            }
            // Worker unavailable, state changed, or a clear started/finished since reservation:
            // drop the stale-epoch job and leave on-disk state unknown so the next completion
            // retries. Never requeue an old-epoch autosave into/after a clear.
            pool.persisted_tokens[self.slot] = None;
        }
        if let Some(tokens) = self.cache_update.take() {
            pool.cache_tokens[self.slot] = tokens;
        }
        if let Some(update) = self.persisted_update.take() {
            pool.persisted_tokens[self.slot] = update;
        }
        pool.busy[self.slot] = false;
        if !pool.free.contains(&self.slot) {
            pool.free.push(self.slot);
        }
        drop(pool);
        // The pool condvar is shared by request acquisition, manual reservation, flush, and
        // clear waiters with different predicates: wake all of them so a released slot can
        // never be missed because notify_one picked a waiter whose predicate is still false.
        self.inner.pool_cv.notify_all();
    }
}

impl Drop for SlotOpGuard<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

/// Cheap pre-check so restore validation errors preserve established error precedence
/// (out-of-range / request-busy) without touching pending autosave jobs. A draining slot
/// is allowed through: validation happens before the slot is reserved/superseded.
fn precheck_slot_idle(inner: &Inner, slot: usize) -> Result<(), EngineError> {
    let pool = inner.pool.lock().unwrap_or_else(|e| e.into_inner());
    let slots = inner.slots.len();
    if slot >= slots {
        return Err(EngineError::SlotOutOfRange { slot, slots });
    }
    if pool.busy[slot] && !pool.draining[slot] {
        return Err(EngineError::SlotBusy { slot });
    }
    Ok(())
}

/// Drop the cached conversations of idle slots that hold more memory than was
/// reserved for them.
fn shrink_idle_slots(inner: &Inner) {
    let mut pool = inner.pool.lock().unwrap_or_else(|e| e.into_inner());
    for index in pool.free.clone() {
        let Ok(mut runner) = inner.slots[index].try_lock() else {
            continue;
        };
        if runner.can_resize() && runner.capacity() > inner.reserved {
            let tokens = std::mem::take(&mut pool.cache_tokens[index]);
            pool.unkept[index] = None;
            if inner.parking.kept.is_on() {
                let _ = keep_conversation(&inner.parking.kept, &mut runner, &tokens);
            }
            runner.reset();
            // The slot keeps its larger buffers if the smaller ones do not fit.
            let _ = runner.resize(inner.reserved);
        }
    }
}

/// `LOKI_RESERVED_CONTEXT`: positions to reserve at load time for a context that
/// grows, instead of the default for the model.
fn reserve_from_env() -> Option<usize> {
    let size = std::env::var("LOKI_RESERVED_CONTEXT").ok()?;
    size.trim().parse().ok().filter(|&size| size > 0)
}

/// Whether a model is not one of the standard ones.
fn has_own_runner(gguf: &GgufFile) -> bool {
    is_own_architecture(gguf.architecture().unwrap_or_default())
}

/// Whether the models of this architecture have a runner of their own. The GPU makes their
/// answers one after the other, while standard models without experts share every step.
pub fn is_own_architecture(arch: &str) -> bool {
    [
        QWEN4EXP_ARCH,
        MINIMAXM3_ARCH,
        MIMO2_ARCH,
        GLM5_NEXT_ARCH,
        DEEPSEEK_V41_ARCH,
        MUSE_GLIMMER_ARCH,
    ]
    .contains(&arch)
}

/// Default budget in MiB for the video memory of a standard model.
fn standard_budget_mib(config: &ModelConfig, memory: &HostMemory, low_memory: bool) -> u64 {
    let base = if config.is_moe() {
        DEFAULT_VRAM_BUDGET_MIB
    } else {
        DEFAULT_DENSE_VRAM_BUDGET_MIB
    };
    default_vram_budget_mib_for(memory, base, low_memory)
}

/// Slots for [`EngineOptions::max_slots`] 0: as many as leave all layers on the GPU
/// that are there with a single slot, be it all of the model or not. `beside` tells how
/// much video memory a draft model takes for so many slots. It makes every answer faster,
/// which is worth more than a second slot.
fn affordable_slots(
    gguf: &GgufFile,
    config: &ModelConfig,
    options: &EngineOptions,
    memory: &HostMemory,
    low_memory: bool,
    beside: impl Fn(usize) -> Option<u64>,
) -> usize {
    #[cfg(not(feature = "gpu"))]
    let _ = (low_memory, beside);
    let context = options.context_size.unwrap_or(DEFAULT_CONTEXT_CAP);
    let context = context.min(config.context_length).min(MAX_RESERVED_CONTEXT);
    let arch = gguf.architecture().unwrap_or_default();
    if config.is_moe() || (has_own_runner(gguf) && arch != MUSE_GLIMMER_ARCH) {
        // Every slot takes memory from the cache of the experts. The second one keeps
        // the conversation if a client asks something else in between.
        return 2;
    }
    #[cfg(feature = "gpu")]
    if options.device != Device::Cpu
        && matches!(options.gpu_layers, GpuLayers::Auto | GpuLayers::All)
        && options.kv_page_dir.is_none()
        && muse_gpu_available()
    {
        let muse = (arch == MUSE_GLIMMER_ARCH)
            .then(|| MuseGlimmerConfig::from_gguf(gguf).ok())
            .flatten();
        let budget = options.vram_budget_mib.unwrap_or_else(|| match muse {
            Some(_) => {
                default_vram_budget_mib_for(memory, DEFAULT_MUSE_VRAM_BUDGET_MIB, low_memory)
            }
            None => standard_budget_mib(config, memory, low_memory),
        });
        let layers = |slots: usize, budget: u64| -> Option<usize> {
            if let Some(muse) = &muse {
                let limit = muse_gpu_storage_limit().ok()?;
                return muse_gpu_plan_layers(gguf, muse, context, slots, budget, limit).ok();
            }
            let (weights, kv_type) = (options.gpu_weights, options.kv_type);
            let plan = crate::planner::plan_gpu_layers(
                gguf, config, context, slots, weights, kv_type, budget,
            );
            Some(plan.ok()?.gpu_layers)
        };
        // A layer on the CPU costs more than a second conversation is worth.
        if let Some(alone) = layers(1, budget).filter(|&layers| layers > 0) {
            let fits = |&slots: &usize| layers(slots, budget) == Some(alone);
            let fits_with_draft = |&slots: &usize| {
                let draft = beside(slots).map_or(0, |bytes| bytes / MIB + DRAFT_RESERVE_MIB);
                // The reserve takes the place of the one in the plan.
                let budget = budget.saturating_sub(draft) * (100 + MUSE_VRAM_HEADROOM_PERCENT);
                layers(slots, budget / 100) == Some(alone)
            };
            if beside(1).is_some() && fits_with_draft(&1) {
                let mut most = (1..=MOST_AUTOMATIC_SLOTS).rev();
                return most.find(fits_with_draft).unwrap_or(1);
            }
            return (2..=MOST_AUTOMATIC_SLOTS).rev().find(fits).unwrap_or(1);
        }
    }
    // The caches are in the main memory.
    let cache = config.kv_cache_bytes(context, config.n_layer, options.kv_type);
    let spare = memory.available_bytes().unwrap_or(0) / 4;
    let fit = spare / cache.map_or(u64::MAX, |bytes| bytes.max(1) as u64);
    (fit as usize).clamp(1, MOST_AUTOMATIC_SLOTS)
}

/// The default context of a standard model, whose cache cannot grow: as many of
/// the positions it was trained for as fit into spare memory. The weights stay
/// where a short context of a single slot would put them, for which many slots get less.
fn affordable_context(
    gguf: &GgufFile,
    config: &ModelConfig,
    options: &EngineOptions,
    memory: &HostMemory,
    low_memory: bool,
) -> usize {
    let slots = options.max_slots.max(1);
    let shortest = config.context_length.min(DEFAULT_CONTEXT_CAP);
    let Some(position) = config.kv_cache_bytes(1, config.n_layer, options.kv_type) else {
        return shortest;
    };
    // What fits into so many bytes, in steps that look like a size somebody chose.
    let positions = |bytes: u64| {
        let positions = bytes / (position.max(1) * slots) as u64;
        usize::try_from(positions).unwrap_or(usize::MAX) / 1024 * 1024
    };
    if options.device == Device::Cpu || options.gpu_layers == GpuLayers::Fixed(0) {
        let spare = memory.available_bytes().unwrap_or(0) / 8;
        return positions(spare).clamp(shortest, config.context_length);
    }
    if config.is_moe() {
        // Its expert cache makes better use of the memory.
        return shortest;
    }
    let budget = options
        .vram_budget_mib
        .unwrap_or_else(|| standard_budget_mib(config, memory, low_memory));
    let plan = |context: usize, slots: usize| {
        let (weights, kv_type) = (options.gpu_weights, options.kv_type);
        crate::planner::plan_gpu_layers(gguf, config, context, slots, weights, kv_type, budget).ok()
    };
    let Some(planned) = plan(shortest, slots) else {
        return shortest;
    };
    if planned.gpu_layers == config.n_layer {
        let spare = planned.budget_bytes.saturating_sub(planned.total_bytes) / 2;
        return shortest
            .saturating_add(positions(spare))
            .min(config.context_length);
    }
    let alone = plan(shortest, 1).map_or(0, |plan| plan.gpu_layers);
    let fits = |&context: &usize| plan(context, slots).is_some_and(|p| p.gpu_layers == alone);
    (SHORTEST_CONTEXT..shortest)
        .step_by(1024)
        .rev()
        .find(fits)
        .unwrap_or(shortest)
}

/// The slot for a prompt among the free ones, given longest idle first with the
/// tokens in their cache and how many of those the prompt repeats. A few shared
/// tokens, such as a system prompt, are not worth another conversation, unless
/// that one is `parked` and comes back at little cost.
fn choose_slot(cached: impl ExactSizeIterator<Item = (usize, usize)>, parked: bool) -> usize {
    let slots = cached.len();
    let worth = if parked { 64 } else { 4 };
    let gain = |(at, (tokens, shared)): (usize, (usize, usize))| {
        // The recently used conversations are more likely to go on.
        let lost = (tokens - shared) * (at + 1) / (worth * slots);
        (shared as i64 - lost as i64, std::cmp::Reverse(at))
    };
    let best = cached.enumerate().map(gain).max();
    best.map_or(0, |(_, at)| at.0)
}

fn acquire_slot<'a>(inner: &'a Inner, prompt_ids: &[u32]) -> SlotGuard<'a> {
    let mut pool = inner.pool.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if pool_has_persistence_work(&pool) && !inner.persistence_worker_alive(&pool) {
            // Never wedge requests or leave stale draining slots behind a dead worker,
            // even when another free slot is available: recover all reserved slots first.
            let recovered = inner.recover_dead_persistence_locked(&mut pool);
            drop(pool);
            if !recovered.is_empty() {
                inner.warn(format!(
                    "prompt-cache persistence worker stopped unexpectedly; recovered slots {recovered:?}"
                ));
            }
            inner.pool_cv.notify_all();
            pool = inner.pool.lock().unwrap_or_else(|e| e.into_inner());
            continue;
        }
        if !pool.free.is_empty() {
            let cached = pool.free.iter().map(|&idx| {
                let cached = &pool.cache_tokens[idx];
                (cached.len(), common_prefix_len(cached, prompt_ids))
            });
            let best_pos = if inner.prompt_cache {
                choose_slot(cached, inner.parking.kept.is_on())
            } else {
                0
            };
            let slot_idx = pool.free.remove(best_pos);
            pool.busy[slot_idx] = true;
            pool.unkept[slot_idx] = None;
            let cached = if inner.prompt_cache {
                pool.cache_tokens[slot_idx].clone()
            } else {
                Vec::new()
            };
            drop(pool);
            let runner = inner.slots[slot_idx]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            return SlotGuard {
                inner,
                index: slot_idx,
                runner: Some(runner),
                cached,
                kv_tokens: Vec::new(),
                named: None,
                finished: false,
            };
        }
        #[cfg(test)]
        {
            pool.acquire_waiters += 1;
            inner.waiter_cv.notify_all();
        }
        pool = inner.pool_cv.wait(pool).unwrap_or_else(|e| e.into_inner());
        #[cfg(test)]
        {
            pool.acquire_waiters -= 1;
            inner.waiter_cv.notify_all();
        }
    }
}

fn validate_paging_options(
    options: &EngineOptions,
) -> Result<Option<KvPagingRequest>, EngineError> {
    match (
        &options.kv_page_dir,
        options.kv_pool_mib,
        options.kv_page_kib,
    ) {
        (None, Some(_), _) => Err(EngineError::KvPaging(
            "--kv-pool-mib requires --kv-page-dir".to_string(),
        )),
        (None, _, Some(_)) => Err(EngineError::KvPaging(
            "--kv-page-kib requires --kv-page-dir".to_string(),
        )),
        (None, None, None) => Ok(None),
        (Some(dir), pool_mib, page_kib) => {
            if dir.as_os_str().is_empty() {
                return Err(EngineError::KvPaging(
                    "--kv-page-dir must not be empty".to_string(),
                ));
            }
            if pool_mib == Some(0) {
                return Err(EngineError::KvPaging(
                    "--kv-pool-mib must be positive".to_string(),
                ));
            }
            if let Some(kib) = page_kib {
                if !(MIN_PAGE_KIB..=MAX_PAGE_KIB).contains(&kib) {
                    return Err(EngineError::KvPaging(format!(
                        "--kv-page-kib must be between {MIN_PAGE_KIB} and {MAX_PAGE_KIB} KiB, got {kib}"
                    )));
                }
            }
            if options.device == Device::Cpu || options.gpu_layers == GpuLayers::Fixed(0) {
                return Err(EngineError::KvPaging(
                    "KV paging requires the GPU backend; CPU KV paging is not implemented"
                        .to_string(),
                ));
            }
            if options.gpu_layers == GpuLayers::Auto {
                return Err(EngineError::KvPaging(
                    "--gpu-layers auto is not supported with KV paging: the GPU-layer planner sizes logical full-capacity KV, which paging does not allocate. Use --gpu-layers all (full GPU KV limited by --kv-pool-mib) or an explicit fixed layer count (for example --gpu-layers 8) for hybrid suffix paging".to_string(),
                ));
            }
            Ok(Some(KvPagingRequest {
                dir: dir.clone(),
                pool_mib,
                page_kib,
                pool_pages: None,
            }))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_host_budget_warnings(
    warnings: &mut Vec<String>,
    options: &EngineOptions,
    extras: &DeepSeekLoadExtras,
    memory: &HostMemory,
    low_memory: bool,
    materialize_budget_bytes: u64,
    materialize_explicit: bool,
    minimaxm3: bool,
) {
    let host_cap = Some(LOW_MEMORY_HOST_CACHE_CAP_MIB * MIB);
    let mut check = |name: &str, bytes: u64, low_cap: Option<u64>| {
        if let Some(warning) = explicit_budget_warning(memory, low_memory, bytes, name, low_cap) {
            warnings.push(warning);
        }
    };
    // `--moe-expert-cache-mib` is a host cache only for MiniMax-M3's CPU
    // backend; on GPU backends it is a VRAM cache budget.
    if let Some(mib) = options.moe_expert_cache_mib {
        check(
            "expert cache budget",
            mib.saturating_mul(MIB),
            if minimaxm3 { host_cap } else { None },
        );
    }
    for (mib, name, cap) in [
        (
            options.host_expert_cache_mib,
            "host expert cache budget",
            host_cap,
        ),
        (options.ram_budget_mib, "RAM budget", host_cap),
        (
            options.moe_host_cache_mib,
            "MoE host cache budget",
            host_cap,
        ),
        (
            extras.expert_cache_mib,
            "DeepSeek expert cache budget",
            host_cap,
        ),
        (
            extras.engram_cache_mib,
            "DeepSeek Engram cache budget",
            Some(LOW_MEMORY_ENGRAM_CACHE_CAP_MIB * MIB),
        ),
    ] {
        if let Some(mib) = mib {
            check(name, mib.saturating_mul(MIB), cap);
        }
    }
    if materialize_explicit {
        check(
            "materialization budget",
            materialize_budget_bytes,
            Some(LOW_MEMORY_MATERIALIZE_CAP_BYTES),
        );
    }
}

/// Check planned host-resident state for all slots against total RAM.
fn check_host_state(
    memory: &HostMemory,
    low_memory: bool,
    per_slot_bytes: u64,
    slots: usize,
    what: &str,
) -> Result<(), EngineError> {
    let total = per_slot_bytes.saturating_mul(slots as u64);
    crate::memory::check_host_state_budget(memory, low_memory, total, what)
        .map_err(EngineError::Inference)
}

impl Engine {
    pub fn load(path: impl AsRef<Path>, options: EngineOptions) -> Result<Self, EngineError> {
        Self::load_with_engram(path, options, &DeepSeekLoadExtras::default())
    }

    /// Load a model, passing DeepSeek-V4.1-specific extras (explicit Engram
    /// companion path, cache budgets, prefill chunk, degraded `--no-engram`).
    /// For every other architecture the extras are ignored.
    pub fn load_with_engram(
        path: impl AsRef<Path>,
        options: EngineOptions,
        extras: &DeepSeekLoadExtras,
    ) -> Result<Self, EngineError> {
        Self::load_with_engram_and_memory(path, options, extras, HostMemory::cached())
    }

    /// Like [`Engine::load_with_engram`] with an explicit [`HostMemory`]
    /// snapshot. Public for tests/tooling that simulate 8/12/96 GiB or
    /// unknown-RAM hosts without touching the process-wide query.
    pub fn load_with_engram_and_memory(
        path: impl AsRef<Path>,
        mut options: EngineOptions,
        extras: &DeepSeekLoadExtras,
        memory: HostMemory,
    ) -> Result<Self, EngineError> {
        let path = path.as_ref();
        let low_memory = effective_low_memory(&memory, options.low_memory);
        let materialize_budget_bytes = options
            .max_materialize_bytes
            .unwrap_or_else(|| materialize_budget(&memory, low_memory));
        let open_options = loki_formats::OpenOptions {
            max_materialize_bytes: materialize_budget_bytes,
        };
        let opened = loki_formats::open_model_with_engram_opt(
            path,
            &open_options,
            extras.engram_table.as_deref(),
            !extras.no_engram,
        )
        .map_err(|e| match e {
            loki_formats::FormatError::Gguf(g) => EngineError::Gguf(g),
            other => EngineError::Format(other),
        })?;
        let format_label = opened.format_label().to_string();
        let mut warnings = opened.warnings.clone();
        #[cfg(feature = "gpu")]
        if !cfg!(test) && options.leaves_the_device_open() {
            if let Some(reason) = crate::gpu_choice::slower_than_the_processor() {
                options.device = Device::Cpu;
                warnings.push(format!("running on the CPU: {reason}"));
            }
        }
        let file_size = opened.source_bytes;
        // The Engram companion was resolved and fully validated (including the
        // hot-profile row-id scan) while opening the main container; reuse that
        // result instead of re-opening and re-scanning it here.
        let opened_companion = opened.engram_companion.clone();
        let container = opened.format == loki_formats::ModelFormat::LegacyV3;
        let gguf = Arc::new(opened.gguf);
        if let Some(reason) = loki_formats::draft_only(&gguf) {
            return Err(EngineError::UnsupportedFeature(reason));
        }
        let mut tokenizer = Tokenizer::from_gguf(&gguf)?;
        let qwen4exp = gguf.architecture() == Some(QWEN4EXP_ARCH);
        let muse_glimmer = !qwen4exp && gguf.architecture() == Some(MUSE_GLIMMER_ARCH);
        let minimaxm3 = !qwen4exp && !muse_glimmer && gguf.architecture() == Some(MINIMAXM3_ARCH);
        let mimo2 =
            !qwen4exp && !muse_glimmer && !minimaxm3 && gguf.architecture() == Some(MIMO2_ARCH);
        let glm5_next = !qwen4exp
            && !muse_glimmer
            && !minimaxm3
            && !mimo2
            && gguf.architecture() == Some(GLM5_NEXT_ARCH);
        let deepseek_v41 = !qwen4exp
            && !muse_glimmer
            && !minimaxm3
            && !mimo2
            && !glm5_next
            && gguf.architecture() == Some(DEEPSEEK_V41_ARCH);
        #[cfg(feature = "gpu")]
        if options.device != Device::Cpu
            && (qwen4exp || muse_glimmer || minimaxm3 || mimo2 || glm5_next || deepseek_v41)
        {
            match crate::gpu_choice::lacks_an_interface() {
                Some(reason) if options.device == Device::Auto => {
                    options.device = Device::Cpu;
                    warnings.push(format!("running on the CPU: {reason}"));
                }
                Some(reason) => return Err(EngineError::UnsupportedFeature(reason.into())),
                None => {}
            }
        }
        push_host_budget_warnings(
            &mut warnings,
            &options,
            extras,
            &memory,
            low_memory,
            materialize_budget_bytes,
            options.max_materialize_bytes.is_some(),
            minimaxm3,
        );
        if (options.mimo2_prefill_chunk.is_some() && !mimo2)
            || (options.host_expert_cache_mib.is_some() && !mimo2 && !deepseek_v41 && !glm5_next)
        {
            return Err(EngineError::UnsupportedFeature(
                "--host-expert-cache-mib and --mimo2-prefill-chunk are only supported by the mimo2 GPU/hybrid backend (deepseek_v41 and glm5-next also accept --host-expert-cache-mib; glm5-next accepts --moe-host-cache-mib too)"
                    .into(),
            ));
        }
        let mut mimo2_nextn = 0usize;
        let mut deepseek_cfg: Option<DeepSeekV41Config> = None;
        let (
            config,
            qwen4exp_summary,
            muse_glimmer_summary,
            minimaxm3_summary,
            mimo2_summary,
            glm5_next_summary,
            mut deepseek_summary,
        ) = if qwen4exp {
            validate_qwen4exp_options(&options)?;
            let qcfg = Qwen4ExpConfig::from_gguf(&gguf)?;
            qcfg.validate_tensors(&gguf)?;
            tokenizer.add_eos_token_id(qcfg.endoftext_token_id);
            if qcfg.nextn_predict_layers > 0 {
                warnings.push(format!(
                    "qwen4exp: the {} MTP block(s) draft tokens on the GPU; a CPU run does not use them",
                    qcfg.nextn_predict_layers
                ));
            }
            (
                qcfg.to_model_config(),
                Some(qcfg.summary()),
                None,
                None,
                None,
                None,
                None,
            )
        } else if muse_glimmer {
            validate_muse_options(&options)?;
            let mcfg = MuseGlimmerConfig::from_gguf(&gguf)?;
            mcfg.validate_tensors(&gguf)?;
            tokenizer.add_eos_token_id(
                mcfg.eot_token_id
                    .unwrap_or(crate::muse_glimmer::config::DEFAULT_EOT_TOKEN_ID),
            );
            (
                mcfg.to_model_config(),
                None,
                Some(mcfg.summary()),
                None,
                None,
                None,
                None,
            )
        } else if minimaxm3 {
            validate_minimaxm3_options(&options)?;
            let mcfg = MinimaxM3Config::from_gguf(&gguf)?;
            mcfg.validate_tensors(&gguf)?;
            // Resolved once, so the summary reports the budget the runner gets.
            let dense_on_gpu = minimaxm3_wants_gpu(
                &gguf,
                &mcfg,
                options.device,
                options.gpu_layers,
                options.vram_budget_mib,
            );
            let cache_mib = *options
                .moe_expert_cache_mib
                .get_or_insert_with(|| default_expert_cache_mib(&gguf, dense_on_gpu, low_memory));
            (
                mcfg.to_model_config(),
                None,
                None,
                Some(mcfg.summary(cache_mib)),
                None,
                None,
                None,
            )
        } else if mimo2 {
            validate_mimo2_options(&options)?;
            let mcfg = Mimo2Config::from_gguf(&gguf)?;
            mcfg.validate_tensors(&gguf)?;
            mimo2_nextn = mcfg.nextn_layers;
            (
                mcfg.to_model_config(),
                None,
                None,
                None,
                Some(mcfg.summary()),
                None,
                None,
            )
        } else if glm5_next {
            validate_glm5_next_options(&options)?;
            let gcfg = Glm5NextConfig::from_gguf(&gguf)?;
            gcfg.validate_tensors(&gguf)?;
            tokenizer.add_eos_token_id(gcfg.eot_token_id);
            tokenizer.add_eos_token_id(gcfg.eom_token_id);
            if gcfg.nextn_layers > 0 {
                warnings.push(format!(
                    "glm5-next: validated {} MTP/NextN block(s) (block {}) but text-only CPU decoding skips them; MTP execution is not implemented",
                    gcfg.nextn_layers,
                    gcfg.mtp_layer.unwrap_or(gcfg.text_layers)
                ));
            }
            (
                gcfg.to_model_config(),
                None,
                None,
                None,
                None,
                Some(gcfg.summary()),
                None,
            )
        } else if deepseek_v41 {
            validate_deepseek_v41_options(&options)?;
            let dcfg = DeepSeekV41Config::from_gguf(&gguf)?;
            dcfg.validate_tensors(&gguf)?;
            if tokenizer.pre_type() != "deepseek-v41" {
                return Err(EngineError::UnsupportedFeature(format!(
                    "deepseek_v41: tokenizer pre-tokenizer is {:?}, expected \"deepseek-v41\"",
                    tokenizer.pre_type()
                )));
            }
            if tokenizer.bos_token_id() != Some(0)
                || tokenizer.eos_token_ids() != [1]
                || tokenizer.pad_token_id() != Some(2)
            {
                return Err(EngineError::UnsupportedFeature(format!(
                    "deepseek_v41: tokenizer special ids bos={:?} eos={:?} pad={:?} do not match 0/1/2",
                    tokenizer.bos_token_id(),
                    tokenizer.eos_token_ids(),
                    tokenizer.pad_token_id()
                )));
            }
            let summary = Some(dcfg.summary());
            let mc = dcfg.to_model_config();
            deepseek_cfg = Some(dcfg);
            (mc, None, None, None, None, None, summary)
        } else {
            (
                ModelConfig::from_gguf(&gguf)?,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        };
        if mimo2_nextn > 0 {
            warnings.push(format!(
                "mimo2: {mimo2_nextn} NextN/MTP blocks are validated but not executed by the text-only runner"
            ));
        }
        if deepseek_v41 {
            let dcfg = deepseek_cfg.as_ref().expect("deepseek config built above");
            if extras.no_engram {
                warnings.push(
                    "deepseek_v41: Engram contributions disabled (--no-engram / degraded mode); output quality differs from the trained model"
                        .to_string(),
                );
            } else if !dcfg.table_attached {
                warnings.push(
                    "deepseek_v41: no Engram companion table attached; running degraded with zero Engram contributions"
                        .to_string(),
                );
            }
        }
        let fingerprint = slot_cache::model_fingerprint(&gguf, &config, file_size);
        if tokenizer.vocab_size() != config.n_vocab {
            return Err(EngineError::VocabMismatch {
                tokenizer: tokenizer.vocab_size(),
                embedding: config.n_vocab,
            });
        }
        options.gpu_weights =
            crate::planner::resolve_gpu_weights(&gguf, &config, options.gpu_weights);
        // A draft model for the GPU: the one that was asked for, or one beside the model.
        #[cfg(feature = "gpu")]
        let target = TargetShape {
            n_embd: config.n_embd,
            n_layer: config.n_layer,
            n_vocab: config.n_vocab,
        };
        #[cfg(feature = "gpu")]
        let gpu_draft = {
            let on_gpu = options.device != Device::Cpu && options.gpu_layers != GpuLayers::Fixed(0);
            let finds = matches!(
                options.speculative,
                SpeculativeMode::Default | SpeculativeMode::Auto | SpeculativeMode::Draft
            );
            match options
                .draft_model
                .take_if(|path| gpu_draft::is_draft_file(path))
            {
                Some(_) if !muse_glimmer => {
                    return Err(EngineError::DraftModel(
                        "DFlash models only help Muse Glimmer".into(),
                    ))
                }
                Some(path) => Some(path),
                None if muse_glimmer && on_gpu && finds && options.draft_model.is_none() => {
                    gpu_draft::find_beside(path, &target)
                }
                None => None,
            }
        };
        #[cfg(feature = "gpu")]
        if gpu_draft.is_some() && options.speculative == SpeculativeMode::Draft {
            // Settled below.
            options.speculative = SpeculativeMode::Auto;
        }
        if options.max_slots == 0 {
            #[cfg(feature = "gpu")]
            let draft = gpu_draft
                .as_deref()
                .and_then(|path| DraftFile::open(path).ok());
            #[cfg(feature = "gpu")]
            let beside = |slots| draft.as_ref().map(|draft| draft.bytes(slots));
            #[cfg(not(feature = "gpu"))]
            let beside = |_| None;
            options.max_slots =
                affordable_slots(&gguf, &config, &options, &memory, low_memory, beside);
        }
        // The longest context, and the positions to reserve memory for right away.
        let grows = (qwen4exp || muse_glimmer || minimaxm3 || mimo2 || glm5_next || deepseek_v41)
            && options.draft_model.is_none();
        let reserved = if let Some(size) = reserve_from_env().filter(|_| grows) {
            size
        } else if qwen4exp {
            QWEN4EXP_RESERVED_CONTEXT
        } else if grows || options.draft_model.is_some() || options.kv_page_dir.is_some() {
            DEFAULT_CONTEXT_CAP
        } else {
            affordable_context(&gguf, &config, &options, &memory, low_memory)
        };
        let context_limit = match options.context_size {
            Some(size) => size,
            None if grows => config.context_length,
            None => config.context_length.min(reserved),
        };
        let capacity = match options.context_size {
            Some(size) if !grows || size <= MAX_RESERVED_CONTEXT => size,
            _ => context_limit.min(reserved),
        };
        if options.draft_max == 0 || options.draft_max > SPEC_MAX_DRAFTS {
            return Err(EngineError::InvalidSpeculative(format!(
                "draft_max must be between 1 and {SPEC_MAX_DRAFTS}, got {}",
                options.draft_max
            )));
        }
        let mut mode = match options.speculative {
            // Settled once the backend is known.
            SpeculativeMode::Default | SpeculativeMode::Mtp => options.speculative,
            SpeculativeMode::Off => SpeculativeMode::Off,
            SpeculativeMode::Auto => {
                if options.draft_model.is_some() {
                    SpeculativeMode::Draft
                } else {
                    SpeculativeMode::Prompt
                }
            }
            SpeculativeMode::Prompt => {
                if options.draft_model.is_some() {
                    return Err(EngineError::InvalidSpeculative(
                        "--draft-model cannot be combined with --speculative prompt; use --speculative auto or draft".to_string(),
                    ));
                }
                SpeculativeMode::Prompt
            }
            SpeculativeMode::Draft => {
                if options.draft_model.is_none() {
                    return Err(EngineError::InvalidSpeculative(
                        "--speculative draft requires --draft-model <path>".to_string(),
                    ));
                }
                SpeculativeMode::Draft
            }
        };
        let draft = match (mode, options.draft_model.as_deref()) {
            (SpeculativeMode::Draft, Some(path)) => Some(Arc::new(DraftModel::load(
                path,
                &tokenizer,
                config.n_vocab,
                capacity,
            )?)),
            _ => None,
        };
        let paging = validate_paging_options(&options)?;
        if paging.is_some() && config.is_moe() {
            return Err(EngineError::KvPaging(
                "MoE models are not supported with paged KV in Phase 1; omit --kv-page-dir"
                    .to_string(),
            ));
        }
        #[cfg(feature = "gpu")]
        let paging_requested = paging.is_some();
        let stats = collect_weight_stats(&gguf);
        let chat_template = extract_template(&gguf);
        let max_slots = options.max_slots.max(1);
        // Unified tiered-offload policy: validate budgets/mode, produce the
        // ModelInfo plan, and resolve runtime overrides + optional host/disk
        // expert tier for standard llama-family models.
        let mut offload_plan: Option<TierPlan> = None;
        let mut offload_tier: Option<Arc<crate::expert_tier::ExpertTier>> = None;
        let mut offload_geom: Option<crate::offload::TierGeometry> = None;
        let mut tier_spec: Option<ExpertTierSpec> = None;
        let mut host_budget_guard: Option<crate::ram_budget::HostBudgetGuard> = None;
        let mut dense_tier: Option<Arc<crate::dense_tier::DenseHostTier>> = None;
        {
            let explicit_policy = options.offload_mode != OffloadMode::Auto
                || options.ram_budget_mib.is_some()
                || options.moe_host_cache_mib.is_some()
                || options.moe_expert_dir.is_some()
                || options.prefetch_slots != 0;
            let special_arch =
                qwen4exp || muse_glimmer || minimaxm3 || mimo2 || glm5_next || deepseek_v41;
            if special_arch {
                // glm5-next accepts --moe-host-cache-mib as a host-RAM expert
                // cache alias; the other full-stack offload flags remain
                // standard-architecture only.
                let glm5_host_alias = glm5_next
                    && options.offload_mode == OffloadMode::Auto
                    && options.ram_budget_mib.is_none()
                    && options.moe_expert_dir.is_none()
                    && options.prefetch_slots == 0;
                if explicit_policy && !glm5_host_alias {
                    return Err(EngineError::UnsupportedFeature(
                        "fullstack offload flags (--offload-mode/--ram-budget-mib/--moe-host-cache-mib/--moe-expert-dir/--prefetch-slots) are implemented for standard llama/qwen2/qwen3/qwen3moe/mixtral models only; this architecture has dedicated backend options".into(),
                    ));
                }
                // Dedicated backends use their own layout summaries
                // (`qwen4exp.gpu`, `mimo2_gpu`, `muse_glimmer.gpu`,
                // `glm5_next.gpu`, `deepseek_v41_gpu`) and never execute the
                // standard offload policy, so `ModelInfo.offload` stays `None`
                // rather than publishing a misleading generic advisory plan.
            } else {
                if options.moe_expert_dir.is_some() && !config.is_moe() {
                    return Err(EngineError::Inference(
                        "--moe-expert-dir requires an MoE model with routed experts; dense models use the mmap page cache for CPU and --kv-page-dir for GPU paged KV".into(),
                    ));
                }
                if options.moe_host_cache_mib.is_some() && !config.is_moe() {
                    return Err(EngineError::Inference(
                        "--moe-host-cache-mib requires an MoE model with routed experts; use --ram-budget-mib for dense host-tier planning".into(),
                    ));
                }
                if options.ram_budget_mib == Some(0) {
                    return Err(EngineError::Inference(
                        "RAM budget must be positive (got 0 MiB); omit --ram-budget-mib to disable it".into(),
                    ));
                }
                // Central RAM-aware default/validation: automatic host budgets
                // are derived from detected physical RAM (never a fixed large
                // workstation default), explicit budgets are checked against a
                // safe fraction of RAM, and every active host tier claims its
                // bytes from the process-wide multi-engine coordinator.
                let profile = crate::ram_budget::HostBudgetProfile::detect(options.low_memory);
                let explicit_host_mib = options.moe_host_cache_mib.or(options.ram_budget_mib);
                let want_auto_host = explicit_host_mib.is_none()
                    && ((config.is_moe()
                        && (options.moe_expert_dir.is_some() || options.low_memory))
                        || (!config.is_moe() && options.low_memory));
                let host_what = if config.is_moe() {
                    "MoE host expert cache"
                } else {
                    "host RAM tier"
                };
                let mut resolved_host = crate::ram_budget::resolve_host_cache_budget(
                    explicit_host_mib,
                    profile,
                    want_auto_host,
                    host_what,
                )
                .map_err(|e| EngineError::Inference(e.to_string()))?;
                if resolved_host.budget_bytes > 0 {
                    let global = crate::ram_budget::global_host_budget_for(profile);
                    match global.claim(resolved_host.budget_bytes, host_what) {
                        Ok(guard) => host_budget_guard = Some(guard),
                        Err(err) if resolved_host.auto_default => {
                            let clamped_bytes = (global.remaining_bytes() / crate::ram_budget::MIB)
                                * crate::ram_budget::MIB;
                            if clamped_bytes > 0 {
                                match global.claim(clamped_bytes, "host tier (auto-clamped)") {
                                    Ok(guard) => {
                                        host_budget_guard = Some(guard);
                                        resolved_host.budget_bytes = clamped_bytes;
                                    }
                                    Err(e) => {
                                        warnings.push(format!(
                                            "host tier automatic budget disabled: {e}"
                                        ));
                                        resolved_host.budget_bytes = 0;
                                    }
                                }
                            } else {
                                warnings
                                    .push(format!("host tier automatic budget disabled: {err}"));
                                resolved_host.budget_bytes = 0;
                            }
                        }
                        Err(err) => return Err(EngineError::Inference(err.to_string())),
                    }
                }
                let resolved_host_mib = resolved_host.budget_bytes / crate::ram_budget::MIB;
                let mut effective_moe_host_mib = options.moe_host_cache_mib;
                let mut effective_ram_budget_mib = options.ram_budget_mib;
                if config.is_moe() {
                    if explicit_host_mib.is_some()
                        || resolved_host.budget_bytes > 0
                        || want_auto_host
                    {
                        effective_moe_host_mib = Some(resolved_host_mib);
                    }
                } else if want_auto_host {
                    effective_ram_budget_mib = Some(resolved_host_mib);
                }
                let effective_vram_for_plan = Some(
                    options
                        .vram_budget_mib
                        .unwrap_or_else(|| standard_budget_mib(&config, &memory, low_memory)),
                );
                let mut policy = OffloadPolicy {
                    mode: options.offload_mode,
                    vram_budget_mib: effective_vram_for_plan,
                    ram_budget_mib: effective_ram_budget_mib,
                    moe_host_cache_mib: effective_moe_host_mib,
                    disk_dir: options.moe_expert_dir.clone(),
                    prefetch_slots: options.prefetch_slots,
                    paged_kv: paging.is_some(),
                };
                let prefetch_slots = policy
                    .resolved_prefetch_slots()
                    .map_err(|e| EngineError::Inference(e.to_string()))?;
                if policy.mode == OffloadMode::Auto
                    && options.device == Device::Cpu
                    && explicit_policy
                {
                    policy.mode = if config.is_moe() && options.moe_expert_dir.is_some() {
                        OffloadMode::CpuDisk
                    } else {
                        OffloadMode::Cpu
                    };
                } else if policy.mode == OffloadMode::Auto
                    && (options.device == Device::Cpu || options.gpu_layers == GpuLayers::Fixed(0))
                {
                    policy.mode = OffloadMode::Cpu;
                }
                let geom = geometry_from_gguf(
                    &gguf,
                    &config,
                    capacity,
                    max_slots,
                    options.kv_type,
                    options.gpu_weights,
                )
                .map_err(|e| EngineError::Inference(e.to_string()))?;
                offload_geom = Some(geom.clone());
                let mut plan = match plan_offload(&geom, &policy) {
                    Ok(p) => p,
                    Err(e)
                        if !explicit_policy
                            && (options.device == Device::Cpu
                                || options.gpu_layers == GpuLayers::Fixed(0)) =>
                    {
                        plan_offload(
                            &geom,
                            &OffloadPolicy {
                                mode: OffloadMode::Cpu,
                                ..OffloadPolicy::default()
                            },
                        )
                        .map_err(|e2| {
                            EngineError::Inference(format!(
                                "offload planner failed: {e}; CPU fallback: {e2}"
                            ))
                        })?
                    }
                    Err(e) => return Err(EngineError::Inference(e.to_string())),
                };
                plan.requested_mode = options.offload_mode;
                // Dense host-RAM LRU tier: only when the resolved dense plan
                // actually has CPU layers (a full-GPU outcome does not consume
                // a dense host tier).
                if !config.is_moe()
                    && resolved_host.budget_bytes > 0
                    && plan.n_gpu_layers < config.n_layer
                    && matches!(
                        plan.resolved_mode,
                        OffloadMode::Cpu | OffloadMode::CpuDisk | OffloadMode::GpuRam
                    )
                {
                    dense_tier = Some(Arc::new(crate::dense_tier::DenseHostTier::new(
                        resolved_host.budget_bytes,
                    )));
                }
                let mut override_gpu_layers: Option<GpuLayers> = None;
                let mut force_cpu = false;
                match options.offload_mode {
                    OffloadMode::Auto => {
                        if explicit_policy {
                            match plan.resolved_mode {
                                OffloadMode::CpuDisk | OffloadMode::Cpu => {
                                    if options.device == Device::Gpu {
                                        return Err(EngineError::Inference(format!(
                                            "offload plan resolved to {} but --device gpu was requested; pass a GPU mode or --device cpu/auto",
                                            plan.resolved_mode
                                        )));
                                    }
                                    force_cpu = true;
                                    override_gpu_layers = Some(GpuLayers::Fixed(0));
                                }
                                OffloadMode::GpuRam | OffloadMode::CpuGpu => {
                                    if options.device == Device::Cpu {
                                        return Err(EngineError::Inference(
                                            "--device cpu conflicts with the GPU offload plan; pass --offload-mode cpu/cpu+disk or raise the CPU path".into(),
                                        ));
                                    }
                                    override_gpu_layers = Some(if config.is_moe() {
                                        GpuLayers::Auto
                                    } else if plan.resolved_mode == OffloadMode::GpuRam {
                                        GpuLayers::Fixed(plan.n_gpu_layers)
                                    } else {
                                        GpuLayers::Auto
                                    });
                                }
                                OffloadMode::GpuDisk if paging.is_some() => {
                                    if options.device == Device::Cpu {
                                        return Err(EngineError::Inference(
                                            "--device cpu conflicts with the GPU+disk paged-KV plan".into(),
                                        ));
                                    }
                                    override_gpu_layers = Some(GpuLayers::All);
                                }
                                _ => {}
                            }
                        }
                    }
                    OffloadMode::Cpu | OffloadMode::CpuDisk => {
                        if options.device == Device::Gpu {
                            return Err(EngineError::Inference(format!(
                                "offload mode {} conflicts with --device gpu; use --device auto/cpu or a GPU mode",
                                options.offload_mode
                            )));
                        }
                        force_cpu = true;
                        override_gpu_layers = Some(GpuLayers::Fixed(0));
                    }
                    OffloadMode::CpuGpu => {
                        if options.device == Device::Cpu {
                            return Err(EngineError::Inference(
                                "offload mode cpu+gpu conflicts with --device cpu; use --device auto/gpu".into(),
                            ));
                        }
                        override_gpu_layers = Some(match options.gpu_layers {
                            GpuLayers::Fixed(0) => {
                                return Err(EngineError::Inference(
                                    "offload mode cpu+gpu conflicts with --gpu-layers 0; pass --gpu-layers N (1..n_layer) or auto".into(),
                                ))
                            }
                            GpuLayers::Fixed(n) => GpuLayers::Fixed(n.min(config.n_layer)),
                            _ => GpuLayers::Auto,
                        });
                    }
                    OffloadMode::GpuRam => {
                        if options.device == Device::Cpu {
                            return Err(EngineError::Inference(
                                "offload mode gpu+ram conflicts with --device cpu; use --device auto/gpu".into(),
                            ));
                        }
                        if options.gpu_layers == GpuLayers::Fixed(0) {
                            return Err(EngineError::Inference(
                                "offload mode gpu+ram conflicts with --gpu-layers 0".into(),
                            ));
                        }
                        // MoE GPU modes defer the exact layer count to the
                        // existing cache-aware GPU MoE planner; dense mode
                        // honours the host-RAM-budget-checked suffix.
                        override_gpu_layers = Some(match options.gpu_layers {
                            GpuLayers::Fixed(n) if n > 0 => GpuLayers::Fixed(n.min(config.n_layer)),
                            _ if config.is_moe() => GpuLayers::Auto,
                            _ => GpuLayers::Fixed(plan.n_gpu_layers),
                        });
                    }
                    OffloadMode::Gpu => {
                        if options.device == Device::Cpu {
                            return Err(EngineError::Inference(
                                "offload mode gpu conflicts with --device cpu".into(),
                            ));
                        }
                        if options.gpu_layers == GpuLayers::Fixed(0) {
                            return Err(EngineError::Inference(
                                "offload mode gpu conflicts with --gpu-layers 0".into(),
                            ));
                        }
                        // Full-GPU MoE may attach the host-RAM expert cache
                        // and/or NVMe expert pack as a secondary tier for cache
                        // misses; dense models already rejected both flags
                        // above.
                        override_gpu_layers = Some(GpuLayers::All);
                    }
                    OffloadMode::GpuDisk => {
                        if options.device == Device::Cpu {
                            return Err(EngineError::Inference(
                                "offload mode gpu+disk conflicts with --device cpu".into(),
                            ));
                        }
                        if options.gpu_layers == GpuLayers::Fixed(0) {
                            return Err(EngineError::Inference(
                                "offload mode gpu+disk conflicts with --gpu-layers 0".into(),
                            ));
                        }
                        if config.is_moe() {
                            if options.moe_expert_dir.is_none() {
                                return Err(EngineError::Inference(
                                    "gpu+disk for MoE requires --moe-expert-dir (the on-disk expert record pack used for NVMe expert streaming)".into(),
                                ));
                            }
                            if paging.is_some() {
                                return Err(EngineError::KvPaging(
                                    "MoE models are not supported with paged KV in Phase 1; omit --kv-page-dir".into(),
                                ));
                            }
                            override_gpu_layers = Some(GpuLayers::All);
                        } else {
                            if paging.is_none() {
                                return Err(EngineError::Inference(
                                    "gpu+disk requires --kv-page-dir for dense paged KV".into(),
                                ));
                            }
                            override_gpu_layers = Some(GpuLayers::All);
                        }
                    }
                }
                if let Some(gl) = override_gpu_layers {
                    options.gpu_layers = gl;
                }
                if force_cpu {
                    options.device = Device::Cpu;
                }
                let host_cache_bytes = resolved_host.budget_bytes;
                if config.is_moe()
                    && (options.moe_expert_dir.is_some() || effective_moe_host_mib.unwrap_or(0) > 0)
                {
                    // Tier construction (and any first-use pack build) is
                    // deferred until a CPU/hybrid prefix runner is actually
                    // constructed inside load_backends after backend
                    // validation/GPU initialization.
                    tier_spec = Some(ExpertTierSpec {
                        host_cache_bytes,
                        disk_dir: options.moe_expert_dir.clone(),
                        prefetch_slots,
                    });
                }
                offload_plan = Some(plan);
            }
        }
        let open_vision = |path: &Path| {
            let max_pixels = options.image_max_pixels;
            crate::vision::VisionRuntime::open(path, config.n_embd, &tokenizer, max_pixels)
        };
        let vision_runtime = if let Some(mmproj_path) = options.mmproj.as_deref() {
            if !(minimaxm3 || qwen4exp || glm5_next || muse_glimmer || mimo2 || deepseek_v41) {
                return Err(EngineError::UnsupportedFeature(format!(
                    "vision: image input is supported for {MINIMAXM3_ARCH}, {QWEN4EXP_ARCH}, {GLM5_NEXT_ARCH}, {MUSE_GLIMMER_ARCH}, {MIMO2_ARCH} and {DEEPSEEK_V41_ARCH}, not for '{}'",
                    config.arch
                )));
            }
            Some(open_vision(mmproj_path)?)
        } else if deepseek_v41 && container {
            // The container brings its own tower. Text works without it.
            open_vision(path)
                .map_err(|e| warnings.push(format!("no image input: {e}")))
                .ok()
        } else {
            None
        };
        #[cfg(feature = "gpu")]
        crate::gpu_memory::leave_free(vision_runtime.as_ref().map_or(0, |v| v.tower().gpu_bytes()));
        let mut deepseek_runtime: Option<DeepSeekRuntime> = None;
        let (mut runners, mut backend_label) = if deepseek_v41 {
            let dcfg = deepseek_cfg.as_ref().expect("deepseek config built above");
            let companion = if !extras.no_engram && dcfg.table_attached {
                opened_companion.as_ref()
            } else {
                None
            };
            let (runners, label, runtime) = deepseek_v41_backends(
                &gguf,
                dcfg,
                capacity,
                max_slots,
                extras,
                companion,
                &options,
                Some(path),
                &memory,
                low_memory,
            )?;
            deepseek_runtime = Some(runtime);
            (runners, label)
        } else {
            load_backends(
                &gguf,
                &config,
                capacity,
                max_slots,
                options.device,
                options.gpu_weights,
                options.gpu_layers,
                options.kv_type,
                options.vram_budget_mib,
                paging.as_ref(),
                fingerprint,
                options.moe_expert_cache_mib,
                options.host_expert_cache_mib,
                options.moe_host_cache_mib,
                options.mimo2_prefill_chunk,
                options.moe_expert_format,
                options.moe_fast_path,
                tier_spec.as_ref(),
                &mut offload_tier,
                dense_tier.as_ref(),
                &options,
                &memory,
                low_memory,
            )?
        };
        #[cfg(feature = "gpu")]
        let gpu_draft = match gpu_draft {
            Some(path) => match DraftFile::open(&path)
                .and_then(|file| file.fits(&target).map(|()| file))
                .and_then(|file| RunnerBackend::load_draft(&mut runners, file))
            {
                Ok(()) => Some(path),
                Err(error) => {
                    warnings.push(format!("no guesses by {}: {error}", path.display()));
                    None
                }
            },
            None => None,
        };
        #[cfg(not(feature = "gpu"))]
        let gpu_draft: Option<PathBuf> = None;
        let first = runners.first();
        let lookahead = first.is_some_and(RunnerBackend::supports_lookahead);
        let can_draft = first.is_some_and(RunnerBackend::can_draft);
        match options.speculative {
            SpeculativeMode::Off | SpeculativeMode::Prompt if gpu_draft.is_some() => {}
            _ if gpu_draft.is_some() => mode = SpeculativeMode::Draft,
            SpeculativeMode::Default if can_draft => mode = SpeculativeMode::Mtp,
            SpeculativeMode::Default if lookahead => mode = SpeculativeMode::Prompt,
            SpeculativeMode::Default => mode = SpeculativeMode::Off,
            SpeculativeMode::Auto if can_draft => mode = SpeculativeMode::Mtp,
            SpeculativeMode::Auto | SpeculativeMode::Prompt | SpeculativeMode::Draft
                if !lookahead && !first.is_some_and(RunnerBackend::supports_verify) =>
            {
                warnings.push(format!(
                    "{}: this backend cannot verify drafts; speculative decoding is off",
                    config.arch
                ));
                mode = SpeculativeMode::Off;
            }
            SpeculativeMode::Auto | SpeculativeMode::Draft if lookahead && draft.is_some() => {
                warnings.push(format!(
                    "{}: on the GPU only DFlash models guess; looking up repeated text instead",
                    config.arch
                ));
                mode = SpeculativeMode::Prompt;
            }
            SpeculativeMode::Mtp if !can_draft => {
                return Err(EngineError::InvalidSpeculative(
                    "--speculative mtp needs a model with a next-token prediction block that runs on the GPU (Qwen4)".to_string(),
                ));
            }
            _ => {}
        }
        // Reconcile the analytic plan with the backend that actually loaded
        // (actual GPU layer count, actual MoE pool/upload-ring residency, CPU
        // fallback when Device::Auto finds no GPU adapter).
        if let (Some(plan), Some(geom)) = (offload_plan.take(), offload_geom.as_ref()) {
            let actual_gpu_layers = runners
                .first()
                .map(|r| r.gpu_layers(config.n_layer))
                .unwrap_or(0);
            let moe_residency = runner_moe_residency(&runners);
            let reconciled = crate::offload::reconcile_plan_with_backend(
                geom,
                &plan,
                actual_gpu_layers,
                moe_residency,
                options.moe_expert_dir.is_some(),
                paging.is_some(),
            );
            offload_plan = Some(reconciled);
        }
        if let (Some(tier), Some(plan)) = (&offload_tier, &offload_plan) {
            let st = tier.stats();
            backend_label.push_str(&format!(
                ", offload tier {} (host expert cache {} MiB budget, {} entries / {} used; disk expert tier {}{})",
                plan.resolved_mode,
                st.host.budget_bytes / MIB,
                st.host.entries,
                st.host.used_bytes,
                if st.disk_enabled { "on" } else { "off" },
                if st.pack_built_this_load {
                    ", pack built on this load"
                } else {
                    ""
                }
            ));
        }
        if let Some(dense) = &dense_tier {
            let st = dense.stats();
            if let Some(plan) = offload_plan.as_mut() {
                plan.ram_resident_bytes = plan.ram_resident_bytes.max(st.budget_bytes);
                plan.notes.push(format!(
                    "explicit dense host-RAM LRU tier active: {} MiB budget, {} entries / {} bytes used ({} hits / {} misses)",
                    st.budget_bytes / MIB,
                    st.entries,
                    st.used_bytes,
                    st.hits,
                    st.misses
                ));
            }
            backend_label.push_str(&format!(
                ", dense host tier (RAM LRU {} MiB budget, {} entries / {} used)",
                st.budget_bytes / MIB,
                st.entries,
                st.used_bytes
            ));
        }
        if let (Some(summary), Some(runtime)) =
            (deepseek_summary.as_mut(), deepseek_runtime.as_ref())
        {
            summary.engram_cache_mib = runtime.engram_cache_mib;
            summary.engram_cache_rows = runtime.engram_cache_rows;
            summary.engram_disabled = runtime.engram_disabled;
            summary.expert_cache_mib = runtime.expert_cache_mib;
            summary.expert_execution = if let Some(g) = runtime.gpu_summary.as_ref() {
                if g.host_expert_cache_slots > 0 {
                    format!(
                        "wgpu hybrid: dense weights and hot experts on the GPU, other experts on the CPU from a host tier of {} experts ({} MiB); Engram table host gather",
                        g.host_expert_cache_slots, g.host_expert_cache_bytes / MIB
                    )
                } else {
                    "wgpu hybrid: dense weights on the GPU, routed experts streamed to it from the mapped file; Engram table host gather".to_string()
                }
            } else {
                "mmap demand paging (expert cache deferred in v1)".to_string()
            };
            summary.prefill_chunk = runtime.prefill_chunk;
            summary.expert_io_threads = runtime.expert_io_threads;
            if runtime.engram_seeded_rows > 0 {
                warnings.push(format!(
                    "deepseek_v41: Engram hot-row cache holds {} rows ({} MiB budget, {} seeded hottest-first from hot_profile)",
                    runtime.engram_cache_rows,
                    runtime.engram_cache_mib,
                    runtime.engram_seeded_rows
                ));
            } else if !runtime.engram_disabled && runtime.engram_cache_mib > 0 {
                warnings.push(format!(
                    "deepseek_v41: Engram hot-row cache budget {} MiB enabled ({} rows capacity) without hot_profile seeding",
                    runtime.engram_cache_mib, runtime.engram_cache_rows
                ));
            }
        }
        #[cfg(feature = "gpu")]
        let qwen4exp_summary = {
            let mut summary = qwen4exp_summary;
            if let Some(s) = summary.as_mut() {
                if let Some(layout) = runners.first().and_then(|r| r.qwen4exp_gpu_layout()) {
                    s.gpu = Some(layout);
                }
            }
            summary
        };
        #[cfg(feature = "gpu")]
        let glm5_next_summary = {
            let mut summary = glm5_next_summary;
            if let Some(s) = summary.as_mut() {
                if let Some(layout) = runners.first().and_then(|r| r.glm5_gpu_layout()) {
                    s.gpu = Some(layout);
                }
            }
            summary
        };
        #[cfg(feature = "gpu")]
        let muse_glimmer_summary = {
            let mut summary = muse_glimmer_summary;
            if let Some(s) = summary.as_mut() {
                if let Some(layout) = runners.first().and_then(|r| r.muse_glimmer_gpu_summary()) {
                    s.gpu = Some(layout);
                }
            }
            summary
        };
        #[cfg(feature = "gpu")]
        let paging_shared = if paging_requested {
            runners.iter().find_map(|r| r.paging_shared())
        } else {
            None
        };
        #[cfg(feature = "gpu")]
        let moe_shared = if config.is_moe() {
            runners.iter().find_map(|r| r.moe_shared())
        } else {
            None
        };
        let slot_count = runners.len();
        // From here on the capacity is the limit of the context.
        let reserved = capacity;
        let capacity = if runners.iter().all(RunnerBackend::can_resize) {
            context_limit
        } else {
            reserved
        };
        let kv_cache_bytes = runners[0].kv_bytes();
        let (host_state_bytes_per_slot, vram_state_bytes_per_slot) = runners[0].kv_split_bytes();
        let snapshot_backend = runners[0].snapshot_backend();
        let snapshot_cpu_layers = runners[0].snapshot_cpu_layers();
        let kv_type = runners[0].kv_type();
        let kv_label = runners[0].kv_label();
        #[cfg(feature = "gpu")]
        let mimo2_gpu = runners.iter().find_map(|r| r.mimo2_gpu_summary());
        #[cfg(not(feature = "gpu"))]
        let mimo2_gpu: Option<Mimo2GpuSummary> = None;

        let tokenizer_kind = match tokenizer.kind() {
            ModelKind::Bpe => "gpt2",
            ModelKind::SentencePiece => "llama",
        }
        .to_string();
        let vision_summary = vision_runtime.as_ref().map(|v| v.summary().clone());
        let host_cache_bytes = if let Some(runtime) = deepseek_runtime.as_ref() {
            runtime.expert_cache_mib.saturating_mul(MIB)
                + if runtime.engram_disabled {
                    0
                } else {
                    runtime.engram_cache_mib.saturating_mul(MIB)
                }
        } else if let Some(summary) = mimo2_gpu.as_ref() {
            summary.host_expert_cache_bytes
        } else if let Some(summary) = glm5_next_summary.as_ref() {
            summary
                .gpu
                .as_ref()
                .map(|g| g.host_expert_cache_bytes)
                .unwrap_or(0)
        } else if let Some(summary) = minimaxm3_summary.as_ref() {
            summary.expert_cache_mib.saturating_mul(MIB)
        } else if let Some(tier) = offload_tier.as_ref() {
            tier.stats().host.budget_bytes
        } else {
            0
        };
        let gpu_active = backend_label.starts_with("gpu") || backend_label.starts_with("hybrid");
        #[cfg(feature = "gpu")]
        if let Some(vision) = vision_runtime.as_ref().filter(|_| gpu_active) {
            vision.tower().use_gpu();
        }
        // Default VRAM budgets of the backends, whose own constants do not exist
        // without the GPU feature.
        let base_vram_mib = if muse_glimmer || qwen4exp_summary.is_some() {
            15_360
        } else if deepseek_runtime.is_some() {
            14_336
        } else if !config.is_moe() && !has_own_runner(&gguf) {
            DEFAULT_DENSE_VRAM_BUDGET_MIB
        } else {
            12_288
        };
        let vram_budget_bytes = if gpu_active {
            options
                .vram_budget_mib
                .unwrap_or_else(|| default_vram_budget_mib_for(&memory, base_vram_mib, low_memory))
                .saturating_mul(MIB)
        } else {
            0
        };
        let host_state_bytes_per_slot = host_state_bytes_per_slot as u64;
        let vram_state_bytes_per_slot = vram_state_bytes_per_slot as u64;
        let host_state_bytes = host_state_bytes_per_slot.saturating_mul(slot_count as u64);
        let estimated_host_ram_bytes = host_state_bytes.saturating_add(host_cache_bytes);
        let memory_plan = MemoryPlan {
            total_ram_bytes: memory.total_bytes(),
            available_ram_bytes: memory.available_bytes(),
            low_memory,
            slots: slot_count,
            state_bytes_per_slot: kv_cache_bytes as u64,
            host_state_bytes_per_slot,
            vram_state_bytes_per_slot,
            host_state_bytes,
            vram_state_bytes: vram_state_bytes_per_slot.saturating_mul(slot_count as u64),
            host_cache_bytes,
            materialize_budget_bytes,
            estimated_host_ram_bytes,
            vram_budget_bytes,
            estimated_vram_bytes: vram_budget_bytes,
            disk_bytes: file_size,
        };
        let info = ModelInfo {
            name: config.name.clone(),
            architecture: config.arch.clone(),
            path: path.display().to_string(),
            n_params: stats.n_params,
            n_vocab: config.n_vocab,
            n_embd: config.n_embd,
            n_layer: config.n_layer,
            n_head: config.n_head,
            n_head_kv: config.n_head_kv,
            key_length: config.key_len,
            value_length: config.value_len,
            n_ff: config.n_ff,
            n_expert: config.n_expert,
            n_expert_used: config.n_expert_used,
            is_moe: config.is_moe(),
            context_length: config.context_length,
            context_capacity: capacity,
            context_reserved: reserved,
            rope_freq_base: config.rope_freq_base,
            rope_dim: config.rope_dim,
            rope_scaling: config.rope_scaling.kind().to_string(),
            rms_eps: config.rms_eps,
            file_type: config.file_type,
            quantization: stats.quantization,
            tensor_bytes: stats.tensor_bytes,
            file_bytes: file_size,
            kv_cache_bytes,
            tokenizer_kind,
            tokenizer_pre: tokenizer.pre_type().to_string(),
            chat_template: chat_template.is_some(),
            backend: backend_label,
            max_slots: slot_count,
            kv_type: kv_label,
            speculative: mode.as_str().to_string(),
            draft_model: match (&draft, &gpu_draft) {
                (Some(draft), _) => Some(draft.path.clone()),
                (None, Some(path)) => Some(path.display().to_string()),
                (None, None) => None,
            },
            draft_max: options.draft_max,
            qwen4exp: qwen4exp_summary,
            muse_glimmer: muse_glimmer_summary,
            minimaxm3: minimaxm3_summary,
            mimo2: mimo2_summary,
            mimo2_gpu,
            glm5_next: glm5_next_summary,
            deepseek_v41: deepseek_summary,
            deepseek_v41_gpu: deepseek_runtime
                .as_ref()
                .and_then(|runtime| runtime.gpu_summary.clone()),
            format: format_label,
            warnings,
            offload: offload_plan.clone(),
            vision: vision_summary,
            memory: Some(memory_plan),
        };
        let (kept, kept_warning) =
            open_kept(&options, &mut runners[0], fingerprint, &HostMemory::query());
        let image_token = vision_runtime.as_ref().map(|v| v.image_token_id());
        let parking = Arc::new(Parking::new(kept.with_image_token(image_token)));
        let slots: Vec<Arc<Mutex<RunnerBackend>>> = runners
            .into_iter()
            .map(|runner| Arc::new(Mutex::new(runner)))
            .collect();
        let pool = Arc::new(Mutex::new(SlotPool {
            free: (0..slot_count).collect(),
            busy: vec![false; slot_count],
            cache_tokens: vec![Vec::new(); slot_count],
            persisted_tokens: vec![None; slot_count],
            draining: vec![false; slot_count],
            jobs: VecDeque::new(),
            active_job: None,
            shutdown: false,
            clearing: false,
            clear_epoch: 0,
            sync_persist_inflight: 0,
            worker_exited: false,
            unkept: vec![None; slot_count],
            copying: None,
            #[cfg(test)]
            acquire_waiters: 0,
            #[cfg(test)]
            reserve_waiters: 0,
            #[cfg(test)]
            flush_waiters: 0,
            #[cfg(test)]
            clear_waiters: 0,
        }));
        let pool_cv = Arc::new(Condvar::new());
        let warnings = Arc::new(Mutex::new(Vec::from_iter(kept_warning)));
        let persistence = match (&options.prompt_cache_dir, options.prompt_cache) {
            (Some(dir), true) => {
                let context = Arc::new(PersistenceContext {
                    slots: slots.clone(),
                    pool: Arc::clone(&pool),
                    pool_cv: Arc::clone(&pool_cv),
                    warnings: Arc::clone(&warnings),
                    config: config.clone(),
                    capacity,
                    fingerprint,
                    dir: dir.clone(),
                    #[cfg(test)]
                    hooks: Mutex::new(PersistenceTestHooks::default()),
                });
                let worker_context = Arc::clone(&context);
                #[cfg(test)]
                let force_spawn_failure =
                    FORCE_PERSISTENCE_WORKER_SPAWN_FAILURE.with(|flag| flag.replace(false));
                #[cfg(not(test))]
                let force_spawn_failure = false;
                let spawn_result = if force_spawn_failure {
                    Err(std::io::Error::other(
                        "injected persistence worker spawn failure",
                    ))
                } else {
                    std::thread::Builder::new()
                        .name("loki-autosave".to_string())
                        .spawn(move || persistence_worker_loop(worker_context))
                };
                match spawn_result {
                    Ok(handle) => Some(PersistenceWorker {
                        context,
                        handle: Some(handle),
                    }),
                    Err(e) => {
                        warn_sink(
                            &warnings,
                            format!(
                                "failed to start prompt-cache persistence worker: {e}; falling back to synchronous saves"
                            ),
                        );
                        None
                    }
                }
            }
            _ => None,
        };
        let keeper = options.disk_cache.as_ref().and_then(|disk| {
            Keeper::start(&slots, &pool, &pool_cv, &parking, &warnings, disk.worth)
        });
        let keep_host_guard = offload_tier.is_some() || dense_tier.is_some();
        let inner = Inner {
            slots,
            pool,
            pool_cv,
            prompt_cache: options.prompt_cache,
            capacity,
            reserved,
            fingerprint,
            prompt_cache_dir: options.prompt_cache_dir.clone(),
            parking,
            keeper,
            warnings,
            tokenizer,
            config,
            snapshot_backend,
            snapshot_cpu_layers,
            kv_type,
            chat_template,
            info,
            speculative: mode,
            draft_max: options.draft_max,
            draft,
            persistence,
            #[cfg(test)]
            waiter_cv: Condvar::new(),
            #[cfg(test)]
            sync_persist_hook: Mutex::new(None),
            #[cfg(test)]
            clear_hook: Mutex::new(None),
            #[cfg(test)]
            clear_after_wipe_hook: Mutex::new(None),
            #[cfg(test)]
            reserve_wake_hook: Mutex::new(None),
            #[cfg(test)]
            restore_apply_hook: Mutex::new(None),
            #[cfg(feature = "gpu")]
            paging: paging_shared,
            #[cfg(feature = "gpu")]
            moe_shared,
            offload_tier,
            vision: vision_runtime,
            _host_budget_guard: if keep_host_guard {
                host_budget_guard
            } else {
                None
            },
            dense_tier,
            #[cfg(feature = "gpu")]
            _release: crate::gpu::DeviceRelease,
        };
        #[cfg(feature = "gpu")]
        crate::gpu::submit_uploads();
        let engine = Self {
            inner: Arc::new(inner),
        };
        engine.load_persisted_slots();
        Ok(engine)
    }

    /// Best-effort startup load of auto-persisted slot snapshots. Missing
    /// files are ignored silently; corrupt or mismatched files produce a
    /// recorded warning and leave the slot empty instead of failing startup.
    fn load_persisted_slots(&self) {
        let Some(dir) = self.inner.prompt_cache_dir.clone() else {
            return;
        };
        if !self.inner.prompt_cache {
            return;
        }
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.inner.warn(format!(
                "failed to create prompt cache directory '{}': {e}",
                dir.display()
            ));
            return;
        }
        for slot in 0..self.inner.slots.len() {
            let path = slot_cache::auto_cache_path(&dir, self.inner.fingerprint, slot);
            if !path.exists() {
                // No auto-persist file: the slot's on-disk state is known to be empty.
                let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
                pool.persisted_tokens[slot] = Some(Vec::new());
                continue;
            }
            let mut runner = self.inner.slots[slot]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match restore_snapshot_into(&self.inner, &mut runner, &path) {
                Ok((_, tokens)) => {
                    let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
                    pool.cache_tokens[slot] = tokens.clone();
                    pool.persisted_tokens[slot] = Some(tokens);
                }
                Err(failure) => {
                    if failure.slot_invalidated {
                        runner.reset();
                    }
                    drop(runner);
                    self.inner.warn(format!(
                        "ignoring prompt cache '{}': {}",
                        path.display(),
                        failure.error
                    ));
                    // The file is corrupt/mismatched or the backend invalidated the slot; mark
                    // on-disk state unknown so the next slot drop rewrites or removes it.
                    let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
                    if failure.slot_invalidated {
                        pool.cache_tokens[slot].clear();
                    }
                    pool.persisted_tokens[slot] = None;
                }
            }
        }
    }

    /// Snapshot of paged / streamed KV cache statistics, if KV paging is
    /// enabled for this engine.
    pub fn kv_paging_stats(&self) -> Option<KvPagingStats> {
        #[cfg(feature = "gpu")]
        {
            self.inner.paging.as_ref().and_then(|s| s.paged_stats())
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// Snapshot of GPU MoE expert-cache statistics, if this engine runs GPU
    /// MoE. Includes a `poisoned` message after a pack/upload failure.
    pub fn moe_cache_stats(&self) -> Option<crate::MoeCacheStats> {
        #[cfg(feature = "gpu")]
        {
            self.inner
                .moe_shared
                .as_ref()
                .and_then(|s| s.moe_cache_stats())
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// Snapshot of GPU MoE throughput/performance counters, if this engine
    /// runs GPU MoE. Event counts are always collected; host stage nanosecond
    /// timers are populated only when `LOKI_MOE_PROFILE` is enabled.
    pub fn moe_perf_stats(&self) -> Option<crate::MoePerfStats> {
        #[cfg(feature = "gpu")]
        {
            self.inner
                .moe_shared
                .as_ref()
                .and_then(|s| s.moe_perf_stats())
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// Snapshot of the unified offload plan recorded at load time.
    pub fn offload_plan(&self) -> Option<&TierPlan> {
        self.inner.info.offload.as_ref()
    }

    /// Snapshot of the host-RAM/disk routed-expert tier counters, if the
    /// standard CPU/hybrid MoE backend is using the tier.
    pub fn expert_tier_stats(&self) -> Option<crate::ExpertTierStats> {
        self.inner.offload_tier.as_ref().map(|t| t.stats())
    }

    /// Snapshot of the explicit dense host-RAM LRU tier counters, when dense
    /// `gpu+ram`/`cpu+disk` (or `--low-memory`) enabled the tier.
    pub fn dense_tier_stats(&self) -> Option<crate::DenseTierStats> {
        self.inner.dense_tier.as_ref().map(|t| t.stats())
    }

    /// Wait until every queued or in-flight background prompt-cache autosave
    /// job has finished and every slot reserved for persistence has been
    /// released. Returns immediately when automatic persistence is not
    /// configured.
    ///
    /// Autosave runs asynchronously after a request completes, so auto-persist
    /// snapshot files are eventually consistent: they are guaranteed to reflect
    /// every completed request once this method returns or once the engine is
    /// dropped. Individual snapshot write failures are recorded via
    /// [`persistence_warnings`](Self::persistence_warnings) and do not fail
    /// this call; `Err` is returned when the persistence worker terminated
    /// unexpectedly (any reserved slots are recovered first).
    pub fn flush_persistence(&self) -> Result<(), EngineError> {
        if self.inner.persistence.is_none() {
            return Ok(());
        }
        let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let worker_finished = !self.inner.persistence_worker_alive(&pool);
            if worker_finished {
                // Never wedge the engine on a dead worker: release every reserved slot and
                // mark their on-disk state unknown so the next completion retries.
                let recovered = self.inner.recover_dead_persistence_locked(&mut pool);
                drop(pool);
                let message = if recovered.is_empty() {
                    "prompt-cache persistence worker stopped unexpectedly".to_string()
                } else {
                    format!(
                        "prompt-cache persistence worker stopped unexpectedly; recovered slots {recovered:?}"
                    )
                };
                self.inner.warn(message.clone());
                self.inner.pool_cv.notify_all();
                return Err(EngineError::Inference(message));
            }
            if pool.jobs.is_empty() && pool.active_job.is_none() {
                return Ok(());
            }
            #[cfg(test)]
            {
                pool.flush_waiters += 1;
                self.inner.waiter_cv.notify_all();
            }
            pool = self
                .inner
                .pool_cv
                .wait(pool)
                .unwrap_or_else(|e| e.into_inner());
            #[cfg(test)]
            {
                pool.flush_waiters -= 1;
                self.inner.waiter_cv.notify_all();
            }
        }
    }

    /// Warnings recorded while loading or persisting automatic prompt-cache
    /// files (for example corrupt/mismatched snapshots ignored at startup or
    /// background autosave write failures).
    pub fn persistence_warnings(&self) -> Vec<String> {
        self.inner
            .warnings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Effective speculative decoding mode configured for this engine
    /// (`off`, `prompt` or `draft`).
    pub fn speculative_mode(&self) -> SpeculativeMode {
        self.inner.speculative
    }

    /// Maximum draft tokens proposed per speculative round.
    pub fn draft_max(&self) -> usize {
        self.inner.draft_max
    }

    /// Per-slot busy/cache status (used by `/slots`).
    pub fn slot_statuses(&self) -> Vec<SlotStatus> {
        let pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        (0..self.inner.slots.len())
            .map(|i| SlotStatus {
                id: i,
                busy: pool.busy[i] && pool.copying != Some(i),
                cached_tokens: pool.cache_tokens[i].len(),
            })
            .collect()
    }

    /// Handles to this model: the memory is free again when the last one is dropped.
    pub fn handles(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    /// Write what was read to the disk without waiting for a pause, see
    /// [`EngineOptions::disk_cache`]. Call it before the program ends if handles to this
    /// model may be left.
    pub fn keep_now(&self) {
        if let Some(keeper) = &self.inner.keeper {
            keeper.keep_now();
        }
    }

    /// Prompt tokens per second, once it has read a prompt.
    pub fn reading_speed(&self) -> Option<f64> {
        self.inner.parking.speed()
    }

    /// Conversations that wait in the main memory for a slot.
    pub fn parked(&self) -> crate::parking::ParkedStats {
        self.inner.parking.stats()
    }

    /// Number of concurrent sequence slots.
    pub fn max_slots(&self) -> usize {
        self.inner.slots.len()
    }

    /// Forget every cached prompt prefix. Call while no request is running
    /// (the serve `/v1/cache/clear` endpoint serializes this against request
    /// admission).
    ///
    /// When automatic prompt-cache persistence is configured, queued background
    /// autosave jobs are canceled, a clearing epoch prevents request completions
    /// from enqueueing old-epoch jobs or resurrecting files, an in-flight
    /// snapshot (or request-thread synchronous fallback write) is awaited, and
    /// the on-disk auto-persist snapshot files for this model are removed so a
    /// restart does not resurrect cleared caches. A request completing while
    /// clearing skips persistence and has its cache cleared by the final epoch
    /// pass. Concurrent direct callers serialize on the clearing epoch; the final wipe and
    /// `clearing = false` are atomic under the same pool lock, and a monotonic clear generation
    /// prevents slot operations from requeueing old-epoch autosaves after a clear starts or
    /// finishes. The epoch is also released by an RAII guard if the clear panics.
    pub fn clear_prompt_cache(&self) {
        self.inner.parking.kept.clear();
        if self.inner.persistence.is_none() && self.inner.prompt_cache_dir.is_none() {
            let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
            for tokens in pool.cache_tokens.iter_mut() {
                tokens.clear();
            }
            drop(pool);
            self.inner.pool_cv.notify_all();
            return;
        }
        // Declared before every pool guard so on unwind the pool guard drops first, then the
        // guard can lock the pool and release the clearing epoch without deadlocking.
        let mut clearing_guard = ClearingGuard {
            inner: &self.inner,
            armed: false,
        };
        let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        // Serialize concurrent direct clear callers: only one may own the clearing epoch.
        while pool.clearing {
            #[cfg(test)]
            {
                pool.clear_waiters += 1;
                self.inner.waiter_cv.notify_all();
            }
            pool = self
                .inner
                .pool_cv
                .wait(pool)
                .unwrap_or_else(|e| e.into_inner());
            #[cfg(test)]
            {
                pool.clear_waiters -= 1;
                self.inner.waiter_cv.notify_all();
            }
        }
        // Enter the clearing epoch under the pool mutex: request completions that finish
        // during clearing must not enqueue new old-epoch autosave jobs. Increment the clear
        // generation so slot operations that reserved before this clear cannot requeue a
        // canceled old-epoch autosave after the clear starts/finishes.
        pool.clearing = true;
        pool.clear_epoch = pool.clear_epoch.wrapping_add(1);
        clearing_guard.armed = true;
        // Cancel queued jobs that have not started and hand their slots back to the free
        // list; the stale auto files are removed below. New requests admitted while clearing
        // run normally but their completions skip persistence until the epoch ends.
        let canceled: Vec<usize> = pool.jobs.drain(..).map(|job| job.slot).collect();
        let mut released = false;
        for slot in canceled {
            if pool.draining[slot] {
                pool.draining[slot] = false;
                pool.busy[slot] = false;
                if !pool.free.contains(&slot) {
                    pool.free.push(slot);
                }
                released = true;
            }
        }
        if released {
            self.inner.pool_cv.notify_all();
        }
        let mut recovered = Vec::new();
        // Wait for an in-flight autosave job (if any), the queue to empty, and any request-thread
        // synchronous fallback write to finish. The clearing flag prevents new jobs from being
        // enqueued, so this drains monotonically.
        loop {
            if pool_has_persistence_work(&pool) && !self.inner.persistence_worker_alive(&pool) {
                recovered.extend(self.inner.recover_dead_persistence_locked(&mut pool));
            }
            if pool.jobs.is_empty() && pool.active_job.is_none() && pool.sync_persist_inflight == 0
            {
                break;
            }
            #[cfg(test)]
            {
                pool.clear_waiters += 1;
                self.inner.waiter_cv.notify_all();
            }
            pool = self
                .inner
                .pool_cv
                .wait(pool)
                .unwrap_or_else(|e| e.into_inner());
            #[cfg(test)]
            {
                pool.clear_waiters -= 1;
                self.inner.waiter_cv.notify_all();
            }
        }
        for tokens in pool.cache_tokens.iter_mut() {
            tokens.clear();
        }
        drop(pool);
        if !recovered.is_empty() {
            self.inner.warn(format!(
                "prompt-cache persistence worker stopped unexpectedly; recovered slots {recovered:?}"
            ));
        }
        #[cfg(test)]
        self.inner.call_clear_hook();
        let mut removal_results = Vec::new();
        if let Some(dir) = &self.inner.prompt_cache_dir {
            for slot in 0..self.inner.slots.len() {
                let path = slot_cache::auto_cache_path(dir, self.inner.fingerprint, slot);
                let removed = slot_cache::remove_snapshot_file(&path);
                if let Err(e) = &removed {
                    self.inner.warn(format!(
                        "failed to remove prompt cache '{}': {e}",
                        path.display()
                    ));
                }
                removal_results.push(removed);
            }
        }
        // Final epoch pass under the pool mutex: apply removal tracking and wipe any cache
        // tokens written by completions during clearing. End the clearing epoch under this
        // same lock so a slot completion/restore can never observe `clearing == true` after
        // the wipe and commit cache tokens that survive clear; `ClearingGuard`'s Drop still
        // resets the flag on any earlier unwind.
        let mut pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        for (slot, removed) in removal_results.into_iter().enumerate() {
            pool.persisted_tokens[slot] = if removed.is_ok() {
                Some(Vec::new())
            } else {
                None
            };
        }
        for tokens in pool.cache_tokens.iter_mut() {
            tokens.clear();
        }
        clearing_guard.disarm_locked(&mut pool);
        drop(pool);
        self.inner.pool_cv.notify_all();
        #[cfg(test)]
        self.inner.call_clear_after_wipe_hook();
        drop(clearing_guard);
    }

    /// Save an idle slot's cached token prefix and KV rows to `path` in the
    /// versioned, checksummed snapshot format (`LOKI-KV1`).
    ///
    /// If the slot is draining for a background autosave, this waits for that
    /// queued/in-flight autosave to finish first (preserving completed-request
    /// persistence) instead of canceling it, then captures the same latest
    /// completed state. Because the worker releases the slot to the shared free
    /// list and wakes all waiters, another request may claim the slot first, in
    /// which case this returns [`EngineError::SlotBusy`]. Returns
    /// [`EngineError::SlotBusy`] while a request owns the slot,
    /// [`EngineError::SlotCacheEmpty`] when the slot has no cached tokens, and
    /// [`EngineError::SnapshotIo`] on filesystem errors. The write is atomic
    /// (temp file + fsync + rename) and parent directories are created.
    pub fn save_slot_to(
        &self,
        slot_id: usize,
        path: &Path,
    ) -> Result<SlotSnapshotInfo, EngineError> {
        let mut op = SlotOpGuard::reserve(&self.inner, slot_id, ReserveMode::WaitPersistence)?;
        let tokens = {
            let pool = self.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.cache_tokens[slot_id].clone()
        };
        if tokens.is_empty() {
            // `op` drops here and releases the slot without modifying the cache.
            return Err(EngineError::SlotCacheEmpty { slot: slot_id });
        }
        let (header, file_len) = write_slot_snapshot(
            &self.inner.config,
            self.inner.capacity,
            self.inner.fingerprint,
            op.runner(),
            &tokens,
            path,
        )?;
        op.commit(None, None);
        Ok(slot_snapshot_info(&header, file_len))
    }

    /// Restore a snapshot file created by [`Engine::save_slot_to`] (or the
    /// automatic persistence writer) into an idle slot. The slot's KV cache
    /// rows and position are replaced, and its cached token prefix is set to
    /// the snapshot's tokens so subsequent matching prompts reuse the prefix.
    ///
    /// Validation (model fingerprint, backend kind, KV type, layer split,
    /// dimensions, token count vs. capacity, token ids, payload length,
    /// checksum) completes before reserving the slot or touching any pending
    /// autosave job; validation errors leave the slot's cached state and queued
    /// autosave untouched. On success, a queued autosave is canceled (or an
    /// in-flight one awaited), the slot's auto-persist file is removed so a
    /// restart cannot resurrect pre-restore cache, and the on-disk state is
    /// marked known-empty/unknown (the next completed request writes a fresh
    /// auto snapshot). A draining autosave slot is allowed through validation
    /// and superseded; after the worker releases the slot to the shared free list
    /// and wakes waiters, another request may claim it first, so this can still
    /// return [`EngineError::SlotBusy`]. Once backend restore starts, a failure
    /// can invalidate backend state (for example a paged container write failure):
    /// the backend resets its position to 0, this method clears the slot's cached
    /// tokens and marks the on-disk auto-persist state unknown, and the slot
    /// remains usable for a fresh prefill on the next request. A failure before
    /// backend mutation (slot_invalidated=false) leaves the slot state unchanged
    /// and requeues any queued autosave canceled by the supersede attempt, unless
    /// a clear claimed a new clearing epoch in the meantime.
    pub fn restore_slot_from(
        &self,
        slot_id: usize,
        path: &Path,
    ) -> Result<SlotSnapshotInfo, EngineError> {
        precheck_slot_idle(&self.inner, slot_id)?;
        let validated =
            validate_snapshot_file(&self.inner, path).map_err(|failure| failure.error)?;
        let mut op = SlotOpGuard::reserve(&self.inner, slot_id, ReserveMode::Supersede)?;
        let apply_result = {
            #[cfg(test)]
            {
                match self.inner.call_restore_apply_hook(slot_id) {
                    Some(Ok(())) => Ok(()),
                    Some(Err(error)) => Err(RestoreKvFailure {
                        error,
                        slot_invalidated: false,
                    }),
                    None => apply_validated_snapshot(op.runner(), &validated),
                }
            }
            #[cfg(not(test))]
            {
                apply_validated_snapshot(op.runner(), &validated)
            }
        };
        match apply_result {
            Ok(()) => {
                // A successful manual restore supersedes the slot's auto-persist file:
                // remove it so a restart cannot resurrect the pre-restore prefix. The next
                // completed request writes a fresh auto snapshot.
                let persisted_update = if let Some(dir) = &self.inner.prompt_cache_dir {
                    let auto_path =
                        slot_cache::auto_cache_path(dir, self.inner.fingerprint, slot_id);
                    let removed = slot_cache::remove_snapshot_file(&auto_path);
                    if let Err(e) = &removed {
                        self.inner.warn(format!(
                            "failed to remove stale prompt cache '{}': {e}",
                            auto_path.display()
                        ));
                    }
                    Some(if removed.is_ok() {
                        Some(Vec::new())
                    } else {
                        None
                    })
                } else {
                    None
                };
                op.commit(Some(validated.tokens), persisted_update);
                Ok(validated.info)
            }
            Err(failure) => {
                if failure.slot_invalidated {
                    // Backend pages were invalidated mid-restore: clear the cached token prefix
                    // and persisted tracking so the next request cannot reuse stale tokens.
                    op.commit(Some(Vec::new()), Some(None));
                } else {
                    // Slot state is unchanged: requeue any queued autosave canceled by
                    // `Supersede` so completed-request persistence is not lost.
                    op.requeue_previous_persistence();
                }
                Err(failure.error)
            }
        }
    }

    /// Clear one idle slot's cached KV state (position reset to 0 and cached
    /// tokens cleared). If automatic persistence is configured, the slot's
    /// auto-persist file is removed as well. Manual snapshot files under
    /// `--slot-save-path` are unaffected.
    pub fn erase_slot_cache(&self, slot_id: usize) -> Result<(), EngineError> {
        let mut op = SlotOpGuard::reserve(&self.inner, slot_id, ReserveMode::Supersede)?;
        op.runner().reset();
        let mut result = Ok(());
        let mut persisted_update = None;
        if let Some(dir) = &self.inner.prompt_cache_dir {
            let path = slot_cache::auto_cache_path(dir, self.inner.fingerprint, slot_id);
            result = slot_cache::remove_snapshot_file(&path);
            // The in-memory cache is empty regardless of the unlink result; the on-disk state
            // is known empty only when removal succeeded (a missing file counts as removed).
            persisted_update = Some(if result.is_ok() {
                Some(Vec::new())
            } else {
                None
            });
        }
        op.commit(Some(Vec::new()), persisted_update);
        result
    }

    pub fn info(&self) -> &ModelInfo {
        &self.inner.info
    }

    pub fn config(&self) -> &ModelConfig {
        &self.inner.config
    }

    /// The longest context that this model gets by default, and the positions of
    /// it whose memory is reserved from the start.
    pub fn default_context(&self) -> (usize, usize) {
        let trained = self.inner.config.context_length;
        let slot = self.inner.slots[0]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let reserved = match &*slot {
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(_) => QWEN4EXP_RESERVED_CONTEXT,
            RunnerBackend::Qwen4Exp(_) => QWEN4EXP_RESERVED_CONTEXT,
            _ => DEFAULT_CONTEXT_CAP,
        };
        let reserved = reserved.min(trained);
        if slot.can_resize() {
            (trained, reserved)
        } else {
            (reserved, reserved)
        }
    }

    /// KV-cache size estimate for `capacity` positions. For `qwen4exp` this
    /// includes the recurrent gated-delta and indexer state; for `mimo2` it
    /// includes the full-attention rows and sliding-window rings; for
    /// `glm5-next` it includes the KDA recurrent/latent/indexer state.
    pub fn kv_cache_bytes_at(&self, capacity: usize, kv_type: KvCacheType) -> Option<usize> {
        let slot = self
            .inner
            .slots
            .first()?
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match &*slot {
            RunnerBackend::Qwen4Exp(r) => Some(r.state_bytes_at(capacity)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Qwen4ExpGpu(r) => Some(r.state_bytes_at(capacity)),
            RunnerBackend::MuseGlimmer(r) => Some(r.state_bytes_at(capacity)),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerGpu(r) => Some(r.kv_bytes_at(capacity)),
            #[cfg(feature = "gpu")]
            RunnerBackend::MuseGlimmerHybrid(r) => Some(r.kv_bytes_at(capacity)),
            RunnerBackend::MinimaxM3(r) => Some(r.state_bytes_at(capacity)),
            RunnerBackend::Mimo2(r) => Some(r.state_bytes_at(capacity)),
            RunnerBackend::DeepSeekV41(r) => Some(r.state_bytes_at(capacity)),
            #[cfg(feature = "gpu")]
            RunnerBackend::DeepSeekV41Gpu(r) => Some(r.state_bytes_at(capacity)),
            RunnerBackend::Glm5Next(r) => Some(r.state_bytes_at(capacity)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextGpu(r) => Some(r.state_bytes_at(capacity)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Glm5NextHybrid(r) => Some(r.state_bytes_at(capacity)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Gpu(r) => Some(r.kv_bytes_at(capacity)),
            #[cfg(feature = "gpu")]
            RunnerBackend::Mimo2Hybrid(r) => Some(r.kv_bytes_at(capacity)),
            _ => self
                .inner
                .config
                .kv_cache_bytes(capacity, self.inner.config.n_layer, kv_type),
        }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.inner.tokenizer
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.inner.chat_template.as_deref()
    }

    /// Tokenize text. Special tokens in `text` are recognized; BOS is optional.
    pub fn tokenize(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.inner
            .tokenizer
            .encode_with_flags(text, true, add_bos, false)
    }

    pub fn detokenize(&self, ids: &[u32], skip_special: bool) -> Result<String, EngineError> {
        for &id in ids {
            if id as usize >= self.inner.config.n_vocab {
                return Err(EngineError::InvalidToken(id));
            }
        }
        Ok(self.inner.tokenizer.decode(ids, skip_special))
    }

    /// Render chat messages using the model's embedded template (or ChatML fallback).
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        opts: &ChatOptions,
    ) -> Result<String, EngineError> {
        Ok(self.render_chat_for_generation(messages, opts)?.prompt)
    }

    /// Render chat messages and report whether generation starts inside an
    /// open reasoning block (thinking-capable templates whose rendered
    /// generation prompt ends with an open reasoning tag). Use this in chat
    /// paths so raw completion prompts are never treated as chat headers.
    pub fn render_chat_for_generation(
        &self,
        messages: &[ChatMessage],
        opts: &ChatOptions,
    ) -> Result<crate::chat::RenderedChat, EngineError> {
        let separated = self
            .inner
            .vision
            .as_ref()
            .and_then(|vision| vision.separate_images(messages));
        let prompt = render_chat_template(
            self.inner.chat_template.as_deref(),
            &self.inner.tokenizer,
            separated.as_deref().unwrap_or(messages),
            opts,
        )?;
        let starts_in_reasoning =
            crate::chat::rendered_chat_starts_in_reasoning(&prompt, opts.add_generation_prompt);
        Ok(crate::chat::RenderedChat {
            beginnings: crate::chat::beginnings_of(&prompt, messages),
            prompt,
            starts_in_reasoning,
        })
    }

    /// Non-streaming convenience wrapper around [`Engine::generate`].
    pub fn generate_text(&self, req: &GenerateRequest) -> Result<GenerationOutput, EngineError> {
        self.generate(req, None, |_| {})
    }

    /// Whether a multimodal `mmproj` vision tower is loaded.
    pub fn has_vision(&self) -> bool {
        self.inner.vision.is_some()
    }

    /// Summary of the loaded vision tower, if any.
    pub fn vision_summary(&self) -> Option<&loki_formats::VisionSummary> {
        self.inner.vision.as_ref().map(|v| v.summary())
    }

    /// Non-streaming multimodal generation: `images` are raw encoded PNG/JPEG
    /// byte buffers in the same order as the `U+FFFC` placeholders in
    /// `req.prompt`.
    pub fn generate_text_with_images(
        &self,
        req: &GenerateRequest,
        images: &[Vec<u8>],
    ) -> Result<GenerationOutput, EngineError> {
        self.generate_with_images(req, images, None, |_| {})
    }

    /// Generate with image inputs. Requires a vision tower
    /// (`EngineOptions::mmproj`, or inside a DeepSeek container), a text prompt containing one `U+FFFC` image
    /// placeholder per image, and `prompt_tokens == None`.
    pub fn generate_with_images<F>(
        &self,
        req: &GenerateRequest,
        images: &[Vec<u8>],
        cancel: Option<&AtomicBool>,
        on_event: F,
    ) -> Result<GenerationOutput, EngineError>
    where
        F: FnMut(StreamEvent),
    {
        if images.is_empty() && !req.prompt.contains(crate::vision::IMAGE_PLACEHOLDER) {
            return self.generate_impl(req, None, cancel, on_event);
        }
        let runtime = self.inner.vision.as_ref().ok_or_else(|| {
            EngineError::UnsupportedFeature(
                "image input requires a vision tower: pass --mmproj PATH (or set LOKI_MMPROJ)"
                    .into(),
            )
        })?;
        if req.prompt_tokens.is_some() {
            return Err(EngineError::UnsupportedFeature(
                "image requests require prompt text with U+FFFC placeholders; prompt_tokens is not supported with images"
                    .into(),
            ));
        }
        let is_cancelled = || cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed));
        let Some(batch) = runtime.prepare_images(images, is_cancelled)? else {
            // The flag also ends this call before it computes anything.
            return self.generate_impl(req, None, cancel, on_event);
        };
        let expanded = runtime.expand_prompt(&req.prompt, &batch.token_counts)?;
        let mut expanded_req = req.clone();
        expanded_req.prompt = expanded;
        for end in &mut expanded_req.beginnings {
            let beginning = req.prompt.get(..*end).unwrap_or_default();
            let images = beginning.matches(crate::vision::IMAGE_PLACEHOLDER).count();
            let counts = &batch.token_counts[..images];
            *end = runtime.expand_prompt(beginning, counts)?.len();
        }
        self.generate_impl(&expanded_req, Some(&batch), cancel, on_event)
    }

    /// Run a full completion: prefill the prompt, then decode until a stop
    /// condition, the token budget, the KV-cache limit or cancellation.
    pub fn generate<F>(
        &self,
        req: &GenerateRequest,
        cancel: Option<&AtomicBool>,
        on_event: F,
    ) -> Result<GenerationOutput, EngineError>
    where
        F: FnMut(StreamEvent),
    {
        self.generate_impl(req, None, cancel, on_event)
    }

    fn generate_impl<F>(
        &self,
        req: &GenerateRequest,
        vision: Option<&crate::vision::PreparedVisionBatch>,
        cancel: Option<&AtomicBool>,
        mut on_event: F,
    ) -> Result<GenerationOutput, EngineError>
    where
        F: FnMut(StreamEvent),
    {
        req.params.validate()?;
        if req.json_constraint.is_some() && !req.params.stop.is_empty() {
            return Err(EngineError::InvalidSampling(
                "stop strings cannot be combined with a JSON constraint".to_string(),
            ));
        }
        let inner: &Inner = &self.inner;
        let tok = &inner.tokenizer;
        let n_vocab = inner.config.n_vocab;
        let capacity = inner.capacity;
        validate_logit_bias(&req.logit_bias, n_vocab)?;

        let prompt_ids: Vec<u32> = match &req.prompt_tokens {
            Some(ids) => ids.clone(),
            None => tok.encode_raw(&req.prompt),
        };
        if prompt_ids.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        for &id in &prompt_ids {
            if id as usize >= n_vocab {
                return Err(EngineError::InvalidToken(id));
            }
        }
        if prompt_ids.len() > capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: prompt_ids.len(),
                capacity,
            });
        }
        let vision_positions = match vision {
            Some(batch) => Some(batch.image_positions(&prompt_ids)?),
            None => None,
        };

        let limit = if req.params.max_tokens == 0 {
            usize::MAX
        } else {
            req.params.max_tokens
        }
        .min(capacity - prompt_ids.len());
        // Speculation only runs for deterministic greedy requests; everything
        // else (including every JSON-constrained request, whose logits must go
        // through the token masker before each sample) takes the original
        // decode loop untouched.
        let spec_mode = if inner.speculative != SpeculativeMode::Off
            && inner.speculative != SpeculativeMode::Mtp
            && req.json_constraint.is_none()
            && req.logit_bias.is_empty()
            && req.logprobs.is_none()
            && is_deterministic_greedy(&req.params)
        {
            inner.speculative
        } else {
            SpeculativeMode::Off
        };

        // The model's own drafts serve every request. The logits themselves are
        // only needed when anything but their maximum decides the next token.
        let greedy_only = req.json_constraint.is_none()
            && req.logit_bias.is_empty()
            && req.logprobs.is_none()
            && is_plain_greedy(&req.params);

        // The prompt as the caches know it.
        let images = vision.zip(vision_positions.as_ref());
        let named = images.map(|(batch, positions)| batch.named(&prompt_ids, positions));
        let named_ids: &[u32] = named.as_ref().unwrap_or(&prompt_ids);
        let mut slot = acquire_slot(inner, named_ids);
        slot.named.clone_from(&named);
        let mut reading = None;
        let mut stops_at = Vec::new();
        if inner.parking.kept.is_on() {
            let have = common_prefix_len(&slot.cached, named_ids);
            let cancelled = || cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed));
            reading = Some(inner.parking.read(named_ids, have, cancelled));
            stops_at.extend(change_conversation(&mut slot, named_ids));
        }
        let mut look = (inner.speculative != SpeculativeMode::Off
            && slot.runner_mut().supports_lookahead())
        .then(|| Lookahead::new(inner.draft_max, !greedy_only));
        // Backends that cannot verify a draft batch decode normally.
        let spec_mode = if look.is_some() || !slot.runner_ref().supports_verify() {
            SpeculativeMode::Off
        } else {
            spec_mode
        };
        let runner_pos = slot.runner_mut().position();
        let mut reused = 0usize;
        if inner.prompt_cache && !slot.cached.is_empty() && slot.cached.len() == runner_pos {
            let lcp = common_prefix_len(&slot.cached, named_ids);
            reused = lcp.min(prompt_ids.len().saturating_sub(1));
        }
        if reused > 0 {
            reused = slot.runner_mut().wind_back(reused)?;
        } else {
            slot.runner_mut().reset();
        }
        slot.kv_tokens.clear();
        slot.kv_tokens.extend_from_slice(&prompt_ids[..reused]);
        if reused == 0 {
            slot.give_back_room(prompt_ids.len() + limit.min(DECODE_ROOM))?;
        }

        let seed = req.params.seed.unwrap_or_else(random_seed);
        let mut rng = Rng::new(seed);
        let is_cancelled = || {
            cancel
                .map(|c| c.load(AtomicOrdering::Relaxed))
                .unwrap_or(false)
        };

        // --- Prefill (reusing `reused` tokens already in the slot KV cache) ---
        let prefill_start = Instant::now();
        let mut logits: Vec<f32> = Vec::with_capacity(n_vocab);
        let mut cancelled = false;
        let mut draft_guard: Option<MutexGuard<'_, DraftRunner>> = None;
        if is_cancelled() {
            cancelled = true;
        } else {
            let tail = &prompt_ids[reused..];
            let mut embed_pairs: Vec<(usize, &[f32])> = Vec::new();
            let mut rope_positions = Vec::new();
            if let Some((batch, positions)) = images {
                if batch.text_hidden != inner.config.n_embd {
                    return Err(EngineError::Inference(format!(
                        "vision: embedding width {} does not match text hidden size {}",
                        batch.text_hidden, inner.config.n_embd
                    )));
                }
                // Those that are read already as well: a model may have to go back to them.
                for (row, &pos) in positions.iter().enumerate() {
                    let start = row * batch.text_hidden;
                    embed_pairs.push((pos, &batch.embeddings[start..start + batch.text_hidden]));
                }
                rope_positions = batch.rope_positions(prompt_ids.len(), positions);
            }
            slot.make_room(prompt_ids.len() + limit.min(DECODE_ROOM))?;
            let kept = &inner.parking.kept;
            let state = reading.is_some() && {
                let state = slot.runner_mut().keeps(|slot| slot.has_state());
                state == Some(true)
            };
            if state && prompt_ids.len() - reused >= FEWEST_TOKENS {
                for &end in &req.beginnings {
                    let beginning = req.prompt.get(..end).unwrap_or_default();
                    let beginning = tok.encode_raw(beginning);
                    stops_at.push(common_prefix_len(&beginning, &prompt_ids));
                }
            }
            stops_at.retain(|&at| {
                let new = || kept.find(&named_ids[..at]).tokens < at;
                at >= reused.max(FEWEST_TOKENS) && at < prompt_ids.len() && new()
            });
            stops_at.sort_unstable();
            stops_at.dedup();
            let shared = std::cell::RefCell::new(stops_at.clone());
            let more = || {
                let more = reading.as_ref()?.wanted().filter(|_| state)?;
                let mut shared = shared.borrow_mut();
                if !shared.contains(&more) {
                    shared.push(more);
                }
                Some(more)
            };
            let mut stops = Stops {
                at: stops_at,
                at_the_tail: state,
                more: &more,
                arrived: &mut |runner, at| {
                    let shared = shared.borrow().contains(&at);
                    // Without it, others read these tokens themselves.
                    let _ = runner.keeps(|slot| kept.keep(slot, &named_ids[..at], &[at], shared));
                },
            };
            let last = slot.runner_mut().prefill_unless(
                is_cancelled,
                tail,
                reused,
                &embed_pairs,
                &rope_positions,
                vision.map_or(&[], |batch| &batch.router_bias),
                &mut stops,
            )?;
            let done = slot.runner_ref().position();
            // A cancelled prompt may even have lost some of the reused tokens.
            slot.kv_tokens.clear();
            slot.kv_tokens.extend_from_slice(&prompt_ids[..done]);
            if is_cancelled() {
                cancelled = true;
            } else if let Some(l) = last {
                logits.extend_from_slice(&l);
            } else {
                return Err(EngineError::Inference(
                    "prefill did not produce logits".to_string(),
                ));
            }
            // Others wait for the beginning of this prompt.
            let wanted = reading.as_ref().and_then(crate::parking::Reading::wanted);
            if let Some(count) = wanted.filter(|&count| count <= done && !state) {
                let beginning = &named_ids[..count];
                let keep = |slot: &mut dyn Keeps| kept.keep(slot, beginning, &[count], true);
                let _ = slot.runner_mut().keeps(keep);
            }
            drop(reading.take());
            if !cancelled && limit > 1 && spec_mode == SpeculativeMode::Draft {
                let draft = inner.draft.as_ref().ok_or_else(|| {
                    EngineError::DraftModel("draft model is not loaded".to_string())
                })?;
                let mut guard = draft.runner.lock().unwrap_or_else(|e| e.into_inner());
                guard.begin_request(&prompt_ids, inner.prompt_cache)?;
                draft_guard = Some(guard);
            }
        }
        let prompt_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        let prompt_tokens = prompt_ids.len();
        if !cancelled {
            inner
                .parking
                .note_reading(prompt_tokens - reused, prompt_ms);
        }

        // --- Decode state ---
        let stop_ids: Vec<u32> = {
            let mut v = req.params.stop_token_ids.clone();
            if !req.params.ignore_eos {
                v.extend_from_slice(tok.eos_token_ids());
                if let Some(e) = tok.eos_token_id() {
                    v.push(e);
                }
            }
            v.sort_unstable();
            v.dedup();
            v
        };
        let stops: Vec<String> = req
            .params
            .stop
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let constraint = req.json_constraint.as_ref();
        let mut counts: Vec<u32> = vec![0u32; n_vocab];
        for &id in &prompt_ids {
            counts[id as usize] = counts[id as usize].saturating_add(1);
        }
        let starts_in_reasoning = if inner.config.arch == GLM5_NEXT_ARCH {
            // GLM-5.3-Flash chat prompts end with `<|assistant|>` followed by
            // the open thinking token; start the parser inside reasoning so
            // streamed tokens split at the first closing tag without emitting
            // an opening marker.
            prompt_ids.len() >= 2
                && prompt_ids[prompt_ids.len() - 2] == GLM5_ASSISTANT_TOKEN_ID
                && prompt_ids[prompt_ids.len() - 1] == GLM5_THINK_OPEN_TOKEN_ID
        } else {
            // DeepSeek-V4.1/Qwen4exp and other chat templates: only chat
            // callers set this flag after rendering a prompt that ends in an
            // open reasoning tag; raw prompts stay content-only.
            req.starts_in_reasoning && req.parse_reasoning
        };
        let minimax = self.inner.config.arch == MINIMAXM3_ARCH;
        let thinking = match constraint {
            Some(_) if req.parse_reasoning => {
                ThinkingFirst::for_prompt(tok, minimax, starts_in_reasoning, &prompt_ids)
            }
            _ => None,
        };
        let mut sink = TokenSink::new(
            tok,
            req.parse_reasoning && (constraint.is_none() || thinking.is_some()),
            starts_in_reasoning,
            minimax,
            constraint,
            thinking,
            &stop_ids,
            n_vocab,
            req.logprobs.map(|c| c.top),
        );
        let mut finish_reason = FinishReason::Length;
        let mut speculative_rounds = 0usize;
        let mut draft_tokens_offered = 0usize;
        let mut draft_tokens_accepted = 0usize;

        let decode_start = Instant::now();
        if cancelled {
            finish_reason = FinishReason::Cancelled;
        } else if limit == 0 {
            finish_reason = FinishReason::Length;
        } else if spec_mode == SpeculativeMode::Off || limit < 2 {
            // One token at a time, either forwarded here or by the lookahead: also
            // the path for every JSON-constrained request.
            let mut pos = prompt_ids.len();
            // The next token, if the runner has already chosen it.
            let mut chosen: Option<u32> = None;
            for step in 0..limit {
                if is_cancelled() {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                // Logit bias is applied to raw logits before grammar masking
                // (mask-after-bias) and sampler penalties; the logprobs path
                // isolates prepare/sample so it can read the effective logits.
                if chosen.is_none() {
                    apply_logit_bias(&mut logits, &req.logit_bias)?;
                    sink.mask_logits(&mut logits)?;
                }
                let (next, sampled_logprob) = if let Some(next) = chosen.take() {
                    (next, None)
                } else if req.logprobs.is_some() {
                    prepare_logits(&mut logits, &counts, &req.params)?;
                    let next = sample_from_prepared_logits(&mut logits, &req.params, &mut rng)?;
                    let top = req.logprobs.map(|c| c.top).unwrap_or(0);
                    let data = log_softmax_top(&logits, next, top)?;
                    (next, Some(data))
                } else {
                    (
                        sample_token(&mut logits, &counts, &req.params, &mut rng)?,
                        None,
                    )
                };
                match sink.consume(
                    next,
                    &mut counts,
                    &stop_ids,
                    &stops,
                    &mut on_event,
                    sampled_logprob,
                )? {
                    TokenAction::StopToken | TokenAction::StoppedByString => {
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                    TokenAction::Continue => {}
                }
                if sink.grammar_complete {
                    finish_reason = FinishReason::Stop;
                    break;
                }
                if step + 1 == limit {
                    finish_reason = FinishReason::Length;
                    break;
                }
                if is_cancelled() {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                slot.make_room(pos + DECODE_ROOM)?;
                if let Some(look) = look.as_mut() {
                    slot.kv_tokens.push(next);
                    let history = std::mem::take(&mut slot.kv_tokens);
                    let result = slot.runner_mut().advance(look, &history, &mut logits);
                    slot.kv_tokens = history;
                    result?;
                    chosen = greedy_only.then(|| look.greedy());
                } else {
                    let l = slot.runner_mut().forward_token(next, pos)?;
                    logits.clear();
                    logits.extend_from_slice(l);
                    slot.kv_tokens.push(next);
                }
                pos += 1;
            }
            if let Some(look) = &look {
                // Drop the tokens that nobody chose.
                slot.runner_mut().rewind(pos);
                (
                    speculative_rounds,
                    draft_tokens_offered,
                    draft_tokens_accepted,
                ) = look.stats();
            }
        } else {
            // Speculative greedy decode. Invariant at the top of each round:
            // `pos == slot.kv_tokens.len() == runner.position()`, the KV cache
            // holds prompt + every emitted token, and `logits` is the target
            // distribution for position `pos`.
            let mode = spec_mode;
            let mut pos = prompt_ids.len();
            let mut gate = DraftGate::new();
            let mut draft = draft_guard.as_mut();
            // EMA of single-token target forward time, used by the gate to
            // decide whether a verification round saved time.
            let mut single_forward_ms: Option<f64> = None;
            'decode: loop {
                if sink.completion_tokens >= limit {
                    finish_reason = FinishReason::Length;
                    break 'decode;
                }
                if is_cancelled() {
                    finish_reason = FinishReason::Cancelled;
                    break 'decode;
                }
                slot.make_room(pos + DECODE_ROOM)?;
                let remaining = limit - sink.completion_tokens;
                let mut drafts: Vec<u32> = Vec::new();
                let mut drafter_start: Option<Instant> = None;
                if remaining >= 2 && gate.allows_draft() {
                    let k_cap = inner.draft_max.min(remaining - 1);
                    match mode {
                        SpeculativeMode::Prompt => {
                            let t = Instant::now();
                            let d = prompt_lookup(&slot.kv_tokens, k_cap);
                            if !d.is_empty() {
                                drafter_start = Some(t);
                            }
                            drafts = d;
                        }
                        SpeculativeMode::Draft => {
                            let d = draft.as_deref_mut().ok_or_else(|| {
                                EngineError::DraftModel("draft runner missing".to_string())
                            })?;
                            let t = Instant::now();
                            d.sync_to(&slot.kv_tokens, pos)?;
                            drafts = d.propose(pos, k_cap)?;
                            drafter_start = Some(t);
                        }
                        _ => {}
                    }
                }
                if drafts.is_empty() {
                    // No drafts this step: ordinary greedy token.
                    let next = sample_token(&mut logits, &counts, &req.params, &mut rng)?;
                    match sink.consume(next, &mut counts, &stop_ids, &stops, &mut on_event, None)? {
                        TokenAction::StopToken | TokenAction::StoppedByString => {
                            finish_reason = FinishReason::Stop;
                            break 'decode;
                        }
                        TokenAction::Continue => {}
                    }
                    if sink.completion_tokens >= limit {
                        finish_reason = FinishReason::Length;
                        break 'decode;
                    }
                    if is_cancelled() {
                        finish_reason = FinishReason::Cancelled;
                        break 'decode;
                    }
                    let fwd_start = Instant::now();
                    {
                        let l = slot.runner_mut().forward_token(next, pos)?;
                        logits.clear();
                        logits.extend_from_slice(l);
                    }
                    let forward_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;
                    if let Some(ema) = single_forward_ms.as_mut() {
                        *ema = *ema * 0.7 + forward_ms * 0.3;
                    }
                    slot.kv_tokens.push(next);
                    pos += 1;
                    gate.note_single_token();
                    continue 'decode;
                }

                // --- Verify drafts in one batched target pass ---
                let proposed = drafts.len();
                let round_start = drafter_start.unwrap_or_else(Instant::now);
                let rows = slot.runner_mut().verify_tokens(&drafts, pos)?;
                let outcome =
                    verify_greedy(&mut logits, &counts, &drafts, &rows, &req.params, n_vocab)?;
                let accepted = outcome.accepted;
                let pending = outcome.tokens;
                debug_assert_eq!(pending.len(), accepted + 1);
                debug_assert_eq!(&pending[..accepted], &drafts[..accepted]);
                speculative_rounds += 1;
                draft_tokens_offered += proposed;
                draft_tokens_accepted += accepted;

                // Keep the accepted draft rows in the KV cache; rejected rows
                // are discarded by rewinding to `pos + accepted`.
                slot.runner_mut().rewind(pos + accepted);
                if slot.runner_mut().position() != pos + accepted {
                    return Err(EngineError::Inference(format!(
                        "speculative rewind failed: expected position {}, runner is at {}",
                        pos + accepted,
                        slot.runner_mut().position()
                    )));
                }
                // The cost gate measures the full propose + verify + rewind
                // round so replay-rewind adapters cannot look artificially cheap.
                let round_compute_ms = round_start.elapsed().as_secs_f64() * 1000.0;
                slot.kv_tokens.truncate(pos);
                slot.kv_tokens.extend_from_slice(&drafts[..accepted]);
                if let Some(d) = draft.as_deref_mut() {
                    d.accept_and_rewind(&drafts[..accepted], pos + accepted);
                }

                // Emit the verified tokens in order through the regular
                // per-token stop/stream/count pipeline. Accepted drafts are
                // already in the KV cache; only the final correction/bonus
                // token still needs a forward pass.
                let mut terminated_at: Option<usize> = None;
                for (j, &tok_id) in pending.iter().enumerate() {
                    if is_cancelled() {
                        finish_reason = FinishReason::Cancelled;
                        terminated_at = Some(j);
                        break;
                    }
                    match sink.consume(
                        tok_id,
                        &mut counts,
                        &stop_ids,
                        &stops,
                        &mut on_event,
                        None,
                    )? {
                        TokenAction::StopToken | TokenAction::StoppedByString => {
                            finish_reason = FinishReason::Stop;
                            terminated_at = Some(j);
                            break;
                        }
                        TokenAction::Continue => {}
                    }
                    if sink.completion_tokens >= limit {
                        finish_reason = FinishReason::Length;
                        terminated_at = Some(j);
                        break;
                    }
                    if is_cancelled() {
                        finish_reason = FinishReason::Cancelled;
                        terminated_at = Some(j);
                        break;
                    }
                }
                if let Some(j) = terminated_at {
                    // Like the non-speculative loop, only the tokens before
                    // the terminating step were forwarded into the KV cache.
                    let keep = pos + j;
                    slot.runner_mut().rewind(keep);
                    if slot.runner_mut().position() != keep {
                        return Err(EngineError::Inference(format!(
                            "speculative rewind failed: expected position {keep}, runner is at {}",
                            slot.runner_mut().position()
                        )));
                    }
                    slot.kv_tokens.truncate(keep);
                    if let Some(d) = draft.as_deref_mut() {
                        d.truncate_to(keep);
                    }
                    break 'decode;
                }
                let last_tok = pending[accepted];
                let fwd_start = Instant::now();
                {
                    let l = slot.runner_mut().forward_token(last_tok, pos + accepted)?;
                    logits.clear();
                    logits.extend_from_slice(l);
                }
                let forward_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;
                slot.kv_tokens.push(last_tok);
                pos += accepted + 1;
                let single_est = match single_forward_ms {
                    Some(ema) => {
                        let next = ema * 0.7 + forward_ms * 0.3;
                        single_forward_ms = Some(next);
                        next
                    }
                    None => {
                        single_forward_ms = Some(forward_ms);
                        forward_ms
                    }
                };
                let productive =
                    round_is_profitable(accepted, proposed, round_compute_ms, single_est);
                gate.record_round(productive, is_strong_acceptance(accepted, proposed));
            }
        }
        if let Some(d) = draft_guard.as_mut() {
            // Drop any trailing rejected draft rows so the draft KV cache
            // holds only the committed prefix.
            let keep = d.committed.len();
            d.truncate_to(keep);
        }

        if !sink.stopped_by_string {
            let tail = sink.decoder.finish();
            if !tail.is_empty() {
                sink.all_text.push_str(&tail);
            }
        }
        // Flush text held back as a possible stop-string prefix.
        if !sink.stopped_by_string && sink.emitted_text < sink.all_text.len() {
            let piece = sink.all_text[sink.emitted_text..].to_string();
            emit_segments(
                &mut sink.parser,
                &piece,
                &mut sink.content,
                &mut sink.reasoning,
                &mut on_event,
            );
        }
        for (channel, piece) in sink.parser.finish() {
            match channel {
                ThinkChannel::Reasoning => {
                    sink.reasoning.push_str(&piece);
                    on_event(StreamEvent::Delta {
                        text: piece,
                        reasoning: true,
                    });
                }
                ThinkChannel::Content => {
                    sink.content.push_str(&piece);
                    on_event(StreamEvent::Delta {
                        text: piece,
                        reasoning: false,
                    });
                }
            }
        }
        let TokenSink {
            content,
            reasoning,
            completion_tokens,
            generated_tokens,
            matched_stop,
            token_logprobs,
            ..
        } = sink;
        slot.finished = true;
        drop(slot);

        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let tokens_per_second = if decode_ms > 0.0 {
            completion_tokens as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let stats = GenerationStats {
            prompt_tokens,
            completion_tokens,
            prompt_ms,
            decode_ms,
            tokens_per_second,
            finish_reason,
            seed,
            stop_sequence: matched_stop,
            cached_prompt_tokens: reused,
            speculative_rounds,
            draft_tokens_offered,
            draft_tokens_accepted,
        };
        on_event(StreamEvent::Done(stats.clone()));
        Ok(GenerationOutput {
            content,
            reasoning,
            finish_reason,
            stats,
            tokens: generated_tokens,
            token_logprobs,
        })
    }
}

enum TokenAction {
    /// The token is a stop token id: generation stops without emitting it.
    StopToken,
    /// The token was emitted and completed a stop string.
    StoppedByString,
    /// The token was emitted and generation continues.
    Continue,
}

/// Thinking that a model may do before a JSON answer. The grammar starts after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ThinkingFirst {
    open: u32,
    close: u32,
    /// The thinking block is open; otherwise the model may still open one.
    inside: bool,
}

impl ThinkingFirst {
    fn for_prompt(tok: &Tokenizer, minimax: bool, inside: bool, prompt: &[u32]) -> Option<Self> {
        let (open, close) = if minimax {
            ("<mm:think>", "</mm:think>")
        } else {
            ("<think>", "</think>")
        };
        let (open, close) = (tok.token_to_id(open)?, tok.token_to_id(close)?);
        // A template without thinking ends the prompt with a closed block.
        let closed = prompt.iter().rev().take(4).any(|&id| id == close);
        (inside || !closed).then_some(Self {
            open,
            close,
            inside,
        })
    }
}

/// Per-token stop/count/streaming pipeline shared by the speculative and
/// non-speculative decode loops so streamed output, stop strings, stop tokens
/// and completion counts are identical for the same greedy token sequence.
struct TokenSink<'a> {
    tok: &'a Tokenizer,
    decoder: StreamDecoder<'a>,
    parser: ThinkParser,
    content: String,
    reasoning: String,
    all_text: String,
    emitted_text: usize,
    completion_tokens: usize,
    generated_tokens: Vec<u32>,
    stopped_by_string: bool,
    matched_stop: Option<String>,
    /// Optional JSON grammar state for constrained decoding (speculation is
    /// disabled whenever a constraint is present, so this only runs in the
    /// non-speculative loop).
    grammar_constraint: Option<&'a JsonConstraint>,
    grammar_masker: Option<JsonTokenMasker<'a>>,
    grammar_state: Option<JsonState>,
    /// The JSON answer has not started yet.
    thinking: Option<ThinkingFirst>,
    first_piece: bool,
    grammar_complete: bool,
    /// Requested top-N token logprobs; `None` disables capture/events.
    logprobs_top: Option<usize>,
    token_logprobs: Vec<TokenLogprobEntry>,
}

impl<'a> TokenSink<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tok: &'a Tokenizer,
        parse_reasoning: bool,
        starts_in_reasoning: bool,
        minimax: bool,
        constraint: Option<&'a JsonConstraint>,
        thinking: Option<ThinkingFirst>,
        stop_ids: &[u32],
        n_vocab: usize,
        logprobs_top: Option<usize>,
    ) -> Self {
        let grammar_masker = constraint.map(|c| JsonTokenMasker::new(c, tok, stop_ids, n_vocab));
        let grammar_state = constraint.map(|c| c.initial_state());
        Self {
            tok,
            decoder: tok.stream_decoder(),
            parser: ThinkParser::with_options(parse_reasoning, minimax, starts_in_reasoning),
            content: String::new(),
            reasoning: String::new(),
            all_text: String::new(),
            emitted_text: 0,
            completion_tokens: 0,
            generated_tokens: Vec::new(),
            stopped_by_string: false,
            matched_stop: None,
            grammar_constraint: constraint,
            grammar_masker,
            grammar_state,
            thinking,
            first_piece: true,
            grammar_complete: false,
            logprobs_top,
            token_logprobs: Vec::new(),
        }
    }

    /// Apply the JSON grammar mask to `logits` before sampling (no-op for
    /// unconstrained requests).
    fn mask_logits(&mut self, logits: &mut [f32]) -> Result<(), EngineError> {
        if let (Some(masker), Some(state)) =
            (self.grammar_masker.as_mut(), self.grammar_state.as_ref())
        {
            if self.thinking.is_some_and(|t| t.inside) {
                masker.mask_stops(logits);
                return Ok(());
            }
            // The first token may open a thinking block, or close an empty one.
            let markers = self.thinking.map(|t| [t.open, t.close]);
            let kept = markers.map(|ids| ids.map(|id| logits[id as usize]));
            masker
                .mask_logits(state, self.first_piece, logits)
                .map_err(EngineError::Inference)?;
            for (id, logit) in markers
                .into_iter()
                .flatten()
                .zip(kept.into_iter().flatten())
            {
                logits[id as usize] = logit;
            }
        }
        Ok(())
    }

    fn consume<F: FnMut(StreamEvent)>(
        &mut self,
        next: u32,
        counts: &mut [u32],
        stop_ids: &[u32],
        stops: &[String],
        on_event: &mut F,
        sampled_logprob: Option<TokenLogprobData>,
    ) -> Result<TokenAction, EngineError> {
        self.grammar_complete = false;
        if stop_ids.binary_search(&next).is_ok() {
            return Ok(TokenAction::StopToken);
        }
        self.completion_tokens += 1;
        self.generated_tokens.push(next);
        counts[next as usize] = counts[next as usize].saturating_add(1);
        let first_piece = self.first_piece;
        let answer_follows = match &mut self.thinking {
            Some(thinking) if next == thinking.close => true,
            Some(thinking) if thinking.inside => false,
            Some(thinking) if next == thinking.open => {
                thinking.inside = true;
                false
            }
            Some(_) => {
                self.start_json_answer();
                false
            }
            None => false,
        };
        if self.thinking.is_some() {
            // Not part of the JSON answer.
        } else if let (Some(masker), Some(state), Some(constraint)) = (
            self.grammar_masker.as_mut(),
            self.grammar_state.as_mut(),
            self.grammar_constraint,
        ) {
            let bytes = self.tok.token_bytes(next, first_piece);
            if !masker.advance(state, bytes) {
                return Err(EngineError::Inference(
                    "sampled token violates JSON constraint".to_string(),
                ));
            }
            self.grammar_complete = constraint.is_complete(state);
        }
        if let (Some(_), Some(data)) = (self.logprobs_top, sampled_logprob) {
            let top = data
                .top
                .into_iter()
                .map(|(id, logprob)| TokenLogprobTop {
                    token_id: id,
                    bytes: self.tok.token_bytes(id, first_piece).to_vec(),
                    logprob,
                })
                .collect();
            let entry = TokenLogprobEntry {
                token_id: next,
                bytes: self.tok.token_bytes(next, first_piece).to_vec(),
                logprob: data.logprob,
                top,
            };
            self.token_logprobs.push(entry.clone());
            on_event(StreamEvent::TokenLogprob(entry));
        }
        if !self.tok.is_special(next) {
            self.first_piece = false;
        }

        let delta = self.decoder.push(next);
        let mut stop_hit = false;
        if !delta.is_empty() {
            self.all_text.push_str(&delta);
            if let Some((stop_pos, _)) = find_first_stop(&self.all_text, stops) {
                self.matched_stop = stops
                    .iter()
                    .find(|s| self.all_text[stop_pos..].starts_with(s.as_str()))
                    .cloned();
                let target = stop_pos.max(self.emitted_text);
                if target > self.emitted_text {
                    let piece = self.all_text[self.emitted_text..target].to_string();
                    self.emitted_text = target;
                    emit_segments(
                        &mut self.parser,
                        &piece,
                        &mut self.content,
                        &mut self.reasoning,
                        on_event,
                    );
                }
                stop_hit = true;
            } else {
                let hold = stop_prefix_withhold(&self.all_text, stops);
                let safe_end = self.all_text.len() - hold;
                if safe_end > self.emitted_text {
                    let piece = self.all_text[self.emitted_text..safe_end].to_string();
                    self.emitted_text = safe_end;
                    emit_segments(
                        &mut self.parser,
                        &piece,
                        &mut self.content,
                        &mut self.reasoning,
                        on_event,
                    );
                }
            }
        }
        if answer_follows {
            self.start_json_answer();
        }
        if stop_hit {
            self.stopped_by_string = true;
            Ok(TokenAction::StoppedByString)
        } else {
            Ok(TokenAction::Continue)
        }
    }

    /// From here on every token belongs to the JSON answer, also text in it that
    /// looks like a thinking tag.
    fn start_json_answer(&mut self) {
        self.thinking = None;
        self.parser = ThinkParser::new(false);
    }
}

fn emit_segments<F: FnMut(StreamEvent)>(
    parser: &mut ThinkParser,
    text: &str,
    content: &mut String,
    reasoning: &mut String,
    on_event: &mut F,
) {
    for (channel, piece) in parser.feed(text) {
        match channel {
            ThinkChannel::Reasoning => {
                reasoning.push_str(&piece);
                on_event(StreamEvent::Delta {
                    text: piece,
                    reasoning: true,
                });
            }
            ThinkChannel::Content => {
                content.push_str(&piece);
                on_event(StreamEvent::Delta {
                    text: piece,
                    reasoning: false,
                });
            }
        }
    }
}

fn find_first_stop(text: &str, stops: &[String]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            if best.map(|(bp, _)| pos < bp).unwrap_or(true) {
                best = Some((pos, s.len()));
            }
        }
    }
    best
}

/// Length of the longest suffix of `text` that is a proper prefix of any stop string.
fn stop_prefix_withhold(text: &str, stops: &[String]) -> usize {
    if stops.is_empty() || text.is_empty() {
        return 0;
    }
    let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut best = 0usize;
    for (idx, _) in text.char_indices().rev() {
        let tail_len = text.len() - idx;
        if tail_len > max_len {
            break;
        }
        let tail = &text[idx..];
        if stops
            .iter()
            .any(|s| s.len() > tail_len && s.starts_with(tail))
        {
            best = best.max(tail_len);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `tokens` through a JSON-constrained sink, checking every one against
    /// the mask, and return reasoning, content and whether the JSON is complete.
    fn json_after_thinking(inside: bool, prompt: &[u32], tokens: &[u32]) -> (String, String, bool) {
        let tok = json_thinking_tokenizer();
        let constraint = JsonConstraint::object_mode();
        let thinking = ThinkingFirst::for_prompt(&tok, false, inside, prompt);
        let n_vocab = tok.vocab_size();
        let eos = [0u32];
        let mut sink = TokenSink::new(
            &tok,
            thinking.is_some(),
            inside,
            false,
            Some(&constraint),
            thinking,
            &eos,
            n_vocab,
            None,
        );
        let mut counts = vec![0; n_vocab];
        for &next in tokens {
            let mut logits = vec![1.0; n_vocab];
            sink.mask_logits(&mut logits).unwrap();
            assert!(logits[next as usize].is_finite(), "token {next} is masked");
            assert!(sink.grammar_complete || !logits[0].is_finite());
            sink.consume(next, &mut counts, &eos, &[], &mut |_| {}, None)
                .unwrap();
        }
        (sink.reasoning, sink.content, sink.grammar_complete)
    }

    const JSON_VOCAB: [&str; 8] = ["</s>", "<think>", "</think>", "{", "}", "a", "\"", ":"];

    fn json_thinking_tokenizer() -> Tokenizer {
        let types = [3, 4, 4, 1, 1, 1, 1, 1];
        let array = |ty, values| Value::Array { ty, values };
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
        b.add_metadata(
            "tokenizer.ggml.tokens",
            array(8, JSON_VOCAB.map(|t| Value::String(t.into())).to_vec()),
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            array(5, types.map(Value::I32).to_vec()),
        );
        b.add_metadata("tokenizer.ggml.merges", array(8, Vec::new()));
        b.add_metadata("tokenizer.ggml.eos_token_id", Value::U32(0));
        let gguf = loki_gguf::GgufFile::from_bytes(b.build().unwrap()).unwrap();
        Tokenizer::from_gguf(&gguf).unwrap()
    }

    #[test]
    fn json_answer_starts_after_the_thinking() {
        let text = |s: &str| s.to_string();
        // The prompt opened the block; the thinking may contain anything.
        let out = json_after_thinking(true, &[1], &[5, 3, 5, 2, 3, 4]);
        assert_eq!(out, (text("a{a"), text("{}"), true));
        // The model opens the block itself, or answers at once.
        let out = json_after_thinking(false, &[5], &[1, 5, 2, 3, 4]);
        assert_eq!(out, (text("a"), text("{}"), true));
        let out = json_after_thinking(false, &[5], &[3, 4]);
        assert_eq!(out, (text(""), text("{}"), true));
        // Thinking is off: the prompt already closed the block.
        let tok = json_thinking_tokenizer();
        assert_eq!(ThinkingFirst::for_prompt(&tok, false, false, &[1, 2]), None);
        let out = json_after_thinking(false, &[1, 2], &[3, 4]);
        assert_eq!(out, (text(""), text("{}"), true));
    }

    #[test]
    fn stop_prefix_holding() {
        let stops = vec!["<|end|>".to_string(), "STOP".to_string()];
        assert_eq!(stop_prefix_withhold("hello <|en", &stops), 4);
        assert_eq!(stop_prefix_withhold("hello ST", &stops), 2);
        assert_eq!(stop_prefix_withhold("hello", &stops), 0);
        assert_eq!(stop_prefix_withhold("abc<|end|>", &stops), 0);
    }

    #[test]
    fn finds_earliest_stop() {
        let stops = vec!["bc".to_string(), "ab".to_string()];
        assert_eq!(find_first_stop("xxabcxx", &stops), Some((2, 2)));
        assert_eq!(find_first_stop("xx", &stops), None);
    }

    #[test]
    fn finish_reason_display() {
        assert_eq!(FinishReason::Stop.to_string(), "stop");
        assert_eq!(FinishReason::Length.as_str(), "length");
    }

    #[test]
    fn common_prefix_len_works() {
        assert_eq!(common_prefix_len(&[], &[1, 2]), 0);
        assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 3]), 3);
        assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2]), 2);
        assert_eq!(common_prefix_len(&[5], &[6]), 0);
    }

    #[test]
    fn prefill_sequential_requests_logits_only_for_last() {
        let tokens = [5u32, 6, 7];
        let mut calls = Vec::new();
        let out = prefill_sequential(&tokens, 10, true, |tok, pos, want| {
            calls.push((tok, pos, want));
            Ok(if want { Some(vec![tok as f32]) } else { None })
        })
        .unwrap();
        assert_eq!(calls, vec![(5, 10, false), (6, 11, false), (7, 12, true)]);
        assert_eq!(out, Some(vec![7.0]));

        let mut calls = Vec::new();
        let out = prefill_sequential(&tokens, 0, false, |tok, pos, want| {
            calls.push((tok, pos, want));
            Ok(if want { Some(vec![tok as f32]) } else { None })
        })
        .unwrap();
        assert_eq!(calls, vec![(5, 0, false), (6, 1, false), (7, 2, false)]);
        assert_eq!(out, None);
    }

    use loki_gguf::{GgmlType, GgufBuilder, Value};

    fn temp_test_path(name: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "loki-engine-slot-test-{}-{}",
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    fn add_f32(b: &mut GgufBuilder, name: &str, dims: &[u64], values: Vec<f32>) {
        b.add_f32_tensor(name, dims, GgmlType::F32, &values)
            .unwrap();
    }

    /// Build a tiny 2-layer llama GGUF (CPU, n_vocab=32) for engine tests.
    fn write_tiny_llama_model(path: &Path) {
        const N_VOCAB: usize = 32;
        const E: usize = 16;
        const N_LAYER: usize = 2;
        const N_HEAD: usize = 2;
        const N_HEAD_KV: usize = 1;
        const KEY_LEN: usize = 8;
        const VALUE_LEN: usize = 8;
        const N_FF: usize = 16;

        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("general.name", Value::String("tiny-test".into()));
        b.add_metadata("llama.embedding_length", Value::U32(E as u32));
        b.add_metadata("llama.block_count", Value::U32(N_LAYER as u32));
        b.add_metadata("llama.attention.head_count", Value::U32(N_HEAD as u32));
        b.add_metadata(
            "llama.attention.head_count_kv",
            Value::U32(N_HEAD_KV as u32),
        );
        b.add_metadata("llama.attention.key_length", Value::U32(KEY_LEN as u32));
        b.add_metadata("llama.attention.value_length", Value::U32(VALUE_LEN as u32));
        b.add_metadata("llama.feed_forward_length", Value::U32(N_FF as u32));
        b.add_metadata("llama.context_length", Value::U32(64));
        b.add_metadata("llama.rope.dimension_count", Value::U32(KEY_LEN as u32));
        b.add_metadata("tokenizer.ggml.model", Value::String("llama".into()));
        b.add_metadata(
            "tokenizer.ggml.tokens",
            Value::Array {
                ty: 8,
                values: (0..N_VOCAB)
                    .map(|i| Value::String(format!("t{i}")))
                    .collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.scores",
            Value::Array {
                ty: 6,
                values: (0..N_VOCAB).map(|_| Value::F32(0.0)).collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            Value::Array {
                ty: 5,
                values: (0..N_VOCAB).map(|_| Value::I32(1)).collect(),
            },
        );
        b.add_metadata("tokenizer.ggml.bos_token_id", Value::U32(1));

        let vals = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let v = ((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0;
                    v * 0.01
                })
                .collect()
        };
        let q_dim = N_HEAD * KEY_LEN;
        let kv_dim = N_HEAD_KV * KEY_LEN;
        let v_dim = N_HEAD_KV * VALUE_LEN;
        let o_dim = N_HEAD * VALUE_LEN;
        add_f32(
            &mut b,
            "token_embd.weight",
            &[E as u64, N_VOCAB as u64],
            vals(E * N_VOCAB, 1),
        );
        add_f32(&mut b, "output_norm.weight", &[E as u64], vec![1.0; E]);
        add_f32(
            &mut b,
            "output.weight",
            &[E as u64, N_VOCAB as u64],
            vals(E * N_VOCAB, 2),
        );
        for l in 0..N_LAYER {
            let p = |s: &str| format!("blk.{l}.{s}");
            let layer_vals = |n: usize, seed: usize| vals(n, seed + l * 37);
            add_f32(&mut b, &p("attn_norm.weight"), &[E as u64], vec![1.0; E]);
            add_f32(&mut b, &p("ffn_norm.weight"), &[E as u64], vec![1.0; E]);
            add_f32(
                &mut b,
                &p("attn_q.weight"),
                &[E as u64, q_dim as u64],
                layer_vals(E * q_dim, 3),
            );
            add_f32(
                &mut b,
                &p("attn_k.weight"),
                &[E as u64, kv_dim as u64],
                layer_vals(E * kv_dim, 4),
            );
            add_f32(
                &mut b,
                &p("attn_v.weight"),
                &[E as u64, v_dim as u64],
                layer_vals(E * v_dim, 5),
            );
            add_f32(
                &mut b,
                &p("attn_output.weight"),
                &[o_dim as u64, E as u64],
                layer_vals(o_dim * E, 6),
            );
            add_f32(
                &mut b,
                &p("ffn_gate.weight"),
                &[E as u64, N_FF as u64],
                layer_vals(E * N_FF, 7),
            );
            add_f32(
                &mut b,
                &p("ffn_up.weight"),
                &[E as u64, N_FF as u64],
                layer_vals(E * N_FF, 8),
            );
            add_f32(
                &mut b,
                &p("ffn_down.weight"),
                &[N_FF as u64, E as u64],
                layer_vals(N_FF * E, 9),
            );
        }
        let bytes = b.build().unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn tiny_engine(
        model: &Path,
        slots: usize,
        kv_type: KvCacheType,
        prompt_cache_dir: Option<PathBuf>,
    ) -> Engine {
        tiny_engine_with(
            model,
            slots,
            kv_type,
            prompt_cache_dir,
            SpeculativeMode::Off,
        )
    }

    fn tiny_engine_with(
        model: &Path,
        slots: usize,
        kv_type: KvCacheType,
        prompt_cache_dir: Option<PathBuf>,
        speculative: SpeculativeMode,
    ) -> Engine {
        Engine::load(
            model,
            EngineOptions {
                context_size: Some(32),
                device: Device::Cpu,
                max_slots: slots,
                prompt_cache: true,
                gpu_weights: GpuWeightFormat::F16,
                gpu_layers: GpuLayers::Fixed(0),
                kv_type,
                vram_budget_mib: None,
                speculative,
                draft_model: None,
                mmproj: None,
                image_max_pixels: None,
                draft_max: DEFAULT_DRAFT_MAX,
                prompt_cache_dir,
                parking_mib: None,
                disk_cache: None,
                kv_page_dir: None,
                kv_pool_mib: None,
                kv_page_kib: None,
                moe_expert_cache_mib: None,
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                moe_expert_format: MoeExpertFormat::Auto,
                moe_fast_path: MoeFastPath::Off,
                max_materialize_bytes: None,
                offload_mode: OffloadMode::Auto,
                ram_budget_mib: None,
                moe_host_cache_mib: None,
                moe_expert_dir: None,
                prefetch_slots: 0,
                low_memory: false,
            },
        )
        .unwrap()
    }

    #[test]
    fn automatic_slots_leave_all_layers_on_the_gpu() {
        let model = temp_test_path("automatic-slots.gguf");
        write_tiny_llama_model(&model);
        let engine = tiny_engine(&model, 0, KvCacheType::F16, None);
        assert!((1..=MOST_AUTOMATIC_SLOTS).contains(&engine.max_slots()));
        drop(engine);
        #[cfg(feature = "gpu")]
        if muse_gpu_available() {
            let gguf = GgufFile::open(&model).unwrap();
            let mut config = ModelConfig::from_gguf(&gguf).unwrap();
            config.context_length = 40_000;
            let memory = HostMemory::cached();
            let mut last = 0;
            for budget in [2, 8, 16, 24, 32, 48, 4096] {
                let options = EngineOptions {
                    context_size: Some(config.context_length),
                    vram_budget_mib: Some(budget),
                    ..EngineOptions::default()
                };
                let slots = affordable_slots(&gguf, &config, &options, &memory, false, |_| None);
                let layers = |slots| {
                    let context = config.context_length;
                    let (weights, kv_type) = (GpuWeightFormat::Auto, KvCacheType::F16);
                    let plan = crate::planner::plan_gpu_layers(
                        &gguf, &config, context, slots, weights, kv_type, budget,
                    );
                    plan.unwrap().gpu_layers
                };
                if layers(1) == config.n_layer {
                    assert_eq!(layers(slots), config.n_layer, "{budget} MiB");
                    assert!(slots >= last, "{budget} MiB");
                    last = slots;
                }
            }
            assert_eq!(last, MOST_AUTOMATIC_SLOTS);

            // Many slots get a shorter context rather than fewer layers on the GPU, and
            // spare memory makes it longer.
            let context = |slots, budget| {
                let options = EngineOptions {
                    max_slots: slots,
                    vram_budget_mib: Some(budget),
                    ..EngineOptions::default()
                };
                affordable_context(&gguf, &config, &options, &memory, false)
            };
            let layers = |context, slots, budget| {
                let (weights, kv_type) = (GpuWeightFormat::Auto, KvCacheType::F16);
                let plan = crate::planner::plan_gpu_layers(
                    &gguf, &config, context, slots, weights, kv_type, budget,
                );
                plan.unwrap().gpu_layers
            };
            assert_eq!(context(1, 4096), config.context_length);
            let mut last = 0;
            let mut seen = Vec::new();
            for budget in 2..64 {
                if layers(SHORTEST_CONTEXT, 20, budget) < config.n_layer {
                    continue;
                }
                let context = context(20, budget);
                assert_eq!(layers(context, 20, budget), config.n_layer, "{budget} MiB");
                assert!(context >= last, "{budget} MiB: {context} after {last}");
                last = context;
                seen.push(context);
            }
            assert!(
                seen.iter().any(|&context| context < DEFAULT_CONTEXT_CAP),
                "{seen:?}"
            );
            assert!(
                seen.iter().any(|&context| context > DEFAULT_CONTEXT_CAP),
                "{seen:?}"
            );
        }
        let _ = std::fs::remove_file(&model);
    }

    #[test]
    fn small_model_memory_plan_and_low_memory_profile_are_bounded() {
        let model = temp_test_path("low-memory-plan.gguf");
        write_tiny_llama_model(&model);
        let cached = HostMemory::cached();
        let normal = tiny_engine(&model, 1, KvCacheType::F16, None);
        let info = normal.info();
        let plan = info.memory.as_ref().expect("memory plan reported");
        assert_eq!(plan.slots, 1);
        assert_eq!(plan.state_bytes_per_slot, info.kv_cache_bytes as u64);
        assert_eq!(plan.host_state_bytes, info.kv_cache_bytes as u64);
        assert_eq!(plan.disk_bytes, std::fs::metadata(&model).unwrap().len());
        assert_eq!(plan.low_memory, cached.low_memory_by_default());
        assert_eq!(
            plan.materialize_budget_bytes,
            materialize_budget(&cached, false)
        );
        assert!(
            plan.estimated_host_ram_bytes
                < crate::memory::safe_host_state_budget_bytes(&cached, false).unwrap_or(u64::MAX),
            "tiny model host RAM estimate {} should fit the safe budget",
            plan.estimated_host_ram_bytes
        );
        assert_eq!(plan.vram_budget_bytes, 0);

        let low = Engine::load(
            &model,
            EngineOptions {
                context_size: Some(16),
                device: Device::Cpu,
                gpu_layers: GpuLayers::Fixed(0),
                low_memory: true,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let low_plan = low.info().memory.as_ref().unwrap();
        assert!(low_plan.low_memory);
        assert_eq!(
            low_plan.materialize_budget_bytes,
            materialize_budget(&cached, true)
        );
        assert!(low_plan.estimated_host_ram_bytes > 0);
        // Small model still generates within the low-memory profile.
        let mut params = SamplingParams::greedy(2);
        params.max_tokens = 2;
        let out = low
            .generate_text(&GenerateRequest::new("t1 t2", params))
            .unwrap();
        assert!(!out.tokens.is_empty());
        let _ = std::fs::remove_file(&model);
    }

    #[test]
    fn raw_prompt_ending_in_think_does_not_start_in_reasoning() {
        let model = temp_test_path("raw-think.gguf");
        write_tiny_llama_model(&model);
        let engine = tiny_engine(&model, 1, KvCacheType::F16, None);
        let mut params = SamplingParams::greedy(4);
        params.max_tokens = 4;
        let req = GenerateRequest::new("t1 t2 <think>", params);
        assert!(req.parse_reasoning);
        assert!(!req.starts_in_reasoning);
        let out = engine.generate_text(&req).unwrap();
        assert!(!out.tokens.is_empty());
        // No reasoning parser engaged: all decoded text is on the content
        // channel even though the raw prompt string ends in `<think>`.
        assert_eq!(out.reasoning, "");
        assert!(!out.content.is_empty());
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    fn tiny_request(tokens: Vec<u32>) -> GenerateRequest {
        GenerateRequest {
            beginnings: Vec::new(),
            prompt: String::new(),
            prompt_tokens: Some(tokens),
            params: SamplingParams::greedy(4),
            parse_reasoning: false,
            starts_in_reasoning: false,
            json_constraint: None,
            logit_bias: Vec::new(),
            logprobs: None,
        }
    }

    #[test]
    fn slot_snapshot_save_restore_erase_busy_and_auto_persistence() {
        let model = temp_test_path("tiny.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache");
        let manual_path = model.parent().unwrap().join("manual-slot.lokikv");
        let prompt = vec![3u32, 4, 5, 6];
        let saved_tokens;

        {
            let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
            assert!(engine.persistence_warnings().is_empty());
            let first = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            assert_eq!(first.stats.cached_prompt_tokens, 0);
            engine.flush_persistence().unwrap();
            let statuses = engine.slot_statuses();
            let used = statuses.iter().find(|s| s.cached_tokens > 0).unwrap().id;
            saved_tokens = statuses[used].cached_tokens;
            assert!(saved_tokens >= prompt.len());
            let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, used);
            assert!(auto_path.exists(), "auto-persist file should be written");

            // Second identical request reuses the cached prefix in memory.
            let second = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            assert_eq!(second.stats.cached_prompt_tokens, prompt.len() - 1);
            assert_eq!(second.tokens, first.tokens);

            // Manual save captures the slot, including tokens + KV rows.
            let info = engine.save_slot_to(used, &manual_path).unwrap();
            assert_eq!(info.tokens, saved_tokens);
            assert_eq!(info.kv_type, "f16");
            assert_eq!(info.backend, "cpu");
            assert_eq!(info.layers, 2);
            assert!(manual_path.exists());
            assert_eq!(std::fs::metadata(&manual_path).unwrap().len(), info.bytes);
            // payload_bytes is the snapshot payload: 4 bytes per cached token id followed by
            // the KV rows (i.e. total file bytes minus the 80-byte header).
            let kv_only =
                slot_cache::expected_payload_bytes(engine.config(), info.tokens, KvCacheType::F16)
                    .unwrap() as u64;
            assert_eq!(
                info.payload_bytes,
                info.bytes - slot_cache::HEADER_LEN as u64
            );
            assert_eq!(info.payload_bytes, info.tokens as u64 * 4 + kv_only);

            // Save on an empty slot is rejected with SlotCacheEmpty.
            let empty_slot = 1 - used;
            assert!(matches!(
                engine.save_slot_to(empty_slot, &manual_path),
                Err(EngineError::SlotCacheEmpty { .. })
            ));

            // Erase clears memory + the auto-persist file; recompute matches.
            engine.erase_slot_cache(used).unwrap();
            assert!(!auto_path.exists());
            assert_eq!(engine.slot_statuses()[used].cached_tokens, 0);
            let after_erase = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            assert_eq!(after_erase.stats.cached_prompt_tokens, 0);
            assert_eq!(after_erase.tokens, first.tokens);

            // Restore brings the cached prefix back.
            let restored = engine.restore_slot_from(used, &manual_path).unwrap();
            assert_eq!(restored.tokens, saved_tokens);
            assert_eq!(engine.slot_statuses()[used].cached_tokens, saved_tokens);
            let after_restore = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            assert_eq!(after_restore.stats.cached_prompt_tokens, prompt.len() - 1);
            assert_eq!(after_restore.tokens, first.tokens);
            engine.flush_persistence().unwrap();

            // Unknown slot ids are rejected by all slot operations.
            for err in [
                engine.save_slot_to(99, &manual_path).unwrap_err(),
                engine.restore_slot_from(99, &manual_path).unwrap_err(),
                engine.erase_slot_cache(99).unwrap_err(),
            ] {
                assert!(matches!(err, EngineError::SlotOutOfRange { .. }));
            }

            // Busy slot refusal (mark the used slot as owned by a request).
            {
                let mut pool = engine.inner.pool.lock().unwrap();
                pool.busy[used] = true;
                pool.free.retain(|&i| i != used);
            }
            assert!(matches!(
                engine.save_slot_to(used, &manual_path),
                Err(EngineError::SlotBusy { .. })
            ));
            assert!(matches!(
                engine.restore_slot_from(used, &manual_path),
                Err(EngineError::SlotBusy { .. })
            ));
            assert!(matches!(
                engine.erase_slot_cache(used),
                Err(EngineError::SlotBusy { .. })
            ));
            {
                let mut pool = engine.inner.pool.lock().unwrap();
                pool.busy[used] = false;
                pool.free.push(used);
            }

            // Corrupt/truncated file is rejected cleanly and leaves the slot
            // cache intact.
            let corrupt = model.parent().unwrap().join("corrupt.lokikv");
            std::fs::write(&corrupt, b"LOKI-KV1 truncated").unwrap();
            let before = engine.slot_statuses()[used].cached_tokens;
            let err = engine.restore_slot_from(used, &corrupt).unwrap_err();
            assert!(matches!(err, EngineError::InvalidSnapshot(_)));
            assert_eq!(engine.slot_statuses()[used].cached_tokens, before);

            // Tampered fingerprint/header is rejected.
            let mut bytes = std::fs::read(&manual_path).unwrap();
            bytes[16] ^= 0xff;
            std::fs::write(&corrupt, &bytes).unwrap();
            assert!(engine.restore_slot_from(used, &corrupt).is_err());
            let missing = model.parent().unwrap().join("missing.lokikv");
            assert!(matches!(
                engine.restore_slot_from(used, &missing),
                Err(EngineError::SnapshotNotFound(_))
            ));

            // Ensure an auto-persist file exists for the restart test (the
            // second slot may hold an identical cached prefix).
            let _ = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            engine.flush_persistence().unwrap();
            let auto_files = std::fs::read_dir(&cache_dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|x| x == "lokikv"))
                .count();
            assert!(auto_files >= 1, "auto-persist file should be written");
            let info_after = engine.save_slot_to(used, &manual_path).unwrap();
            assert_eq!(info_after.tokens, saved_tokens);
        }

        // Restart with the same prompt cache directory: a slot restores at load.
        {
            let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
            assert!(
                engine.persistence_warnings().is_empty(),
                "unexpected warnings: {:?}",
                engine.persistence_warnings()
            );
            let statuses = engine.slot_statuses();
            let max_cached = statuses.iter().map(|s| s.cached_tokens).max().unwrap_or(0);
            assert_eq!(max_cached, saved_tokens);
            let out = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            assert_eq!(out.stats.cached_prompt_tokens, prompt.len() - 1);

            // Clear removes memory caches and auto-persist files; restart has
            // no cached tokens.
            engine.clear_prompt_cache();
            assert!(engine.slot_statuses().iter().all(|s| s.cached_tokens == 0));
            assert!(!slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0).exists());
            assert!(!slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 1).exists());
        }
        let corrupt_auto_path;
        {
            let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
            assert!(engine.slot_statuses().iter().all(|s| s.cached_tokens == 0));
            let out = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            assert_eq!(out.stats.cached_prompt_tokens, 0);
            let fp = engine.inner.fingerprint;
            let used = engine
                .slot_statuses()
                .iter()
                .find(|s| s.cached_tokens > 0)
                .unwrap()
                .id;
            let path = slot_cache::auto_cache_path(&cache_dir, fp, used);
            engine.flush_persistence().unwrap();
            assert!(path.exists());
            corrupt_auto_path = path;
        }
        std::fs::write(&corrupt_auto_path, b"not a valid snapshot").unwrap();

        // Corrupt auto-persist file: engine still loads, records a warning,
        // ignores the file and computes from scratch.
        {
            let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
            assert!(!engine.persistence_warnings().is_empty());
            assert!(engine.slot_statuses().iter().all(|s| s.cached_tokens == 0));
            let out = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            assert_eq!(out.stats.cached_prompt_tokens, 0);
        }

        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn int8_kv_slot_snapshot_roundtrip_and_auto_persistence() {
        let model = temp_test_path("tiny-i8.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-i8");
        let manual_path = model.parent().unwrap().join("i8.lokikv");
        let prompt = vec![7u32, 8, 9, 10];
        let expected_tokens;
        {
            let engine = tiny_engine(&model, 1, KvCacheType::Int8, Some(cache_dir.clone()));
            let first = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            expected_tokens = first.tokens.clone();
            let statuses = engine.slot_statuses();
            assert!(statuses[0].cached_tokens >= prompt.len());
            let saved_tokens = statuses[0].cached_tokens;
            let info = engine.save_slot_to(0, &manual_path).unwrap();
            assert_eq!(info.tokens, saved_tokens);
            assert_eq!(info.kv_type, "int8");

            engine.erase_slot_cache(0).unwrap();
            assert_eq!(engine.slot_statuses()[0].cached_tokens, 0);
            let restore = engine.restore_slot_from(0, &manual_path).unwrap();
            assert_eq!(restore.tokens, saved_tokens);
            let out = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            assert_eq!(out.stats.cached_prompt_tokens, prompt.len() - 1);
            assert_eq!(out.tokens, expected_tokens);
        }
        // Restart restores int8 auto-persisted KV and reproduces the output.
        {
            let engine = tiny_engine(&model, 1, KvCacheType::Int8, Some(cache_dir.clone()));
            assert!(
                engine.persistence_warnings().is_empty(),
                "unexpected warnings: {:?}",
                engine.persistence_warnings()
            );
            assert!(engine.slot_statuses()[0].cached_tokens > 0);
            let out = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            assert_eq!(out.stats.cached_prompt_tokens, prompt.len() - 1);
            assert_eq!(out.tokens, expected_tokens);
        }
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn logit_bias_before_json_mask_cannot_resurrect_disallowed() {
        let c = JsonConstraint::object_mode();
        let state = c.initial_state();
        // Token 0 = "{", token 1 = "x" (invalid at root), token 2 = stop.
        let pieces: Vec<Option<&[u8]>> = vec![Some(b"{"), Some(b"x"), None];
        let mut stop = vec![false; 3];
        stop[2] = true;

        let mut logits = vec![0.0f32, 0.0, 0.0];
        apply_logit_bias(&mut logits, &[(1, 100.0)]).unwrap();
        assert_eq!(logits[1], 100.0);
        c.mask_logits_with_pieces(&state, &mut logits, &pieces, &stop)
            .unwrap();
        // Positive bias on the disallowed token is erased by mask-after-bias.
        assert!(logits[1] == f32::NEG_INFINITY);
        assert!(logits[0].is_finite());
        assert!(logits[2] == f32::NEG_INFINITY);

        let mut allowed = vec![0.0f32, 0.0, 0.0];
        apply_logit_bias(&mut allowed, &[(0, 2.5)]).unwrap();
        c.mask_logits_with_pieces(&state, &mut allowed, &pieces, &stop)
            .unwrap();
        assert_eq!(allowed[0], 2.5);
    }

    #[test]
    fn logprobs_capture_stream_events_and_serde_defaults() {
        let model = temp_test_path("tiny-lp.gguf");
        write_tiny_llama_model(&model);
        let engine = tiny_engine(&model, 1, KvCacheType::F16, None);

        let mut req = tiny_request(vec![3, 4, 5, 6]);
        req.params.ignore_eos = true;
        req.logprobs = Some(LogprobsConfig { top: 2 });
        let mut events = Vec::new();
        let out = engine.generate(&req, None, |ev| events.push(ev)).unwrap();
        assert_eq!(out.tokens.len(), 4);
        assert_eq!(out.stats.completion_tokens, 4);
        assert_eq!(out.token_logprobs.len(), 4);
        for (entry, &id) in out.token_logprobs.iter().zip(&out.tokens) {
            assert_eq!(entry.token_id, id);
            assert!(entry.logprob.is_finite());
            assert!(
                entry.logprob <= 1e-5,
                "logprob {} must be <= 0",
                entry.logprob
            );
            assert_eq!(entry.top.len(), 2);
            assert!(entry.top.iter().any(|t| t.token_id == id));
            assert!(entry.top[0].logprob >= entry.top[1].logprob);
            assert!(entry
                .top
                .iter()
                .all(|t| t.logprob.is_finite() && t.logprob <= 1e-5));
        }
        let token_events = events
            .iter()
            .filter(|ev| matches!(ev, StreamEvent::TokenLogprob(_)))
            .count();
        assert_eq!(token_events, 4);
        assert!(events.iter().any(|ev| matches!(ev, StreamEvent::Done(_))));

        // No-logprobs path emits no TokenLogprob events and keeps the legacy
        // serialized shape (empty token_logprobs omitted, default on decode).
        let plain = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        assert!(plain.token_logprobs.is_empty());
        let plain_json = serde_json::to_value(&plain).unwrap();
        assert!(plain_json.get("token_logprobs").is_none());
        let decoded: GenerationOutput = serde_json::from_value(plain_json).unwrap();
        assert!(decoded.token_logprobs.is_empty());
        let lp_json = serde_json::to_value(&out).unwrap();
        assert!(lp_json.get("token_logprobs").is_some());

        // Engine-level logit_bias validation errors.
        let mut bad_id = tiny_request(vec![3, 4]);
        bad_id.logit_bias = vec![(32, 1.0)];
        assert!(matches!(
            engine.generate_text(&bad_id).unwrap_err(),
            EngineError::InvalidToken(32)
        ));
        let mut bad_value = tiny_request(vec![3, 4]);
        bad_value.logit_bias = vec![(0, 101.0)];
        assert!(matches!(
            engine.generate_text(&bad_value).unwrap_err(),
            EngineError::InvalidSampling(_)
        ));
        // Duplicate token ids are rejected so repeated entries cannot stack past the +/-100 cap.
        let mut duplicate = tiny_request(vec![3, 4]);
        duplicate.logit_bias = vec![(0, 100.0), (0, 100.0)];
        let err = engine.generate_text(&duplicate).unwrap_err();
        assert!(matches!(err, EngineError::InvalidSampling(_)), "{err}");
        assert!(err.to_string().contains("duplicate token id 0"), "{err}");
        // A single canonical entry at the limit is still accepted.
        let mut allowed = tiny_request(vec![3, 4]);
        allowed.logit_bias = vec![(0, 100.0), (1, -100.0)];
        assert!(engine.generate_text(&allowed).is_ok());

        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn slot_op_guard_releases_slot_after_panic_and_on_drop() {
        let model = temp_test_path("tiny-guard.gguf");
        write_tiny_llama_model(&model);
        let engine = tiny_engine(&model, 1, KvCacheType::F16, None);
        let inner = &engine.inner;

        // A panic while a slot operation owns the slot (for example an uncaptured wgpu
        // validation panic inside snapshot readback) must still clear busy/restore the free
        // list so the single slot is not wedged.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut op = SlotOpGuard::reserve(inner, 0, ReserveMode::WaitPersistence).unwrap();
            op.runner().reset();
            panic!("synthetic snapshot backend panic");
        }));
        assert!(panicked.is_err());
        {
            let pool = inner.pool.lock().unwrap();
            assert!(!pool.busy[0], "slot must not stay busy after a panic");
            assert!(pool.free.contains(&0), "slot must return to the free list");
        }
        // The slot is acquirable and usable for generation afterwards.
        let out = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        assert!(!out.tokens.is_empty());

        // Normal RAII paths: busy slots and out-of-range ids are rejected, drop releases.
        let op = SlotOpGuard::reserve(inner, 0, ReserveMode::WaitPersistence).unwrap();
        assert!(matches!(
            SlotOpGuard::reserve(inner, 0, ReserveMode::WaitPersistence),
            Err(EngineError::SlotBusy { slot: 0 })
        ));
        drop(op);
        assert!(matches!(
            SlotOpGuard::reserve(inner, 9, ReserveMode::WaitPersistence),
            Err(EngineError::SlotOutOfRange { slot: 9, slots: 1 })
        ));
        {
            let op = SlotOpGuard::reserve(inner, 0, ReserveMode::WaitPersistence).unwrap();
            assert!(inner.pool.lock().unwrap().busy[0]);
            drop(op);
        }
        assert!(SlotOpGuard::reserve(inner, 0, ReserveMode::WaitPersistence).is_ok());

        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn a_new_chat_leaves_long_conversations_alone() {
        // Longest idle first: tokens in the cache, tokens that the prompt repeats.
        let choose = |cached: &[(usize, usize)]| choose_slot(cached.iter().copied(), false);
        assert_eq!(choose(&[(0, 0), (0, 0)]), 0);
        // The same conversation goes on, even without its last answer.
        assert_eq!(choose(&[(0, 0), (90_000, 88_000)]), 1);
        // A system prompt is not worth a conversation while a slot is empty.
        assert_eq!(choose(&[(90_000, 40), (0, 0)]), 1);
        assert_eq!(choose(&[(90_000, 40), (700, 40), (800, 40)]), 1);
        // The longest idle of equal ones.
        assert_eq!(choose(&[(500, 20), (500, 20), (500, 20)]), 0);
    }

    #[test]
    fn a_long_prefill_stops_soon_after_it_is_cancelled() {
        let model = temp_test_path("tiny-cancel-prefill.gguf");
        write_tiny_llama_model(&model);
        let load = || {
            Engine::load(
                &model,
                EngineOptions {
                    context_size: Some(256),
                    device: Device::Cpu,
                    max_slots: 1,
                    gpu_layers: GpuLayers::Fixed(0),
                    ..EngineOptions::default()
                },
            )
            .unwrap()
        };
        let engine = load();
        let prompt: Vec<u32> = (0..200).map(|i| 3 + i % 7).collect();
        let mut slot = acquire_slot(&engine.inner, &prompt);
        let looks = std::cell::Cell::new(0);
        let stop_at_fifth_look = || {
            looks.set(looks.get() + 1);
            looks.get() >= 5
        };
        let mut no_stops = Stops {
            at: Vec::new(),
            at_the_tail: false,
            more: &|| None,
            arrived: &mut |_, _| {},
        };
        let logits = slot
            .runner_mut()
            .prefill_unless(stop_at_fifth_look, &prompt, 0, &[], &[], &[], &mut no_stops)
            .unwrap();
        assert!(logits.is_none() && looks.get() == 5);
        let done = slot.runner_ref().position();
        assert_eq!(done, crate::forward::CPU_BATCH_MAX);
        // What it computed can be continued, and the pieces change nothing.
        let rest = &prompt[done..];
        let pieces = slot
            .runner_mut()
            .prefill_unless(|| false, rest, done, &[], &[], &[], &mut no_stops)
            .unwrap();
        drop(slot);
        let whole = load();
        let mut slot = acquire_slot(&whole.inner, &prompt);
        let expected = slot.runner_mut().prefill_tokens(&prompt, 0, true).unwrap();
        assert_eq!(pieces.unwrap(), expected.unwrap());
        drop(slot);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn many_conversations_take_turns_on_one_slot() {
        let model = temp_test_path("tiny-turns.gguf");
        write_tiny_llama_model(&model);
        let load = |parking_mib| {
            Engine::load(
                &model,
                EngineOptions {
                    context_size: Some(512),
                    device: Device::Cpu,
                    max_slots: 1,
                    gpu_layers: GpuLayers::Fixed(0),
                    parking_mib: Some(parking_mib),
                    ..EngineOptions::default()
                },
            )
            .unwrap()
        };
        let talk = |who: u32| -> Vec<u32> { (0..200).map(|i| 3 + (i * who + who) % 7).collect() };
        let run = |engine: &Engine| -> Vec<(Vec<u32>, usize)> {
            let mut prompts: Vec<_> = (1..=5).map(talk).collect();
            let mut results = Vec::new();
            for _ in 0..3 {
                for prompt in &mut prompts {
                    let done = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
                    prompt.extend_from_slice(&done.tokens);
                    prompt.extend_from_slice(&[4, 5, 6]);
                    results.push((done.tokens, done.stats.cached_prompt_tokens));
                }
            }
            results
        };
        let (none, all) = (load(0), load(64));
        let (alone, parked) = (run(&none), run(&all));
        assert_eq!(none.parked().returned, 0);
        assert_eq!(all.parked().returned, 10);
        for (at, (expected, found)) in alone.iter().zip(&parked).enumerate() {
            assert_eq!(expected.0, found.0, "answer {at}");
            assert!(
                at < 5 || (found.1 > 190 && expected.1 < 20),
                "answer {at}: {found:?}"
            );
        }
        all.clear_prompt_cache();
        assert_eq!(all.parked().conversations, 0);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn a_request_that_panics_midway_leaves_no_cached_prefix() {
        let model = temp_test_path("tiny-panic-midway.gguf");
        write_tiny_llama_model(&model);
        let engine = tiny_engine(&model, 1, KvCacheType::F16, None);
        let request = tiny_request(vec![3, 4, 5, 6]);
        let expected = engine.generate_text(&request).unwrap().tokens;
        assert_eq!(engine.slot_statuses()[0].cached_tokens, 7);

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.generate(&tiny_request(vec![7, 8, 9]), None, |_| {
                panic!("synthetic panic while decoding")
            })
        }));
        assert!(panicked.is_err());
        let status = &engine.slot_statuses()[0];
        assert!(!status.busy, "the slot must be free again");
        assert_eq!(status.cached_tokens, 0, "half-finished state must go");

        assert_eq!(engine.generate_text(&request).unwrap().tokens, expected);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn autosave_skips_unchanged_cache_reconciles_restore_and_rewrites_dirty_state() {
        let model = temp_test_path("tiny-autosave-skip.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-skip");
        let manual_path = model.parent().unwrap().join("manual-skip.lokikv");
        let prompt = vec![3u32, 4, 5, 6];
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;
        let auto_path = slot_cache::auto_cache_path(&cache_dir, fp, 0);

        // Startup with no files on disk marks every slot's on-disk state as known-empty.
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.persisted_tokens[0], Some(Vec::new()));
        }

        // A cancelled request on an empty slot (cancelled before prefill, no cache mutation)
        // neither creates an auto-persist file nor dirties the persisted state, and queues no
        // background job.
        let cancel = AtomicBool::new(true);
        let cancelled = engine
            .generate(&tiny_request(prompt.clone()), Some(&cancel), |_| {})
            .unwrap();
        assert_eq!(cancelled.stats.finish_reason, FinishReason::Cancelled);
        assert!(cancelled.tokens.is_empty());
        assert!(!auto_path.exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.persisted_tokens[0], Some(Vec::new()));
            assert!(pool.free.contains(&0) && !pool.busy[0]);
            assert!(pool.jobs.is_empty());
            assert_eq!(pool.active_job, None);
            assert!(!pool.draining[0]);
        }

        // First real request queues the snapshot on the background worker; flush so the
        // auto-persist file is written and the persisted tokens are recorded.
        let first = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
        engine.flush_persistence().unwrap();
        assert!(auto_path.exists(), "first request must persist the slot");
        let saved_tokens = {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(
                pool.persisted_tokens[0].as_deref(),
                Some(pool.cache_tokens[0].as_slice())
            );
            pool.cache_tokens[0].clone()
        };
        assert!(saved_tokens.len() >= prompt.len());

        // Replace the auto-persist file with a recognizable invalid sentinel. An identical
        // second request ends with the same token prefix, so autosave must skip the rewrite and
        // leave the sentinel untouched (previously every request rewrote+fsynced the file).
        let sentinel = b"sentinel: autosave should be skipped for an unchanged cache";
        std::fs::write(&auto_path, sentinel).unwrap();
        let second = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
        assert_eq!(second.stats.cached_prompt_tokens, prompt.len() - 1);
        assert_eq!(second.tokens, first.tokens);
        assert_eq!(
            std::fs::read(&auto_path).unwrap(),
            sentinel,
            "unchanged repeated request must not rewrite the auto-persist file"
        );
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.cache_tokens[0], saved_tokens);
            assert_eq!(
                pool.persisted_tokens[0].as_deref(),
                Some(saved_tokens.as_slice())
            );
            assert!(pool.jobs.is_empty() && pool.active_job.is_none() && !pool.draining[0]);
        }

        // A request that changes the cached token prefix (different prompt) rewrites a valid
        // snapshot and updates the persisted-token tracking.
        let dirty = engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        assert!(!dirty.tokens.is_empty());
        engine.flush_persistence().unwrap();
        assert_ne!(std::fs::read(&auto_path).unwrap(), sentinel);
        let reloaded = slot_cache::SnapshotFile::open(&auto_path).unwrap();
        let payload = reloaded.read_payload(&auto_path).unwrap();
        let reloaded_tokens: Vec<u32> = payload[..reloaded.header.tokens as usize * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.cache_tokens[0], reloaded_tokens);
            assert_eq!(pool.persisted_tokens[0], Some(reloaded_tokens));
        }

        // Manual save + erase removes the auto file and marks on-disk state empty; a successful
        // restore waits/cancels pending autosave, removes the stale auto file so a restart
        // cannot resurrect pre-restore cache, and marks persisted state known-empty. The next
        // completed request then writes a fresh auto snapshot.
        engine.save_slot_to(0, &manual_path).unwrap();
        engine.erase_slot_cache(0).unwrap();
        assert!(!auto_path.exists());
        assert_eq!(
            engine.inner.pool.lock().unwrap().persisted_tokens[0],
            Some(Vec::new())
        );
        let restored = engine.restore_slot_from(0, &manual_path).unwrap();
        assert_eq!(restored.tokens, saved_tokens.len());
        assert!(
            !auto_path.exists(),
            "successful restore must remove the superseded auto-persist file"
        );
        assert_eq!(
            engine.inner.pool.lock().unwrap().persisted_tokens[0],
            Some(Vec::new())
        );
        let after_restore = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
        assert_eq!(after_restore.tokens, first.tokens);
        engine.flush_persistence().unwrap();
        assert!(
            auto_path.exists(),
            "next completed request must rewrite the auto-persist file"
        );
        assert_eq!(
            engine.inner.pool.lock().unwrap().persisted_tokens[0].as_deref(),
            Some(saved_tokens.as_slice())
        );
        // And the reconciled file loads cleanly (no sentinel/corruption left behind).
        let sf = slot_cache::SnapshotFile::open(&auto_path).unwrap();
        sf.read_payload(&auto_path).unwrap();

        // A failed manual save (parent path is a file, not a directory) returns an error and
        // releases the slot without leaving it busy.
        let blocker = model.parent().unwrap().join("not-a-directory");
        std::fs::write(&blocker, b"x").unwrap();
        let err = engine
            .save_slot_to(0, &blocker.join("snap.lokikv"))
            .unwrap_err();
        assert!(matches!(err, EngineError::SnapshotIo(_)), "{err}");
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.busy[0] && pool.free.contains(&0));
        }
        assert!(engine.generate_text(&tiny_request(prompt)).is_ok());

        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    type BeforeJobHook = Arc<dyn Fn(usize) + Send + Sync>;

    fn set_persistence_before_job_hook(engine: &Engine, hook: Option<BeforeJobHook>) {
        let worker = engine
            .inner
            .persistence
            .as_ref()
            .expect("engine should own a persistence worker");
        worker
            .context
            .hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .before_job = hook;
    }

    fn set_persistence_before_worker_exit_hook(engine: &Engine, hook: Option<BeforeJobHook>) {
        let worker = engine
            .inner
            .persistence
            .as_ref()
            .expect("engine should own a persistence worker");
        worker
            .context
            .hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .before_worker_exit = hook;
    }

    fn set_sync_persist_hook(engine: &Engine, hook: Option<BeforeJobHook>) {
        *engine
            .inner
            .sync_persist_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = hook;
    }

    fn set_clear_hook(engine: &Engine, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *engine
            .inner
            .clear_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = hook;
    }

    fn set_clear_after_wipe_hook(engine: &Engine, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *engine
            .inner
            .clear_after_wipe_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = hook;
    }

    fn set_reserve_wake_hook(engine: &Engine, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *engine
            .inner
            .reserve_wake_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = hook;
    }

    fn set_restore_apply_hook(
        engine: &Engine,
        hook: Option<Arc<dyn Fn(usize) -> Result<(), EngineError> + Send + Sync>>,
    ) {
        *engine
            .inner
            .restore_apply_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = hook;
    }

    fn set_persistence_in_write_hook(engine: &Engine, hook: Option<BeforeJobHook>) {
        let worker = engine
            .inner
            .persistence
            .as_ref()
            .expect("engine should own a persistence worker");
        worker
            .context
            .hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .in_write = hook;
    }

    fn arm_persistence_worker_exit(engine: &Engine) {
        let worker = engine
            .inner
            .persistence
            .as_ref()
            .expect("engine should own a persistence worker");
        worker
            .context
            .hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exit_worker = true;
    }

    fn force_next_persistence_worker_spawn_failure() {
        FORCE_PERSISTENCE_WORKER_SPAWN_FAILURE.with(|flag| flag.set(true));
    }

    /// Deterministic latch for "a thread is blocked on the pool condvar": waits until
    /// `predicate` observes the waiter counter (uses a test-only condvar notified by waiters).
    fn wait_for_pool_waiter(engine: &Engine, what: &str, predicate: impl Fn(&SlotPool) -> bool) {
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        let mut pool = engine.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if predicate(&pool) {
                return;
            }
            let now = Instant::now();
            if now >= deadline {
                panic!("timed out waiting for {what}");
            }
            let (guard, _) = engine
                .inner
                .waiter_cv
                .wait_timeout(pool, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            pool = guard;
        }
    }

    fn auto_files(cache_dir: &Path) -> Vec<PathBuf> {
        std::fs::read_dir(cache_dir)
            .map(|entries| {
                entries
                    .filter_map(|entry| entry.ok())
                    .map(|entry| entry.path())
                    .filter(|path| path.extension().is_some_and(|ext| ext == "lokikv"))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while !condition() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn auto_file_tokens(path: &Path) -> Vec<u32> {
        let sf = slot_cache::SnapshotFile::open(path).unwrap();
        let payload = sf.read_payload(path).unwrap();
        payload[..sf.header.tokens as usize * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[derive(Clone)]
    struct WorkerGate {
        started: Arc<(Mutex<usize>, Condvar)>,
        release: Arc<(Mutex<bool>, Condvar)>,
    }

    impl WorkerGate {
        fn new() -> Self {
            Self {
                started: Arc::new((Mutex::new(0), Condvar::new())),
                release: Arc::new((Mutex::new(false), Condvar::new())),
            }
        }

        fn hook(&self) -> BeforeJobHook {
            let gate = self.clone();
            Arc::new(move |_slot| {
                {
                    let (lock, cv) = &*gate.started;
                    *lock.lock().unwrap() += 1;
                    cv.notify_all();
                }
                let (lock, cv) = &*gate.release;
                let mut released = lock.lock().unwrap();
                while !*released {
                    released = cv.wait(released).unwrap();
                }
            })
        }

        fn wait_started(&self, jobs: usize) {
            let (lock, cv) = &*self.started;
            let mut started = lock.lock().unwrap();
            while *started < jobs {
                started = cv.wait(started).unwrap();
            }
        }

        fn release(&self) {
            let (lock, cv) = &*self.release;
            *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
            cv.notify_all();
        }
    }

    impl Drop for WorkerGate {
        fn drop(&mut self) {
            // Never leave a worker blocked if a test unwinds early (Engine::drop joins it).
            self.release();
        }
    }

    #[test]
    fn flush_persistence_without_prompt_cache_dir_is_noop() {
        let model = temp_test_path("tiny-no-cache-dir.gguf");
        write_tiny_llama_model(&model);
        let engine = tiny_engine(&model, 1, KvCacheType::F16, None);
        assert!(engine.inner.persistence.is_none());
        assert!(engine.flush_persistence().is_ok());
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn background_autosave_returns_before_slow_persistence_and_flush_waits() {
        let model = temp_test_path("tiny-async-schedule.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-async");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));
        let prompt = vec![3u32, 4, 5, 6];

        // The request completes and returns while the worker is blocked before snapshotting:
        // no GPU readback/hash/fsync/rename happens on the request thread.
        let out = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
        gate.wait_started(1);
        assert!(
            !auto_path.exists(),
            "snapshot must not be written on the request path"
        );
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.draining[0] && pool.busy[0] && !pool.free.contains(&0));
            assert!(
                pool.jobs.is_empty(),
                "worker popped the job and is blocked in the hook"
            );
            assert_eq!(pool.active_job, Some(0));
            assert_eq!(pool.persisted_tokens[0], Some(Vec::new()));
            assert!(!pool.cache_tokens[0].is_empty());
        }
        assert!(engine.slot_statuses()[0].busy);

        // With the only slot draining, a second sequential request waits for the slot rather
        // than touching KV state the worker is about to snapshot (single-slot behavior).
        let engine_req = engine.clone();
        let req2 = tiny_request(prompt.clone());
        let req_thread = std::thread::spawn(move || engine_req.generate_text(&req2));
        wait_for_pool_waiter(&engine, "request waiting for draining slot", |pool| {
            pool.acquire_waiters >= 1
        });

        // flush_persistence also waits until the queued autosave completes.
        let engine_flush = engine.clone();
        let flush_thread = std::thread::spawn(move || engine_flush.flush_persistence());
        wait_for_pool_waiter(&engine, "flush waiter", |pool| pool.flush_waiters >= 1);

        gate.release();
        flush_thread.join().unwrap().unwrap();
        let second = req_thread.join().unwrap().unwrap();
        assert_eq!(second.tokens, out.tokens);
        assert_eq!(second.stats.cached_prompt_tokens, prompt.len() - 1);
        engine.flush_persistence().unwrap();
        assert!(
            auto_path.exists(),
            "snapshot must exist after flush_persistence"
        );
        let file_tokens = auto_file_tokens(&auto_path);
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert_eq!(
                pool.persisted_tokens[0].as_deref(),
                Some(pool.cache_tokens[0].as_slice())
            );
            assert_eq!(file_tokens, pool.cache_tokens[0]);
        }

        // Identical repeat after the flush is skipped entirely: no job queued, no rewrite.
        set_persistence_before_job_hook(&engine, None);
        let sentinel = b"sentinel: unchanged async autosave must be skipped";
        std::fs::write(&auto_path, sentinel).unwrap();
        let repeat = engine.generate_text(&tiny_request(prompt)).unwrap();
        assert_eq!(repeat.tokens, out.tokens);
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.jobs.is_empty());
            assert!(pool.active_job.is_none());
            assert!(!pool.draining[0]);
        }
        engine.flush_persistence().unwrap();
        assert_eq!(std::fs::read(&auto_path).unwrap(), sentinel);
        assert!(engine.persistence_warnings().is_empty());

        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn background_autosave_multislot_queue_is_bounded_and_manual_save_preserves_pending_job() {
        let model = temp_test_path("tiny-async-multislot.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-multi");
        let manual = model.parent().unwrap().join("manual-multi.lokikv");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;
        let auto_path_0 = slot_cache::auto_cache_path(&cache_dir, fp, 0);
        let auto_path_1 = slot_cache::auto_cache_path(&cache_dir, fp, 1);
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));

        // First request drains slot 0; the worker pops its job and blocks in the hook.
        let first = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        gate.wait_started(1);
        // Second request must not wait for the blocked worker: it uses slot 1 and queues
        // its autosave behind slot 0's active job.
        let second = engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        let second_tokens = {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.draining[0] && pool.draining[1]);
            assert!(pool.busy[0] && pool.busy[1]);
            assert!(pool.free.is_empty());
            assert_eq!(pool.active_job, Some(0));
            assert_eq!(pool.jobs.len(), 1, "at most one queued job per slot");
            assert_eq!(pool.jobs.front().map(|j| j.slot), Some(1));
            pool.cache_tokens[1].clone()
        };
        assert!(!second.tokens.is_empty());
        assert!(!auto_path_1.exists());

        // Manual save on slot 1 must wait for its queued autosave to finish (preserving
        // completed-request persistence) instead of canceling it, then capture the latest state.
        let engine_save = engine.clone();
        let manual_save = manual.clone();
        let save_thread = std::thread::spawn(move || engine_save.save_slot_to(1, &manual_save));
        wait_for_pool_waiter(&engine, "manual save waiting for queued autosave", |pool| {
            pool.reserve_waiters >= 1
        });
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.jobs.len(), 1);
            assert_eq!(pool.jobs.front().map(|j| j.slot), Some(1));
            assert!(pool.draining[1] && pool.busy[1]);
        }
        assert!(
            !auto_path_1.exists(),
            "queued autosave is still waiting behind the blocked worker"
        );
        gate.release();
        let saved = save_thread.join().unwrap().unwrap();
        assert_eq!(saved.tokens, second_tokens.len());
        assert_eq!(auto_file_tokens(&manual), second_tokens);
        assert!(
            auto_path_1.exists(),
            "manual save must preserve and finish the queued autosave"
        );
        assert_eq!(auto_file_tokens(&auto_path_1), second_tokens);
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
            assert!(auto_path_0.exists());
            assert_eq!(auto_file_tokens(&auto_path_0), pool.cache_tokens[0]);
            assert_eq!(
                pool.persisted_tokens[0].as_deref(),
                Some(pool.cache_tokens[0].as_slice())
            );
            assert_eq!(pool.cache_tokens[1], second_tokens);
            assert_eq!(
                pool.persisted_tokens[1].as_deref(),
                Some(second_tokens.as_slice())
            );
        }

        // Erase supersedes a queued autosave while the worker is blocked on the other slot:
        // the queued job is canceled immediately, the slot is freed, and its auto file removed.
        let gate2 = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate2.hook()));
        engine
            .generate_text(&tiny_request(vec![11, 12, 13, 14]))
            .unwrap();
        gate2.wait_started(1);
        let active_slot = engine.inner.pool.lock().unwrap().active_job.unwrap();
        let queued_out = engine
            .generate_text(&tiny_request(vec![20, 21, 22, 23]))
            .unwrap();
        assert!(!queued_out.tokens.is_empty());
        let queued_slot = {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.jobs.len(), 1);
            let queued_slot = pool.jobs.front().unwrap().slot;
            assert_ne!(queued_slot, active_slot);
            assert!(pool.draining[queued_slot] && pool.draining[active_slot]);
            queued_slot
        };
        let queued_auto = slot_cache::auto_cache_path(&cache_dir, fp, queued_slot);
        engine.erase_slot_cache(queued_slot).unwrap();
        assert!(!queued_auto.exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.jobs.is_empty());
            assert!(!pool.draining[queued_slot] && !pool.busy[queued_slot]);
            assert!(pool.free.contains(&queued_slot));
            assert_eq!(pool.persisted_tokens[queued_slot], Some(Vec::new()));
            assert!(pool.draining[active_slot]);
            assert_eq!(pool.active_job, Some(active_slot));
        }

        // Releasing the gate lets the active job finish; the erased slot stays file-free.
        gate2.release();
        engine.flush_persistence().unwrap();
        let active_auto = slot_cache::auto_cache_path(&cache_dir, fp, active_slot);
        assert!(active_auto.exists());
        assert!(!queued_auto.exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert_eq!(
                auto_file_tokens(&active_auto),
                pool.cache_tokens[active_slot]
            );
            assert_eq!(
                pool.persisted_tokens[active_slot].as_deref(),
                Some(pool.cache_tokens[active_slot].as_slice())
            );
        }
        assert!(!first.tokens.is_empty());
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn manual_save_waits_for_inflight_autosave_and_captures_latest_state() {
        let model = temp_test_path("tiny-async-save-wait.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-save-wait");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        engine.flush_persistence().unwrap();
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));
        let second = engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        gate.wait_started(1);
        let second_tokens = engine.inner.pool.lock().unwrap().cache_tokens[0].clone();
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        let manual_b = model.parent().unwrap().join("manual-b.lokikv");
        let engine_save = engine.clone();
        let path_save = manual_b.clone();
        let save_thread = std::thread::spawn(move || engine_save.save_slot_to(0, &path_save));
        wait_for_pool_waiter(
            &engine,
            "manual save waiting for in-flight autosave",
            |pool| pool.reserve_waiters >= 1,
        );
        gate.release();
        let info = save_thread.join().unwrap().unwrap();
        assert_eq!(info.tokens, second_tokens.len());
        assert_eq!(auto_file_tokens(&manual_b), second_tokens);
        // The in-flight autosave completed first and wrote the completed state; the manual
        // save then captured exactly the same latest KV/token state.
        assert_eq!(auto_file_tokens(&auto_path), second_tokens);
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(
                pool.persisted_tokens[0].as_deref(),
                Some(second_tokens.as_slice())
            );
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
        }
        assert_eq!(
            engine
                .generate_text(&tiny_request(vec![7, 8, 9, 10]))
                .unwrap()
                .tokens,
            second.tokens
        );
        engine.flush_persistence().unwrap();
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn restore_and_erase_wait_for_inflight_autosave_and_never_leave_stale_file() {
        let model = temp_test_path("tiny-async-restore-wait.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-restore-wait");
        let manual = model.parent().unwrap().join("manual-restore.lokikv");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let prompt_b = vec![7u32, 8, 9, 10];
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        engine.flush_persistence().unwrap();
        let saved_a = engine.save_slot_to(0, &manual).unwrap();
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));
        let second = engine
            .generate_text(&tiny_request(prompt_b.clone()))
            .unwrap();
        gate.wait_started(1);
        let second_tokens = engine.inner.pool.lock().unwrap().cache_tokens[0].clone();
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        let engine_restore = engine.clone();
        let manual_restore = manual.clone();
        let restore_thread =
            std::thread::spawn(move || engine_restore.restore_slot_from(0, &manual_restore));
        wait_for_pool_waiter(&engine, "restore waiting for in-flight autosave", |pool| {
            pool.reserve_waiters >= 1
        });
        gate.release();
        let restored = restore_thread.join().unwrap().unwrap();
        assert_eq!(restored.tokens, saved_a.tokens);
        assert_eq!(engine.slot_statuses()[0].cached_tokens, saved_a.tokens);
        assert_eq!(
            engine.inner.pool.lock().unwrap().persisted_tokens[0],
            Some(Vec::new())
        );
        // The in-flight autosave wrote the second request's snapshot before restore ran;
        // restore superseded it and removed the stale auto file so no old state can survive
        // a restart and no pending job can overwrite the restored cache afterwards.
        assert!(
            !auto_path.exists(),
            "successful restore must remove the superseded auto file"
        );
        assert_eq!(
            engine.inner.pool.lock().unwrap().cache_tokens[0],
            auto_file_tokens(&manual)
        );
        assert_ne!(second_tokens, auto_file_tokens(&manual));

        // Erase resets and removes the stale auto file; no late job can recreate it.
        set_persistence_before_job_hook(&engine, None);
        engine.erase_slot_cache(0).unwrap();
        assert!(!auto_path.exists());
        assert_eq!(
            engine.inner.pool.lock().unwrap().persisted_tokens[0],
            Some(Vec::new())
        );
        // Next request full-prefills (the stale snapshot was not resurrected), reproduces the
        // original output, and its queued autosave reconciles the file.
        let third = engine
            .generate_text(&tiny_request(prompt_b.clone()))
            .unwrap();
        assert_eq!(third.stats.cached_prompt_tokens, 0);
        assert_eq!(third.tokens, second.tokens);
        engine.flush_persistence().unwrap();
        assert!(auto_path.exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.cache_tokens[0], second_tokens);
            assert_eq!(auto_file_tokens(&auto_path), pool.cache_tokens[0]);
            assert_eq!(
                pool.persisted_tokens[0].as_deref(),
                Some(pool.cache_tokens[0].as_slice())
            );
        }
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn clear_prompt_cache_cancels_queued_jobs_waits_for_inflight_and_removes_files() {
        let model = temp_test_path("tiny-async-clear.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-clear");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        gate.wait_started(1);
        engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.draining[0] && pool.draining[1]);
            assert_eq!(pool.jobs.len(), 1);
        }
        let engine_clear = engine.clone();
        let clear_thread = std::thread::spawn(move || engine_clear.clear_prompt_cache());
        wait_for_pool_waiter(&engine, "clear waiting for in-flight autosave", |pool| {
            pool.clear_waiters >= 1
        });
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.clearing);
            // Queued job on slot 1 was canceled and its slot released while clear waits.
            assert!(!pool.draining[1] && !pool.busy[1] && pool.free.contains(&1));
            assert!(pool.jobs.is_empty());
            assert_eq!(pool.active_job, Some(0));
        }
        gate.release();
        clear_thread.join().unwrap();
        for slot in 0..2 {
            let path = slot_cache::auto_cache_path(&cache_dir, fp, slot);
            assert!(
                !path.exists(),
                "auto file for slot {slot} must be removed by clear"
            );
        }
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert!(pool.cache_tokens.iter().all(|t| t.is_empty()));
            assert_eq!(
                pool.persisted_tokens,
                vec![Some(Vec::new()), Some(Vec::new())]
            );
        }
        // Clear canceled the queued job and removed the in-flight job's file; a fresh
        // request recomputes from scratch and its autosave writes only the used slot.
        set_persistence_before_job_hook(&engine, None);
        let out = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        assert_eq!(out.stats.cached_prompt_tokens, 0);
        engine.flush_persistence().unwrap();
        let used = (0..2)
            .find(|&slot| slot_cache::auto_cache_path(&cache_dir, fp, slot).exists())
            .expect("one auto file after fresh request");
        let other = 1 - used;
        assert!(!slot_cache::auto_cache_path(&cache_dir, fp, other).exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(
                auto_file_tokens(&slot_cache::auto_cache_path(&cache_dir, fp, used)),
                pool.cache_tokens[used]
            );
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert!(!pool.draining.iter().any(|&d| d));
        }
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn background_autosave_write_failure_records_warning_and_next_completion_retries() {
        let model = temp_test_path("tiny-async-fail.gguf");
        write_tiny_llama_model(&model);
        let root = model.parent().unwrap().to_path_buf();
        let cache_dir = root.join("pcache-fail");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        let prompt = vec![3u32, 4, 5, 6];
        // Make the cache directory unusable: replace it with a regular file so the worker's
        // directory creation/open fails.
        std::fs::remove_dir_all(&cache_dir).unwrap();
        std::fs::write(&cache_dir, b"blocker").unwrap();

        let out = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
        // Persistence failures never fail the completed request.
        assert!(!out.tokens.is_empty());
        engine.flush_persistence().unwrap();
        let warnings = engine.persistence_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("failed to persist prompt cache")),
            "{warnings:?}"
        );
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert_eq!(pool.persisted_tokens[0], None);
            assert!(!pool.cache_tokens[0].is_empty());
        }
        assert!(!auto_path.exists());

        // Repair the directory; the next completion sees unknown on-disk state, retries, and
        // writes a valid snapshot.
        std::fs::remove_file(&cache_dir).unwrap();
        std::fs::create_dir_all(&cache_dir).unwrap();
        let retry = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
        assert_eq!(retry.tokens, out.tokens);
        engine.flush_persistence().unwrap();
        assert_eq!(
            engine.persistence_warnings().len(),
            warnings.len(),
            "retry must succeed without new warnings"
        );
        assert!(auto_path.exists());
        let file_tokens = auto_file_tokens(&auto_path);
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(file_tokens, pool.cache_tokens[0]);
            assert_eq!(
                pool.persisted_tokens[0].as_deref(),
                Some(pool.cache_tokens[0].as_slice())
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn background_autosave_worker_panic_releases_slot_and_recovers_from_poisoned_pool() {
        let model = temp_test_path("tiny-async-panic.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-panic");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        let panic_once = Arc::new(AtomicBool::new(true));
        let flag = Arc::clone(&panic_once);
        set_persistence_before_job_hook(
            &engine,
            Some(Arc::new(move |_slot| {
                if flag.swap(false, AtomicOrdering::SeqCst) {
                    panic!("injected autosave worker panic");
                }
            })),
        );
        let prompt = vec![3u32, 4, 5, 6];
        let first = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
        // The worker catches the job panic, records a warning, and releases the slot.
        engine.flush_persistence().unwrap();
        let warnings = engine.persistence_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("panicked") && w.contains("injected autosave worker panic")),
            "{warnings:?}"
        );
        assert!(!auto_path.exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert_eq!(pool.persisted_tokens[0], None);
        }
        // Poison the pool mutex as a panic inside a component might; every lock path recovers
        // the guard, so the next completion still retries and persists.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = engine.inner.pool.lock().unwrap();
            panic!("poison pool mutex");
        }));
        assert!(engine.inner.pool.lock().is_err());
        set_persistence_before_job_hook(&engine, None);
        let second = engine.generate_text(&tiny_request(prompt)).unwrap();
        assert_eq!(second.tokens, first.tokens);
        engine.flush_persistence().unwrap();
        assert!(auto_path.exists());
        let file_tokens = auto_file_tokens(&auto_path);
        let pool = engine.inner.pool.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(file_tokens, pool.cache_tokens[0]);
        assert_eq!(
            pool.persisted_tokens[0].as_deref(),
            Some(file_tokens.as_slice())
        );
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn background_autosave_engine_drop_flushes_pending_jobs_and_restart_reuses_cache() {
        let model = temp_test_path("tiny-async-drop.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-drop");
        let prompt = vec![7u32, 8, 9, 10];
        let gate = WorkerGate::new();
        let saved_tokens_len;
        let saved_output;
        let auto_path;
        {
            let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
            auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
            set_persistence_before_job_hook(&engine, Some(gate.hook()));
            let out = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            gate.wait_started(1);
            assert!(!auto_path.exists());
            saved_tokens_len = engine.slot_statuses()[0].cached_tokens;
            saved_output = out.tokens;
            // Drop with the job blocked in the worker: Engine::drop joins the worker after
            // releasing the gate from a helper thread, so the pending snapshot is flushed
            // before drop returns (normal shutdown/restart persistence).
            let gate_release = gate.clone();
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(100));
                gate_release.release();
            });
            drop(engine);
            releaser.join().unwrap();
        }
        assert!(
            auto_path.exists(),
            "Engine::drop must flush pending autosave jobs"
        );
        assert_eq!(auto_file_tokens(&auto_path).len(), saved_tokens_len);

        // Restart with the same auto directory restores the flushed snapshot.
        let restarted = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        assert!(
            restarted.persistence_warnings().is_empty(),
            "{:?}",
            restarted.persistence_warnings()
        );
        assert_eq!(restarted.slot_statuses()[0].cached_tokens, saved_tokens_len);
        let out = restarted
            .generate_text(&tiny_request(prompt.clone()))
            .unwrap();
        assert_eq!(out.stats.cached_prompt_tokens, prompt.len() - 1);
        assert_eq!(out.tokens, saved_output);
        drop(restarted);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn background_autosave_concurrent_slots_flush_and_restart_restore_each_output() {
        let model = temp_test_path("tiny-async-concurrent.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-concurrent");
        let engine = tiny_engine(&model, 3, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));
        let prompts = vec![
            vec![3u32, 4, 5, 6],
            vec![7u32, 8, 9, 10],
            vec![11u32, 12, 13, 14],
        ];
        let mut handles = Vec::new();
        for prompt in &prompts {
            let engine = engine.clone();
            let req = tiny_request(prompt.clone());
            handles.push(std::thread::spawn(move || {
                engine.generate_text(&req).unwrap()
            }));
        }
        let mut outputs = Vec::new();
        for handle in handles {
            outputs.push(handle.join().unwrap());
        }
        // All three slots were handed off to the worker; at most one job per slot is queued
        // or active while every slot remains reserved (draining) from new requests.
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.draining.iter().all(|&d| d));
            let jobs_plus_active = pool.jobs.len() + usize::from(pool.active_job.is_some());
            assert!(jobs_plus_active <= prompts.len());
            for slot in 0..prompts.len() {
                let queued = pool.jobs.iter().any(|job| job.slot == slot);
                assert!(queued || pool.active_job == Some(slot), "slot {slot}");
            }
        }
        gate.release();
        engine.flush_persistence().unwrap();
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
            for slot in 0..prompts.len() {
                let path = slot_cache::auto_cache_path(&cache_dir, fp, slot);
                assert!(path.exists(), "slot {slot} auto file");
                let file_tokens = auto_file_tokens(&path);
                assert_eq!(file_tokens, pool.cache_tokens[slot]);
                assert_eq!(
                    pool.persisted_tokens[slot].as_deref(),
                    Some(pool.cache_tokens[slot].as_slice())
                );
            }
        }
        set_persistence_before_job_hook(&engine, None);
        drop(engine);
        // Restart restores every slot's prefix; each distinct prompt hits its cached slot and
        // reproduces the original output.
        let restarted = tiny_engine(&model, 3, KvCacheType::F16, Some(cache_dir.clone()));
        assert!(
            restarted.persistence_warnings().is_empty(),
            "{:?}",
            restarted.persistence_warnings()
        );
        assert_eq!(
            restarted
                .slot_statuses()
                .iter()
                .filter(|s| s.cached_tokens > 0)
                .count(),
            prompts.len()
        );
        for (prompt, output) in prompts.iter().zip(&outputs) {
            let out = restarted
                .generate_text(&tiny_request(prompt.clone()))
                .unwrap();
            assert!(
                out.stats.cached_prompt_tokens > 0,
                "prompt {prompt:?} missed restored cache"
            );
            assert_eq!(out.tokens, output.tokens);
        }
        drop(restarted);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn background_autosave_snapshot_matches_completed_state_across_speculative_logprobs_and_stop() {
        let model = temp_test_path("tiny-async-paths.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-paths");
        let engine = tiny_engine_with(
            &model,
            1,
            KvCacheType::F16,
            Some(cache_dir.clone()),
            SpeculativeMode::Prompt,
        );
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);

        // Speculative prompt-lookup greedy request with a repeated prompt so drafting runs.
        let spec_prompt = vec![3u32, 4, 3, 4, 3, 4];
        let mut spec_req = tiny_request(spec_prompt.clone());
        spec_req.params.ignore_eos = true;
        let spec_out = engine.generate_text(&spec_req).unwrap();
        assert!(!spec_out.tokens.is_empty());
        assert!(
            spec_out.stats.speculative_rounds > 0,
            "expected speculative rounds: {:?}",
            spec_out.stats
        );
        engine.flush_persistence().unwrap();
        let spec_cache = engine.inner.pool.lock().unwrap().cache_tokens[0].clone();
        assert_eq!(auto_file_tokens(&auto_path), spec_cache);
        assert!(spec_cache.starts_with(&spec_prompt));

        // Logprobs path.
        let logprob_prompt = vec![7u32, 8, 9, 10];
        let mut lp_req = tiny_request(logprob_prompt.clone());
        lp_req.params.ignore_eos = true;
        lp_req.logprobs = Some(LogprobsConfig { top: 2 });
        let lp_out = engine.generate_text(&lp_req).unwrap();
        assert_eq!(lp_out.token_logprobs.len(), lp_out.tokens.len());
        engine.flush_persistence().unwrap();
        let lp_cache = engine.inner.pool.lock().unwrap().cache_tokens[0].clone();
        assert_eq!(auto_file_tokens(&auto_path), lp_cache);
        assert!(lp_cache.starts_with(&logprob_prompt));

        // Stop-token path: find the greedy next token for a fresh prompt, then stop on it
        // before it is forwarded into KV, so the completed cache is exactly the prompt.
        let stop_prompt = vec![3u32, 4, 5, 6];
        let mut probe_req = tiny_request(stop_prompt.clone());
        probe_req.params.ignore_eos = true;
        let probe = engine.generate_text(&probe_req).unwrap();
        engine.flush_persistence().unwrap();
        let first_generated = probe.tokens[0];
        let mut stop_req = tiny_request(stop_prompt.clone());
        stop_req.params.ignore_eos = true;
        stop_req.params.stop_token_ids = vec![first_generated];
        let stop_out = engine.generate_text(&stop_req).unwrap();
        assert_eq!(stop_out.finish_reason, FinishReason::Stop);
        assert!(stop_out.tokens.is_empty());
        engine.flush_persistence().unwrap();
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.cache_tokens[0], stop_prompt);
            assert_eq!(auto_file_tokens(&auto_path), stop_prompt);
            assert_eq!(
                pool.persisted_tokens[0].as_deref(),
                Some(stop_prompt.as_slice())
            );
        }

        // Restart restores the stopped-request snapshot (prompt-only KV) and reproduces the
        // probe completion with the prompt prefix reused.
        drop(engine);
        let restarted = tiny_engine_with(
            &model,
            1,
            KvCacheType::F16,
            Some(cache_dir.clone()),
            SpeculativeMode::Prompt,
        );
        assert!(
            restarted.persistence_warnings().is_empty(),
            "{:?}",
            restarted.persistence_warnings()
        );
        assert_eq!(
            restarted.slot_statuses()[0].cached_tokens,
            stop_prompt.len()
        );
        let mut replay_req = tiny_request(stop_prompt.clone());
        replay_req.params.ignore_eos = true;
        let replay = restarted.generate_text(&replay_req).unwrap();
        assert_eq!(replay.stats.cached_prompt_tokens, stop_prompt.len() - 1);
        assert_eq!(replay.tokens, probe.tokens);
        drop(restarted);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn cancelled_request_after_cached_state_queues_removal_and_removes_stale_auto_file() {
        let model = temp_test_path("tiny-async-cancel-remove.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-cancel-remove");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        engine.flush_persistence().unwrap();
        assert!(auto_path.exists());
        let cancel = AtomicBool::new(true);
        let cancelled = engine
            .generate(&tiny_request(vec![7, 8, 9, 10]), Some(&cancel), |_| {})
            .unwrap();
        assert_eq!(cancelled.stats.finish_reason, FinishReason::Cancelled);
        assert!(cancelled.tokens.is_empty());
        // The request reset the slot to zero tokens, so the stale auto file is removed by a
        // queued removal job (no snapshot write) and on-disk state is reconciled as empty.
        engine.flush_persistence().unwrap();
        assert!(!auto_path.exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.cache_tokens[0].is_empty());
            assert_eq!(pool.persisted_tokens[0], Some(Vec::new()));
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
        }
        let after = engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        assert_eq!(after.stats.cached_prompt_tokens, 0);
        engine.flush_persistence().unwrap();
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn manual_op_release_notify_all_wakes_mixed_waiters() {
        let model = temp_test_path("tiny-async-notify-all.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-notify-all");
        let manual = model.parent().unwrap().join("manual-notify.lokikv");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));

        // Hold slot 0 with a manual operation while slot 1 completes a request whose
        // autosave job the worker pops and blocks in the gate hook.
        let op = SlotOpGuard::reserve(&engine.inner, 0, ReserveMode::WaitPersistence).unwrap();
        let first = engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        gate.wait_started(1);
        let first_tokens_len = engine.inner.pool.lock().unwrap().cache_tokens[1].len();

        // Mixed waiters on the shared pool condvar: an acquire waiter (slot 0 busy / slot 1
        // draining), a reserve waiter on the draining slot, and a flush waiter.
        let engine_req = engine.clone();
        let req = tiny_request(vec![3, 4, 5, 6]);
        let req_thread = std::thread::spawn(move || engine_req.generate_text(&req));
        wait_for_pool_waiter(&engine, "acquire waiter", |pool| pool.acquire_waiters >= 1);
        let engine_save = engine.clone();
        let manual_save = manual.clone();
        let save_thread = std::thread::spawn(move || engine_save.save_slot_to(1, &manual_save));
        wait_for_pool_waiter(&engine, "reserve waiter", |pool| pool.reserve_waiters >= 1);
        let engine_flush = engine.clone();
        let flush_thread = std::thread::spawn(move || engine_flush.flush_persistence());
        wait_for_pool_waiter(&engine, "flush waiter", |pool| pool.flush_waiters >= 1);

        // Releasing the manual operation must wake ALL waiters with notify_all: the acquire
        // waiter has to observe free slot 0 and complete even though the worker is still
        // blocked and the reserve/flush waiters remain unsatisfied.
        drop(op);
        wait_for_pool_waiter(&engine, "acquire waiter woken by release", |pool| {
            pool.acquire_waiters == 0
        });
        let out = req_thread.join().unwrap().unwrap();
        assert!(!out.tokens.is_empty());
        assert!(out.stats.prompt_tokens >= 4);
        {
            let pool = engine.inner.pool.lock().unwrap();
            // Slot 0 finished its request and queued a second autosave job, while the worker
            // is still blocked on slot 1's active job.
            assert_eq!(pool.active_job, Some(1));
            assert_eq!(pool.jobs.len(), 1);
            assert!(pool.draining[0] && pool.draining[1]);
        }

        gate.release();
        let saved = save_thread.join().unwrap().unwrap();
        assert_eq!(saved.tokens, first_tokens_len);
        flush_thread.join().unwrap().unwrap();
        assert!(auto_files(&cache_dir).len() == 2);
        assert_eq!(
            auto_file_tokens(&manual),
            auto_file_tokens(&slot_cache::auto_cache_path(&cache_dir, fp, 1))
        );
        assert!(!first.tokens.is_empty());
        assert!(engine.persistence_warnings().is_empty());
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn successful_restore_supersedes_queued_autosave_and_removes_stale_auto_file() {
        let model = temp_test_path("tiny-async-restore-supersede.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-restore-supersede");
        let manual = model
            .parent()
            .unwrap()
            .join("manual-restore-supersede.lokikv");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;

        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        engine.flush_persistence().unwrap();
        let manual_saved = engine.save_slot_to(0, &manual).unwrap();
        let manual_tokens = auto_file_tokens(&manual);
        assert_eq!(manual_tokens.len(), manual_saved.tokens);

        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));
        // Active job on one slot, queued job on the other.
        engine
            .generate_text(&tiny_request(vec![11, 12, 13, 14]))
            .unwrap();
        gate.wait_started(1);
        let active_slot = engine.inner.pool.lock().unwrap().active_job.unwrap();
        engine
            .generate_text(&tiny_request(vec![20, 21, 22, 23]))
            .unwrap();
        let queued_slot = {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.jobs.len(), 1);
            let slot = pool.jobs.front().unwrap().slot;
            assert_ne!(slot, active_slot);
            assert!(pool.draining[slot] && pool.draining[active_slot]);
            slot
        };
        let queued_auto = slot_cache::auto_cache_path(&cache_dir, fp, queued_slot);

        // Restore validation succeeds; Supersede cancels the queued job immediately without
        // waiting for the worker blocked on the other slot, applies the snapshot, and removes
        // the slot's stale auto file.
        let restored = engine.restore_slot_from(queued_slot, &manual).unwrap();
        assert_eq!(restored.tokens, manual_saved.tokens);
        assert!(!queued_auto.exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.jobs.is_empty());
            assert!(!pool.draining[queued_slot] && !pool.busy[queued_slot]);
            assert!(pool.free.contains(&queued_slot));
            assert_eq!(pool.cache_tokens[queued_slot], manual_tokens);
            assert_eq!(pool.persisted_tokens[queued_slot], Some(Vec::new()));
            assert!(pool.draining[active_slot]);
            assert_eq!(pool.active_job, Some(active_slot));
        }

        gate.release();
        engine.flush_persistence().unwrap();
        assert!(!queued_auto.exists());
        let active_auto = slot_cache::auto_cache_path(&cache_dir, fp, active_slot);
        assert!(active_auto.exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(
                auto_file_tokens(&active_auto),
                pool.cache_tokens[active_slot]
            );
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
        }
        assert!(engine.persistence_warnings().is_empty());
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn successful_restore_removes_stale_auto_file_so_restart_does_not_resurrect_old_cache() {
        let model = temp_test_path("tiny-async-restore-restart.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-restore-restart");
        let manual = model
            .parent()
            .unwrap()
            .join("manual-restore-restart.lokikv");
        let prompt_a = vec![3u32, 4, 5, 6];
        let prompt_b = vec![7u32, 8, 9, 10];
        let auto_path;
        let out_a;
        {
            let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
            auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
            out_a = engine
                .generate_text(&tiny_request(prompt_a.clone()))
                .unwrap();
            engine.flush_persistence().unwrap();
            let manual_saved = engine.save_slot_to(0, &manual).unwrap();
            let manual_tokens = auto_file_tokens(&manual);
            assert_eq!(manual_tokens.len(), manual_saved.tokens);

            engine
                .generate_text(&tiny_request(prompt_b.clone()))
                .unwrap();
            engine.flush_persistence().unwrap();
            assert!(auto_path.exists());
            assert_ne!(auto_file_tokens(&auto_path), manual_tokens);
            assert_ne!(
                engine.inner.pool.lock().unwrap().cache_tokens[0],
                manual_tokens
            );

            // Successful restore removes the stale auto file and leaves the slot restored in
            // memory only; nothing pre-restore survives on disk.
            let restored = engine.restore_slot_from(0, &manual).unwrap();
            assert_eq!(restored.tokens, manual_saved.tokens);
            assert!(!auto_path.exists());
            assert_eq!(
                engine.inner.pool.lock().unwrap().persisted_tokens[0],
                Some(Vec::new())
            );
            assert_eq!(
                engine.inner.pool.lock().unwrap().cache_tokens[0],
                manual_tokens
            );
            engine.flush_persistence().unwrap();
            assert!(!auto_path.exists());
        }
        // Restart sees no auto snapshot: pre-restore auto cache is not resurrected.
        let restarted = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        assert!(restarted.persistence_warnings().is_empty());
        assert_eq!(restarted.slot_statuses()[0].cached_tokens, 0);
        let replay = restarted
            .generate_text(&tiny_request(prompt_a.clone()))
            .unwrap();
        assert_eq!(replay.stats.cached_prompt_tokens, 0);
        assert_eq!(replay.tokens, out_a.tokens);
        restarted.flush_persistence().unwrap();
        assert_eq!(
            auto_file_tokens(&auto_path),
            restarted.inner.pool.lock().unwrap().cache_tokens[0]
        );
        drop(restarted);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn validation_failed_restore_preserves_pending_autosave() {
        let model = temp_test_path("tiny-async-invalid-restore.gguf");
        write_tiny_llama_model(&model);
        let root = model.parent().unwrap();
        let cache_dir = root.join("pcache-invalid-restore");
        let corrupt = root.join("corrupt-restore.lokikv");
        std::fs::write(&corrupt, b"LOKI-KV1 broken snapshot").unwrap();
        let missing = root.join("missing-restore.lokikv");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));

        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        gate.wait_started(1);
        engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        let queued_tokens = {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.active_job, Some(0));
            assert_eq!(pool.jobs.len(), 1);
            assert_eq!(pool.jobs.front().unwrap().slot, 1);
            pool.cache_tokens[1].clone()
        };
        let auto_path_1 = slot_cache::auto_cache_path(&cache_dir, fp, 1);
        assert!(!auto_path_1.exists());

        // Validation errors (corrupt, missing, and on the active draining slot) must not
        // reserve/cancel the queued autosave jobs or disturb slot state.
        let err = engine.restore_slot_from(1, &corrupt).unwrap_err();
        assert!(matches!(err, EngineError::InvalidSnapshot(_)), "{err}");
        let err = engine.restore_slot_from(1, &missing).unwrap_err();
        assert!(matches!(err, EngineError::SnapshotNotFound(_)), "{err}");
        let err = engine.restore_slot_from(0, &corrupt).unwrap_err();
        assert!(matches!(err, EngineError::InvalidSnapshot(_)), "{err}");
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.draining[0] && pool.draining[1]);
            assert!(pool.busy[0] && pool.busy[1]);
            assert_eq!(pool.active_job, Some(0));
            assert_eq!(pool.jobs.len(), 1);
            assert_eq!(pool.jobs.front().unwrap().slot, 1);
            assert_eq!(pool.cache_tokens[1], queued_tokens);
            assert_eq!(pool.persisted_tokens[1], Some(Vec::new()));
            assert!(!pool.free.contains(&1));
        }
        assert!(!auto_path_1.exists());

        // The preserved queued job completes after the gate opens and writes its auto file.
        gate.release();
        engine.flush_persistence().unwrap();
        assert!(auto_path_1.exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(auto_file_tokens(&auto_path_1), queued_tokens);
            assert_eq!(
                pool.persisted_tokens[1].as_deref(),
                Some(queued_tokens.as_slice())
            );
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
        }
        assert!(engine.persistence_warnings().is_empty());
        drop(engine);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn clear_during_active_job_with_admitted_request_leaves_no_auto_files() {
        let model = temp_test_path("tiny-async-clear-race.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-clear-race");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));

        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        gate.wait_started(1);
        engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        let engine_clear = engine.clone();
        let clear_thread = std::thread::spawn(move || engine_clear.clear_prompt_cache());
        wait_for_pool_waiter(&engine, "clear waiting for active autosave", |pool| {
            pool.clear_waiters >= 1
        });
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.clearing);
            assert!(pool.jobs.is_empty());
            assert_eq!(pool.active_job, Some(0));
            assert!(pool.draining[0]);
            assert!(!pool.draining[1] && !pool.busy[1] && pool.free.contains(&1));
        }

        // A request admitted on the freed slot while clear waits for the active job must
        // complete normally, skip old-epoch persistence, and be wiped by the final pass.
        let admitted = engine
            .generate_text(&tiny_request(vec![20, 21, 22, 23]))
            .unwrap();
        assert!(!admitted.tokens.is_empty());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.clearing);
            assert!(
                pool.jobs.is_empty(),
                "no old-epoch autosave job may be enqueued"
            );
            assert_eq!(pool.active_job, Some(0));
            assert!(!pool.draining[1] && !pool.busy[1] && pool.free.contains(&1));
            assert_eq!(pool.persisted_tokens[1], None);
            assert!(!pool.cache_tokens[1].is_empty());
        }

        gate.release();
        clear_thread.join().unwrap();
        assert!(
            auto_files(&cache_dir).is_empty(),
            "clear must leave no auto files even after active/in-flight completions"
        );
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.clearing);
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert!(pool.cache_tokens.iter().all(|tokens| tokens.is_empty()));
            assert_eq!(
                pool.persisted_tokens,
                vec![Some(Vec::new()), Some(Vec::new())]
            );
        }
        assert!(
            engine.persistence_warnings().is_empty(),
            "{:?}",
            engine.persistence_warnings()
        );

        // Engine remains healthy: fresh request recomputes and persists a new auto file.
        let fresh = engine
            .generate_text(&tiny_request(vec![20, 21, 22, 23]))
            .unwrap();
        assert_eq!(fresh.stats.cached_prompt_tokens, 0);
        engine.flush_persistence().unwrap();
        let files = auto_files(&cache_dir);
        assert_eq!(files.len(), 1);
        let used = (0..2)
            .find(|&slot| files[0] == slot_cache::auto_cache_path(&cache_dir, fp, slot))
            .expect("auto file belongs to a slot");
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(auto_file_tokens(&files[0]), pool.cache_tokens[used]);
            assert_eq!(
                pool.persisted_tokens[used].as_deref(),
                Some(pool.cache_tokens[used].as_slice())
            );
        }
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn concurrent_flush_callers_wait_and_succeed() {
        let model = temp_test_path("tiny-async-concurrent-flush.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-concurrent-flush");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        gate.wait_started(1);
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let engine = engine.clone();
                std::thread::spawn(move || engine.flush_persistence())
            })
            .collect();
        wait_for_pool_waiter(&engine, "four concurrent flush waiters", |pool| {
            pool.flush_waiters >= 4
        });
        assert!(!auto_path.exists());
        gate.release();
        for thread in threads {
            thread.join().unwrap().unwrap();
        }
        assert!(auto_path.exists());
        assert!(engine.persistence_warnings().is_empty());
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn dead_worker_recovered_even_with_free_slots_and_flush_errors() {
        let model = temp_test_path("tiny-async-dead-free.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-dead-free");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;
        arm_persistence_worker_exit(&engine);
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        wait_until("worker to pop job and die", || {
            engine
                .inner
                .persistence
                .as_ref()
                .and_then(|worker| worker.handle.as_ref())
                .is_some_and(|handle| handle.is_finished())
        });
        // The worker's exit guard already recovered every reserved slot, recorded the
        // dead-worker flag, warned, and woke waiters (even while other slots are free).
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.worker_exited);
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
            assert_eq!(pool.persisted_tokens[0], None);
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert!(
                pool.free.contains(&1),
                "slot 1 was free alongside recovered slot 0"
            );
        }
        let warnings = engine.persistence_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("worker stopped unexpectedly")
                    && w.contains("recovered slots [0]")),
            "{warnings:?}"
        );

        // A new request on free slot 1 must observe the dead worker and fall back to
        // synchronous persistence on completion.
        let second = engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        assert!(!second.tokens.is_empty());
        let used_slot = {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            let used = (0..2)
                .find(|&slot| slot == 0 && pool.persisted_tokens[slot].is_some())
                .or_else(|| (0..2).find(|&slot| pool.persisted_tokens[slot].is_some()))
                .expect("used slot persisted synchronously after worker death");
            assert_eq!(
                pool.persisted_tokens[used].as_deref(),
                Some(pool.cache_tokens[used].as_slice())
            );
            assert_eq!(
                auto_file_tokens(&slot_cache::auto_cache_path(&cache_dir, fp, used)),
                pool.cache_tokens[used]
            );
            used
        };
        // Slot 0 was recovered (its autosave was never written); the new request persisted its
        // own slot synchronously (whichever free slot it acquired).
        assert!(used_slot < 2);

        let err = engine.flush_persistence().unwrap_err();
        assert!(
            matches!(&err, EngineError::Inference(msg) if msg.contains("worker stopped unexpectedly")),
            "{err}"
        );
        assert!(engine.persistence_warnings().len() > warnings.len());
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn flush_persistence_errors_on_worker_death_and_recovers_reserved_slots() {
        let model = temp_test_path("tiny-async-dead-flush.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-dead-flush");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        arm_persistence_worker_exit(&engine);
        let out = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        wait_until("dead worker exit guard recovery", || {
            let pool = engine.inner.pool.lock().unwrap();
            pool.worker_exited
        });
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert_eq!(pool.persisted_tokens[0], None);
        }
        let warnings = engine.persistence_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("worker stopped unexpectedly")
                    && w.contains("recovered slots [0]")),
            "{warnings:?}"
        );
        let err = engine.flush_persistence().unwrap_err();
        assert!(
            matches!(&err, EngineError::Inference(msg) if msg.contains("worker stopped unexpectedly")),
            "{err}"
        );
        assert!(!auto_path.exists());
        assert!(engine.persistence_warnings().len() > warnings.len());

        // Slot remains usable; with the worker dead, completion falls back to synchronous
        // persistence and writes the auto file directly.
        let retry = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        assert_eq!(retry.tokens, out.tokens);
        assert!(auto_path.exists());
        assert_eq!(
            auto_file_tokens(&auto_path),
            engine.inner.pool.lock().unwrap().cache_tokens[0]
        );
        assert!(engine.flush_persistence().is_err());
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn worker_exit_during_shutdown_recovers_pending_jobs_and_guards_recovery_panics() {
        let model = temp_test_path("tiny-async-drop-recovery.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-drop-recovery");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;
        let warnings = Arc::clone(&engine.inner.warnings);
        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));
        // Panic during shutdown recovery for slot 1's pending snapshot (job 0 on slot 0 still
        // runs through the worker's normal in_write hook without panicking).
        set_persistence_in_write_hook(
            &engine,
            Some(Arc::new(|slot| {
                if slot == 1 {
                    panic!("injected shutdown recovery panic");
                }
            })),
        );
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        gate.wait_started(1);
        engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        let tokens_0 = {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.active_job, Some(0));
            assert_eq!(pool.jobs.len(), 1);
            pool.cache_tokens[0].clone()
        };
        // Arm termination on the worker's next pop (job 1), and release the gate only after
        // Engine::drop has set shutdown=true so the exit guard leaves recovery to Drop.
        arm_persistence_worker_exit(&engine);
        let gate_release = gate.clone();
        // Hold only the pool Arc: holding an `Arc<Inner>` would keep Inner alive and prevent
        // Engine::drop from running PersistenceWorker::drop (which sets `shutdown`).
        let pool_release = Arc::clone(&engine.inner.pool);
        let releaser = std::thread::spawn(move || {
            wait_until("engine drop sets worker shutdown", || {
                pool_release
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .shutdown
            });
            gate_release.release();
        });
        drop(engine);
        releaser.join().unwrap();
        let auto0 = slot_cache::auto_cache_path(&cache_dir, fp, 0);
        let auto1 = slot_cache::auto_cache_path(&cache_dir, fp, 1);
        assert!(auto0.exists(), "worker-written slot 0 snapshot");
        assert_eq!(auto_file_tokens(&auto0), tokens_0);
        assert!(
            !auto1.exists(),
            "panic-guarded shutdown recovery must not leave a partial slot 1 file"
        );
        let recorded = warnings.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert!(
            recorded.iter().any(|w| w.contains("panicked on shutdown")
                && w.contains("injected persistence worker termination")),
            "{recorded:?}"
        );
        assert!(
            recorded
                .iter()
                .any(|w| w.contains("unfinished jobs") && w.contains("synchronous flush")),
            "{recorded:?}"
        );
        assert!(
            recorded
                .iter()
                .any(|w| w.contains("failed to flush prompt cache")
                    && w.contains("shutdown recovery panicked")
                    && w.contains("injected shutdown recovery panic")),
            "{recorded:?}"
        );
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn spawn_failure_falls_back_to_synchronous_persistence() {
        let model = temp_test_path("tiny-async-spawn-fail.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-spawn-fail");
        let prompt = vec![3u32, 4, 5, 6];
        let fp;
        let out;
        {
            force_next_persistence_worker_spawn_failure();
            let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
            fp = engine.inner.fingerprint;
            assert!(engine.inner.persistence.is_none());
            let warnings = engine.persistence_warnings();
            assert!(
                warnings.iter().any(|w| w
                    .contains("failed to start prompt-cache persistence worker")
                    && w.contains("injected persistence worker spawn failure")),
                "{warnings:?}"
            );
            assert!(engine.flush_persistence().is_ok());
            let auto_path = slot_cache::auto_cache_path(&cache_dir, fp, 0);
            out = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
            // Synchronous fallback writes the file before generate returns.
            assert!(auto_path.exists());
            let file_tokens = auto_file_tokens(&auto_path);
            {
                let pool = engine.inner.pool.lock().unwrap();
                assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
                assert!(pool.jobs.is_empty() && pool.active_job.is_none());
                assert_eq!(file_tokens, pool.cache_tokens[0]);
                assert_eq!(
                    pool.persisted_tokens[0].as_deref(),
                    Some(pool.cache_tokens[0].as_slice())
                );
            }
        }
        // Restart normally: the synchronously written snapshot restores the cached prefix.
        let restarted = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        assert!(restarted.inner.persistence.is_some());
        assert!(restarted.persistence_warnings().is_empty());
        assert!(restarted.slot_statuses()[0].cached_tokens > 0);
        let replay = restarted
            .generate_text(&tiny_request(prompt.clone()))
            .unwrap();
        assert_eq!(replay.stats.cached_prompt_tokens, prompt.len() - 1);
        assert_eq!(replay.tokens, out.tokens);
        restarted.flush_persistence().unwrap();
        // Identical repeat skip still applies after restart.
        let auto_path = slot_cache::auto_cache_path(&cache_dir, fp, 0);
        let sentinel = b"sentinel: sync-fallback restart skip";
        std::fs::write(&auto_path, sentinel).unwrap();
        let repeat = restarted.generate_text(&tiny_request(prompt)).unwrap();
        assert_eq!(repeat.tokens, out.tokens);
        restarted.flush_persistence().unwrap();
        assert_eq!(std::fs::read(&auto_path).unwrap(), sentinel);
        drop(restarted);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn worker_snapshot_panic_poisons_runner_and_recovers() {
        let model = temp_test_path("tiny-async-snapshot-panic.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-snapshot-panic");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        let panic_once = Arc::new(AtomicBool::new(true));
        let flag = Arc::clone(&panic_once);
        set_persistence_in_write_hook(
            &engine,
            Some(Arc::new(move |_slot| {
                if flag.swap(false, AtomicOrdering::SeqCst) {
                    panic!("injected snapshot write panic");
                }
            })),
        );
        let prompt = vec![3u32, 4, 5, 6];
        let first = engine.generate_text(&tiny_request(prompt.clone())).unwrap();
        engine.flush_persistence().unwrap();
        let warnings = engine.persistence_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("panicked") && w.contains("injected snapshot write panic")),
            "{warnings:?}"
        );
        assert!(!auto_path.exists());
        // The panic happened while the worker held the slot runner lock, poisoning it; the
        // slot is still released and every subsequent lock path recovers the guard.
        assert!(engine.inner.slots[0].lock().is_err());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert_eq!(pool.persisted_tokens[0], None);
        }

        set_persistence_in_write_hook(&engine, None);
        let second = engine.generate_text(&tiny_request(prompt)).unwrap();
        assert_eq!(second.tokens, first.tokens);
        engine.flush_persistence().unwrap();
        assert_eq!(engine.persistence_warnings().len(), warnings.len());
        assert!(auto_path.exists());
        let file_tokens = auto_file_tokens(&auto_path);
        let pool = engine.inner.pool.lock().unwrap();
        assert_eq!(file_tokens, pool.cache_tokens[0]);
        assert_eq!(
            pool.persisted_tokens[0].as_deref(),
            Some(file_tokens.as_slice())
        );
        drop(pool);
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_worker_runner_lock_does_not_block_other_slot_decode() {
        // This test pauses the autosave worker in the test hook after it locks slot 0's
        // runner and before write_slot_snapshot/GPU readback starts. It verifies runner-lock
        // and pool-mutex independence for another slot's GPU decode, not overlap between the
        // actual GPU snapshot readback and decode.
        if crate::gpu_headless::open().is_none() {
            eprintln!(
                "skipping gpu_worker_runner_lock_does_not_block_other_slot_decode: no usable wgpu adapter"
            );
            return;
        }
        let model = temp_test_path("tiny-gpu-async-overlap.gguf");
        write_tiny_llama_model(&model);
        let root = model.parent().unwrap().to_path_buf();
        let cache_dir = root.join("pcache-gpu-overlap");
        let options = EngineOptions {
            context_size: Some(32),
            device: Device::Gpu,
            max_slots: 2,
            prompt_cache: true,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::All,
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            speculative: SpeculativeMode::Off,
            draft_model: None,
            mmproj: None,
            image_max_pixels: None,
            draft_max: DEFAULT_DRAFT_MAX,
            prompt_cache_dir: Some(cache_dir.clone()),
            parking_mib: None,
            disk_cache: None,
            kv_page_dir: None,
            kv_pool_mib: None,
            kv_page_kib: None,
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: MoeExpertFormat::Auto,
            moe_fast_path: MoeFastPath::Off,
            max_materialize_bytes: None,
            offload_mode: OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        };
        let engine = match Engine::load(&model, options) {
            Ok(engine) => engine,
            Err(e) => {
                eprintln!("skipping gpu_worker_runner_lock_does_not_block_other_slot_decode: {e}");
                let _ = std::fs::remove_dir_all(&root);
                return;
            }
        };
        let fp = engine.inner.fingerprint;
        let gate = WorkerGate::new();
        // Pause the worker after it locks slot 0's runner and before the GPU snapshot/write.
        set_persistence_in_write_hook(&engine, Some(gate.hook()));
        let first = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        gate.wait_started(1);
        assert!(
            engine.inner.slots[0].try_lock().is_err(),
            "worker must hold slot 0's runner while blocked before snapshot"
        );
        // Slot 1 decodes on the GPU while slot 0 is draining and its runner lock is held by
        // the autosave worker; decoding must not block on the pool mutex or slot 0 runner.
        let second = engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        assert!(!first.tokens.is_empty());
        assert!(!second.tokens.is_empty());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.active_job, Some(0));
            assert_eq!(pool.jobs.len(), 1);
            assert_eq!(pool.jobs.front().unwrap().slot, 1);
            assert!(pool.draining[0] && pool.draining[1]);
        }
        gate.release();
        engine.flush_persistence().unwrap();
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(
                auto_file_tokens(&slot_cache::auto_cache_path(&cache_dir, fp, 0)),
                pool.cache_tokens[0]
            );
            assert_eq!(
                auto_file_tokens(&slot_cache::auto_cache_path(&cache_dir, fp, 1)),
                pool.cache_tokens[1]
            );
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
        }
        assert!(engine.persistence_warnings().is_empty());
        drop(engine);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn worker_death_wakes_parked_flush_and_save_waiters() {
        use std::sync::mpsc;
        use std::time::Duration;

        let model = temp_test_path("tiny-async-death-wake.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-death-wake");
        let manual = model.parent().unwrap().join("manual-death-wake.lokikv");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        let exit_gate = WorkerGate::new();
        set_persistence_before_worker_exit_hook(&engine, Some(exit_gate.hook()));
        arm_persistence_worker_exit(&engine);
        let out = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        exit_gate.wait_started(1);
        let expected_tokens = {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.active_job, Some(0));
            assert!(pool.draining[0] && pool.busy[0]);
            pool.cache_tokens[0].clone()
        };

        // Park flush and manual-save waiters on the pool condvar BEFORE the worker dies.
        let (flush_tx, flush_rx) = mpsc::channel();
        let engine_flush = engine.clone();
        let flush_thread = std::thread::spawn(move || {
            let result = engine_flush.flush_persistence();
            let _ = flush_tx.send(());
            result
        });
        wait_for_pool_waiter(&engine, "flush waiter parked before worker death", |pool| {
            pool.flush_waiters >= 1
        });
        let (save_tx, save_rx) = mpsc::channel();
        let engine_save = engine.clone();
        let manual_save = manual.clone();
        let save_thread = std::thread::spawn(move || {
            let result = engine_save.save_slot_to(0, &manual_save);
            let _ = save_tx.send(());
            result
        });
        wait_for_pool_waiter(&engine, "save waiter parked before worker death", |pool| {
            pool.reserve_waiters >= 1
        });

        // The worker panics outside the per-job catch: its exit guard must recover the slot,
        // set worker_exited, warn, and notify_all so both parked waiters return promptly.
        exit_gate.release();
        flush_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("flush waiter must wake when the worker dies");
        save_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("save waiter must wake when the worker dies");
        let flush_result = flush_thread.join().unwrap();
        let save_result = save_thread.join().unwrap();
        assert!(
            matches!(&flush_result, Err(EngineError::Inference(msg)) if msg.contains("stopped unexpectedly")),
            "{flush_result:?}"
        );
        let saved = save_result.expect("manual save should acquire the recovered slot");
        assert_eq!(saved.tokens, expected_tokens.len());
        assert_eq!(auto_file_tokens(&manual), expected_tokens);
        assert!(
            !auto_path.exists(),
            "worker died before writing its snapshot; exit recovery leaves persisted unknown"
        );
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.worker_exited);
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert_eq!(pool.persisted_tokens[0], None);
        }
        let warnings = engine.persistence_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("worker stopped unexpectedly")
                    && w.contains("recovered slots [0]")),
            "{warnings:?}"
        );
        assert!(!out.tokens.is_empty());
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn worker_death_wakes_parked_acquire_and_recovers_multiple_reserved_slots() {
        use std::sync::mpsc;
        use std::time::Duration;

        let model = temp_test_path("tiny-async-death-multi.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-death-multi");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        let exit_gate = WorkerGate::new();
        set_persistence_before_worker_exit_hook(&engine, Some(exit_gate.hook()));
        arm_persistence_worker_exit(&engine);
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        exit_gate.wait_started(1);
        engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.active_job, Some(0));
            assert_eq!(pool.jobs.len(), 1);
            assert_eq!(pool.jobs.front().unwrap().slot, 1);
            assert!(pool.draining[0] && pool.draining[1]);
            assert!(pool.busy[0] && pool.busy[1]);
            assert!(pool.free.is_empty());
        }

        // Park a request on acquire_slot while both slots are reserved by the dying worker.
        let (req_tx, req_rx) = mpsc::channel();
        let engine_req = engine.clone();
        let req_thread = std::thread::spawn(move || {
            let result = engine_req.generate_text(&tiny_request(vec![3, 4, 5, 6]));
            let _ = req_tx.send(());
            result
        });
        wait_for_pool_waiter(
            &engine,
            "acquire waiter parked before worker death",
            |pool| pool.acquire_waiters >= 1,
        );
        exit_gate.release();
        req_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("acquire waiter must wake when the worker dies");
        let out = req_thread.join().unwrap().unwrap();
        assert!(!out.tokens.is_empty());
        let warnings = engine.persistence_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("worker stopped unexpectedly")
                    && w.contains("recovered slots [0, 1]")),
            "{warnings:?}"
        );
        let auto_path;
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.worker_exited);
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
            // Both slots were recovered, then the request acquired one and persisted its cache
            // synchronously (worker dead) into that slot.
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            let used = (0..2)
                .find(|&slot| pool.persisted_tokens[slot].is_some())
                .expect("one slot persisted synchronously");
            assert_eq!(pool.persisted_tokens[1 - used], None);
            assert_eq!(
                pool.persisted_tokens[used].as_deref(),
                Some(pool.cache_tokens[used].as_slice())
            );
            auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, used);
            assert_eq!(auto_file_tokens(&auto_path), pool.cache_tokens[used]);
        }
        assert!(engine.flush_persistence().is_err());
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn clear_with_dead_worker_active_job_finishes_and_does_not_hang() {
        use std::sync::mpsc;
        use std::time::Duration;

        let model = temp_test_path("tiny-async-clear-dead.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-clear-dead");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let exit_gate = WorkerGate::new();
        set_persistence_before_worker_exit_hook(&engine, Some(exit_gate.hook()));
        arm_persistence_worker_exit(&engine);
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        exit_gate.wait_started(1);

        let (clear_tx, clear_rx) = mpsc::channel();
        let engine_clear = engine.clone();
        let clear_thread = std::thread::spawn(move || {
            engine_clear.clear_prompt_cache();
            let _ = clear_tx.send(());
        });
        wait_for_pool_waiter(
            &engine,
            "clear waiting for active job before death",
            |pool| pool.clear_waiters >= 1,
        );
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.clearing);
            assert_eq!(pool.active_job, Some(0));
        }
        exit_gate.release();
        clear_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("clear waiter must wake when the worker dies");
        clear_thread.join().unwrap();
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.clearing);
            assert!(pool.worker_exited);
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert!(pool.cache_tokens[0].is_empty());
            assert_eq!(pool.persisted_tokens[0], Some(Vec::new()));
        }
        assert!(auto_files(&cache_dir).is_empty());
        let warnings = engine.persistence_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("worker stopped unexpectedly")
                    && w.contains("recovered slots [0]")),
            "{warnings:?}"
        );
        // Engine remains usable; dead worker falls back to synchronous persistence.
        let out = engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        assert!(!out.tokens.is_empty());
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        assert!(auto_path.exists());
        assert_eq!(
            auto_file_tokens(&auto_path),
            engine.inner.pool.lock().unwrap().cache_tokens[0]
        );
        assert!(engine.flush_persistence().is_err());
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn clear_waits_for_sync_fallback_and_prevents_auto_file_resurrection() {
        use std::sync::mpsc;
        use std::time::Duration;

        let model = temp_test_path("tiny-async-sync-clear.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-sync-clear");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        arm_persistence_worker_exit(&engine);
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        wait_until("worker exit guard recovery", || {
            let pool = engine.inner.pool.lock().unwrap();
            pool.worker_exited && !pool.draining[0]
        });

        // Dead worker: the next completion takes the synchronous fallback path. Pause it after
        // it has published the sync_persist_inflight marker and before it writes.
        let sync_gate = WorkerGate::new();
        let hook_gate = sync_gate.clone();
        set_sync_persist_hook(
            &engine,
            Some(Arc::new(move |_slot| {
                (hook_gate.hook())(0);
            })),
        );
        let (gen_tx, gen_rx) = mpsc::channel();
        let engine_gen = engine.clone();
        let gen_thread = std::thread::spawn(move || {
            let result = engine_gen.generate_text(&tiny_request(vec![7, 8, 9, 10]));
            let _ = gen_tx.send(());
            result
        });
        sync_gate.wait_started(1);
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.sync_persist_inflight, 1);
            assert!(pool.busy[0] && !pool.draining[0]);
            assert!(!pool.clearing);
        }

        // Start clear while the sync fallback write is in flight: clear must wait for it.
        let (clear_tx, clear_rx) = mpsc::channel();
        let engine_clear = engine.clone();
        let clear_thread = std::thread::spawn(move || {
            engine_clear.clear_prompt_cache();
            let _ = clear_tx.send(());
        });
        wait_for_pool_waiter(&engine, "clear waiting for sync fallback", |pool| {
            pool.clear_waiters >= 1
        });
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(pool.clearing);
            assert_eq!(pool.sync_persist_inflight, 1);
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
        }
        assert!(
            clear_rx.try_recv().is_err(),
            "clear must not return while a synchronous fallback write is in flight"
        );
        sync_gate.release();
        gen_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("generate thread completes after sync gate");
        clear_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("clear thread completes after sync gate");
        let second = gen_thread.join().unwrap().unwrap();
        assert!(!second.tokens.is_empty());
        clear_thread.join().unwrap();

        assert!(
            auto_files(&cache_dir).is_empty(),
            "sync fallback must not resurrect an auto file after clear"
        );
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.clearing);
            assert_eq!(pool.sync_persist_inflight, 0);
            assert!(pool.cache_tokens[0].is_empty());
            assert_eq!(pool.persisted_tokens[0], Some(Vec::new()));
            assert!(!pool.draining[0] && !pool.busy[0] && pool.free.contains(&0));
        }
        // Healthy afterwards: the next completion persists synchronously (worker still dead).
        set_sync_persist_hook(&engine, None);
        let third = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        assert!(!third.tokens.is_empty());
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        assert!(auto_path.exists());
        assert_eq!(
            auto_file_tokens(&auto_path),
            engine.inner.pool.lock().unwrap().cache_tokens[0]
        );
        assert!(engine.flush_persistence().is_err());
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn clear_epoch_is_released_if_clear_panics() {
        let model = temp_test_path("tiny-async-clear-panic.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-clear-panic");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);
        let _ = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        engine.flush_persistence().unwrap();
        assert!(auto_path.exists());

        let panic_once = Arc::new(AtomicBool::new(true));
        let flag = Arc::clone(&panic_once);
        set_clear_hook(
            &engine,
            Some(Arc::new(move || {
                if flag.swap(false, AtomicOrdering::SeqCst) {
                    panic!("injected clear panic");
                }
            })),
        );
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.clear_prompt_cache()));
        assert!(result.is_err());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.clearing, "clearing epoch must reset on unwind");
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
        }
        set_clear_hook(&engine, None);

        // Autosave must not be silently disabled after the panic.
        let out = engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        assert!(!out.tokens.is_empty());
        engine.flush_persistence().unwrap();
        let pool = engine.inner.pool.lock().unwrap();
        assert_eq!(auto_file_tokens(&auto_path), pool.cache_tokens[0]);
        assert_eq!(
            pool.persisted_tokens[0].as_deref(),
            Some(pool.cache_tokens[0].as_slice())
        );
        drop(pool);
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn concurrent_direct_clear_callers_serialize_on_clearing_epoch() {
        use std::sync::mpsc;
        use std::time::Duration;

        let model = temp_test_path("tiny-async-clear-concurrent.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-clear-concurrent");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let gate = WorkerGate::new();
        let hook_gate = gate.clone();
        let first = Arc::new(AtomicBool::new(true));
        set_clear_hook(
            &engine,
            Some(Arc::new(move || {
                if first.swap(false, AtomicOrdering::SeqCst) {
                    (hook_gate.hook())(0);
                }
            })),
        );

        let (c1_tx, c1_rx) = mpsc::channel();
        let engine_1 = engine.clone();
        let clear_1 = std::thread::spawn(move || {
            engine_1.clear_prompt_cache();
            let _ = c1_tx.send(());
        });
        gate.wait_started(1);
        assert!(engine.inner.pool.lock().unwrap().clearing);

        let (c2_tx, c2_rx) = mpsc::channel();
        let engine_2 = engine.clone();
        let clear_2 = std::thread::spawn(move || {
            engine_2.clear_prompt_cache();
            let _ = c2_tx.send(());
        });
        wait_for_pool_waiter(&engine, "second clear waiting for clearing epoch", |pool| {
            pool.clear_waiters >= 1
        });
        assert!(engine.inner.pool.lock().unwrap().clearing);
        assert!(
            c2_rx.try_recv().is_err(),
            "second clear must wait for the current clearing epoch to finish"
        );
        gate.release();
        c1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("first clear completes");
        c2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("second clear completes after first releases epoch");
        clear_1.join().unwrap();
        clear_2.join().unwrap();
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.clearing);
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
            assert!(pool.cache_tokens.iter().all(|tokens| tokens.is_empty()));
            assert_eq!(pool.persisted_tokens[0], Some(Vec::new()));
        }
        assert!(auto_files(&cache_dir).is_empty());
        set_clear_hook(&engine, None);
        let out = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        assert!(!out.tokens.is_empty());
        engine.flush_persistence().unwrap();
        assert_eq!(auto_files(&cache_dir).len(), 1);
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn save_wake_race_returns_slot_busy_when_another_waiter_claims_slot_first() {
        use std::sync::mpsc;
        use std::time::Duration;

        let model = temp_test_path("tiny-async-save-race.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-save-race");
        let manual = model.parent().unwrap().join("manual-save-race.lokikv");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let job_gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(job_gate.hook()));
        let out = engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        job_gate.wait_started(1);
        let cache_len = engine.inner.pool.lock().unwrap().cache_tokens[0].len();

        // Pause a save waiter right after it wakes from the draining-slot wait (pool lock
        // released), letting another waiter claim the newly freed slot first.
        let wake_gate = WorkerGate::new();
        let wake_hook_gate = wake_gate.clone();
        set_reserve_wake_hook(
            &engine,
            Some(Arc::new(move || {
                (wake_hook_gate.hook())(0);
            })),
        );
        let (save_tx, save_rx) = mpsc::channel();
        let engine_save = engine.clone();
        let manual_save = manual.clone();
        let save_thread = std::thread::spawn(move || {
            let result = engine_save.save_slot_to(0, &manual_save);
            let _ = save_tx.send(());
            result
        });
        wait_for_pool_waiter(&engine, "save parked on draining slot", |pool| {
            pool.reserve_waiters >= 1
        });
        job_gate.release();
        wake_gate.wait_started(1);
        let held = SlotOpGuard::reserve(&engine.inner, 0, ReserveMode::WaitPersistence).unwrap();
        assert!(engine.inner.pool.lock().unwrap().busy[0]);
        wake_gate.release();
        save_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("save waiter returns after wake race");
        let result = save_thread.join().unwrap();
        assert!(
            matches!(result, Err(EngineError::SlotBusy { slot: 0 })),
            "woken manual save may return SlotBusy if another waiter claimed the slot: {result:?}"
        );
        drop(held);
        set_reserve_wake_hook(&engine, None);
        let saved = engine.save_slot_to(0, &manual).unwrap();
        assert_eq!(saved.tokens, cache_len);
        assert_eq!(
            auto_file_tokens(&manual),
            engine.inner.pool.lock().unwrap().cache_tokens[0]
        );
        assert!(!out.tokens.is_empty());
        engine.flush_persistence().unwrap();
        assert!(engine.persistence_warnings().is_empty());
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn non_invalidating_restore_failure_requeues_cancelled_autosave() {
        let model = temp_test_path("tiny-async-restore-requeue.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-restore-requeue");
        let manual = model
            .parent()
            .unwrap()
            .join("manual-restore-requeue.lokikv");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        let fp = engine.inner.fingerprint;

        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        engine.flush_persistence().unwrap();
        let _ = engine.save_slot_to(0, &manual).unwrap();

        let gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(gate.hook()));
        engine
            .generate_text(&tiny_request(vec![11, 12, 13, 14]))
            .unwrap();
        gate.wait_started(1);
        let active_slot = engine.inner.pool.lock().unwrap().active_job.unwrap();
        engine
            .generate_text(&tiny_request(vec![20, 21, 22, 23]))
            .unwrap();
        let (queued_slot, queued_tokens) = {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.jobs.len(), 1);
            let slot = pool.jobs.front().unwrap().slot;
            assert_ne!(slot, active_slot);
            assert!(pool.draining[slot] && pool.draining[active_slot]);
            (slot, pool.cache_tokens[slot].clone())
        };
        set_restore_apply_hook(
            &engine,
            Some(Arc::new(move |_slot| {
                Err(EngineError::Inference(
                    "injected non-invalidating restore failure".to_string(),
                ))
            })),
        );
        let err = engine.restore_slot_from(queued_slot, &manual).unwrap_err();
        assert!(
            format!("{err}").contains("injected non-invalidating restore failure"),
            "{err}"
        );
        // The queued autosave canceled by Supersede must be requeued because slot state is
        // unchanged (non-invalidating restore error).
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.jobs.len(), 1);
            assert_eq!(pool.jobs.front().unwrap().slot, queued_slot);
            assert!(pool.draining[queued_slot] && pool.busy[queued_slot]);
            assert!(!pool.free.contains(&queued_slot));
            assert!(pool.draining[active_slot]);
            assert_eq!(pool.cache_tokens[queued_slot], queued_tokens);
        }
        set_restore_apply_hook(&engine, None);
        gate.release();
        engine.flush_persistence().unwrap();
        let queued_auto = slot_cache::auto_cache_path(&cache_dir, fp, queued_slot);
        assert!(queued_auto.exists());
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(auto_file_tokens(&queued_auto), queued_tokens);
            assert_eq!(
                pool.persisted_tokens[queued_slot].as_deref(),
                Some(queued_tokens.as_slice())
            );
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
        }
        assert!(engine.persistence_warnings().is_empty());
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn clear_final_wipe_ends_epoch_atomically_before_post_clear_completion() {
        let model = temp_test_path("tiny-async-clear-atomic-epoch.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-clear-atomic-epoch");
        let engine = tiny_engine(&model, 1, KvCacheType::F16, Some(cache_dir.clone()));
        let auto_path = slot_cache::auto_cache_path(&cache_dir, engine.inner.fingerprint, 0);

        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        engine.flush_persistence().unwrap();
        assert!(auto_path.exists());
        let pre_clear_tokens = engine.inner.pool.lock().unwrap().cache_tokens[0].clone();
        assert!(!pre_clear_tokens.is_empty());

        // Pause clear after its final wipe/notify and before it returns.
        let wipe_gate = WorkerGate::new();
        let hook_gate = wipe_gate.clone();
        set_clear_after_wipe_hook(
            &engine,
            Some(Arc::new(move || {
                (hook_gate.hook())(0);
            })),
        );
        let engine_clear = engine.clone();
        let clear_thread = std::thread::spawn(move || engine_clear.clear_prompt_cache());
        wipe_gate.wait_started(1);

        let at_hook = {
            let pool = engine.inner.pool.lock().unwrap();
            (
                pool.clearing,
                pool.clear_epoch,
                pool.cache_tokens.iter().all(|tokens| tokens.is_empty()),
                pool.persisted_tokens[0].clone(),
                pool.jobs.is_empty() && pool.active_job.is_none(),
            )
        };
        let auto_file_at_hook = auto_path.exists();

        // A completion while clear is paused after its final wipe belongs to the new epoch:
        // it must enqueue and persist normally. Previously it observed `clearing == true`,
        // skipped enqueueing, and left an unpersisted cached prefix behind.
        let out = engine
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        assert!(!out.tokens.is_empty());
        engine.flush_persistence().unwrap();
        let after_completion = {
            let pool = engine.inner.pool.lock().unwrap();
            (
                pool.clearing,
                pool.clear_epoch,
                pool.cache_tokens[0].clone(),
                pool.persisted_tokens[0].clone(),
                pool.jobs.is_empty() && pool.active_job.is_none(),
            )
        };
        let auto_file_after_completion = auto_path.exists();
        let auto_tokens_after_completion = if auto_file_after_completion {
            Some(auto_file_tokens(&auto_path))
        } else {
            None
        };

        wipe_gate.release();
        clear_thread.join().unwrap();

        assert!(
            !at_hook.0,
            "clearing epoch must end under the same lock as the final wipe"
        );
        assert_eq!(at_hook.1, 1);
        assert!(
            at_hook.2,
            "pre-clear cached tokens must be wiped before the epoch ends"
        );
        assert_eq!(at_hook.3, Some(Vec::<u32>::new()));
        assert!(at_hook.4);
        assert!(!auto_file_at_hook, "pre-clear auto file must be removed");
        assert!(!after_completion.0);
        assert_eq!(after_completion.1, 1);
        assert!(!after_completion.2.is_empty());
        assert_ne!(after_completion.2, pre_clear_tokens);
        assert_eq!(
            after_completion.3.as_deref(),
            Some(after_completion.2.as_slice()),
            "post-clear completion must persist instead of skipping enqueue"
        );
        assert!(after_completion.4);
        assert!(
            auto_file_after_completion,
            "post-clear completion must write an auto file"
        );
        assert_eq!(
            auto_tokens_after_completion.as_deref(),
            Some(after_completion.2.as_slice())
        );

        // Clear's return must not wipe the completion that committed after the epoch ended.
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.clearing);
            assert_eq!(pool.clear_epoch, 1);
            assert_eq!(pool.cache_tokens[0], after_completion.2);
            assert_eq!(
                pool.persisted_tokens[0].as_deref(),
                Some(after_completion.2.as_slice())
            );
        }
        assert_eq!(auto_file_tokens(&auto_path), after_completion.2);

        // Follow-up completion persists normally.
        engine
            .generate_text(&tiny_request(vec![11, 12, 13, 14]))
            .unwrap();
        engine.flush_persistence().unwrap();
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(auto_file_tokens(&auto_path), pool.cache_tokens[0]);
            assert_eq!(
                pool.persisted_tokens[0].as_deref(),
                Some(pool.cache_tokens[0].as_slice())
            );
        }
        set_clear_after_wipe_hook(&engine, None);
        assert!(engine.persistence_warnings().is_empty());
        drop(engine);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn restore_failure_after_concurrent_clear_does_not_requeue_old_autosave() {
        let model = temp_test_path("tiny-async-restore-clear-epoch.gguf");
        write_tiny_llama_model(&model);
        let cache_dir = model.parent().unwrap().join("pcache-restore-clear-epoch");
        let manual = model
            .parent()
            .unwrap()
            .join("manual-restore-clear-epoch.lokikv");
        let engine = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));

        // Seed a valid manual snapshot and a persisted auto file.
        engine
            .generate_text(&tiny_request(vec![3, 4, 5, 6]))
            .unwrap();
        engine.flush_persistence().unwrap();
        let seeded_slot = {
            let pool = engine.inner.pool.lock().unwrap();
            (0..2)
                .find(|&slot| !pool.cache_tokens[slot].is_empty())
                .expect("seeded slot has cached tokens")
        };
        engine.save_slot_to(seeded_slot, &manual).unwrap();
        assert!(!auto_files(&cache_dir).is_empty());

        // Pause the worker on one slot's active job, then complete a request on the other slot
        // so its autosave sits queued behind the active job.
        let worker_gate = WorkerGate::new();
        set_persistence_before_job_hook(&engine, Some(worker_gate.hook()));
        engine
            .generate_text(&tiny_request(vec![11, 12, 13, 14]))
            .unwrap();
        worker_gate.wait_started(1);
        let active_slot = engine
            .inner
            .pool
            .lock()
            .unwrap()
            .active_job
            .expect("worker active job");
        engine
            .generate_text(&tiny_request(vec![20, 21, 22, 23]))
            .unwrap();
        let (queued_slot, queued_tokens) = {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.jobs.len(), 1);
            let slot = pool.jobs.front().unwrap().slot;
            assert_ne!(slot, active_slot);
            assert!(pool.draining[active_slot] && pool.draining[slot]);
            assert_eq!(pool.clear_epoch, 0);
            (slot, pool.cache_tokens[slot].clone())
        };
        assert!(!queued_tokens.is_empty());

        // Start a Supersede restore on the queued slot: it cancels the queued autosave job and
        // pauses inside backend apply (non-invalidating failure) while holding the slot.
        let restore_gate = WorkerGate::new();
        let restore_hook_gate = restore_gate.clone();
        set_restore_apply_hook(
            &engine,
            Some(Arc::new(move |_slot| {
                (restore_hook_gate.hook())(0);
                Err(EngineError::Inference(
                    "injected non-invalidating restore failure".to_string(),
                ))
            })),
        );
        let engine_restore = engine.clone();
        let manual_restore = manual.clone();
        let restore_thread = std::thread::spawn(move || {
            engine_restore.restore_slot_from(queued_slot, &manual_restore)
        });
        restore_gate.wait_started(1);
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.clear_epoch, 0);
            assert!(pool.jobs.is_empty(), "restore canceled the queued job");
            assert_eq!(pool.active_job, Some(active_slot));
            assert!(!pool.draining[queued_slot] && pool.busy[queued_slot]);
            assert!(pool.draining[active_slot]);
            assert_eq!(pool.cache_tokens[queued_slot], queued_tokens);
        }

        // Let the active job finish while restore is still paused, then clear completely:
        // no queued/active work remains, so clear removes every auto file and ends its epoch
        // before the stale restore failure is released.
        worker_gate.release();
        engine.flush_persistence().unwrap();
        set_persistence_before_job_hook(&engine, None);
        engine.clear_prompt_cache();
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert!(!pool.clearing);
            assert_eq!(pool.clear_epoch, 1);
            assert!(pool.cache_tokens.iter().all(|tokens| tokens.is_empty()));
            assert!(pool
                .persisted_tokens
                .iter()
                .all(|state| state == &Some(Vec::new())));
        }
        assert!(auto_files(&cache_dir).is_empty());

        // Release the non-invalidating restore failure: the canceled old-epoch autosave must
        // not be requeued after clear finished, and no auto file may be recreated.
        restore_gate.release();
        let err = restore_thread.join().unwrap().unwrap_err();
        assert!(
            format!("{err}").contains("injected non-invalidating restore failure"),
            "{err}"
        );
        {
            let pool = engine.inner.pool.lock().unwrap();
            assert_eq!(pool.clear_epoch, 1);
            assert!(pool.jobs.is_empty() && pool.active_job.is_none());
            assert!(!pool.draining.iter().any(|&d| d));
            assert!(!pool.busy.iter().any(|&b| b));
            assert!(pool.free.contains(&queued_slot));
            assert_eq!(pool.persisted_tokens[queued_slot], None);
            assert!(pool.cache_tokens.iter().all(|tokens| tokens.is_empty()));
        }
        assert!(
            auto_files(&cache_dir).is_empty(),
            "old-epoch requeue must not recreate an auto file after clear"
        );
        engine.flush_persistence().unwrap();
        assert!(auto_files(&cache_dir).is_empty());
        assert!(engine.persistence_warnings().is_empty());
        set_restore_apply_hook(&engine, None);
        drop(engine);

        // Restart must not resurrect pre-clear cache, and new completions persist normally.
        let restarted = tiny_engine(&model, 2, KvCacheType::F16, Some(cache_dir.clone()));
        assert!(restarted
            .slot_statuses()
            .iter()
            .all(|status| status.cached_tokens == 0));
        let fresh = restarted
            .generate_text(&tiny_request(vec![7, 8, 9, 10]))
            .unwrap();
        assert_eq!(fresh.stats.cached_prompt_tokens, 0);
        restarted.flush_persistence().unwrap();
        assert_eq!(auto_files(&cache_dir).len(), 1);
        assert!(restarted.persistence_warnings().is_empty());
        drop(restarted);
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn paging_options_validation() {
        let base = EngineOptions::default();
        assert!(validate_paging_options(&base).unwrap().is_none());

        let mut o = base.clone();
        o.kv_pool_mib = Some(1);
        assert!(matches!(
            validate_paging_options(&o).unwrap_err(),
            EngineError::KvPaging(_)
        ));
        let mut o = base.clone();
        o.kv_page_kib = Some(64);
        assert!(matches!(
            validate_paging_options(&o).unwrap_err(),
            EngineError::KvPaging(_)
        ));

        let dir =
            std::env::temp_dir().join(format!("loki-paging-validation-{}", std::process::id()));
        let mut o = base.clone();
        o.kv_page_dir = Some(dir.clone());
        let req = validate_paging_options(&o).unwrap().unwrap();
        assert_eq!(req.dir, dir);
        assert_eq!(req.pool_mib, None);
        assert_eq!(req.page_kib, None);
        assert_eq!(req.pool_pages, None);

        o.kv_pool_mib = Some(0);
        assert!(matches!(
            validate_paging_options(&o).unwrap_err(),
            EngineError::KvPaging(_)
        ));
        o.kv_pool_mib = Some(64);
        assert_eq!(
            validate_paging_options(&o).unwrap().unwrap().pool_mib,
            Some(64)
        );

        o.kv_page_kib = Some(3);
        assert!(matches!(
            validate_paging_options(&o).unwrap_err(),
            EngineError::KvPaging(_)
        ));
        o.kv_page_kib = Some(16385);
        assert!(matches!(
            validate_paging_options(&o).unwrap_err(),
            EngineError::KvPaging(_)
        ));
        o.kv_page_kib = Some(4);
        assert_eq!(
            validate_paging_options(&o).unwrap().unwrap().page_kib,
            Some(4)
        );
        o.kv_page_kib = Some(16384);
        assert_eq!(
            validate_paging_options(&o).unwrap().unwrap().page_kib,
            Some(16384)
        );

        o.kv_page_kib = None;
        o.device = Device::Cpu;
        assert!(matches!(
            validate_paging_options(&o).unwrap_err(),
            EngineError::KvPaging(_)
        ));
        o.device = Device::Gpu;
        o.gpu_layers = GpuLayers::Fixed(0);
        assert!(matches!(
            validate_paging_options(&o).unwrap_err(),
            EngineError::KvPaging(_)
        ));
        o.gpu_layers = GpuLayers::Auto;
        let err = validate_paging_options(&o).unwrap_err().to_string();
        assert!(err.contains("--gpu-layers auto"), "{err}");
        assert!(err.contains("--gpu-layers all"), "{err}");
        assert!(err.contains("fixed layer count"), "{err}");
        o.gpu_layers = GpuLayers::Fixed(8);
        assert!(validate_paging_options(&o).unwrap().is_some());
        o.gpu_layers = GpuLayers::All;
        assert!(validate_paging_options(&o).unwrap().is_some());

        let mut empty = base;
        empty.kv_page_dir = Some(PathBuf::new());
        assert!(matches!(
            validate_paging_options(&empty).unwrap_err(),
            EngineError::KvPaging(_)
        ));
    }

    #[test]
    fn engine_rejects_cpu_and_zero_layer_paging() {
        let model = temp_test_path("paged-cpu.gguf");
        write_tiny_llama_model(&model);
        let page_dir = model.parent().unwrap().join("pages");
        for (device, gpu_layers) in [
            (Device::Cpu, GpuLayers::Fixed(0)),
            (Device::Auto, GpuLayers::Fixed(0)),
            (Device::Gpu, GpuLayers::Fixed(0)),
        ] {
            let options = EngineOptions {
                context_size: Some(16),
                device,
                max_slots: 1,
                prompt_cache: false,
                gpu_weights: GpuWeightFormat::F16,
                gpu_layers,
                kv_type: KvCacheType::F16,
                vram_budget_mib: None,
                speculative: SpeculativeMode::Off,
                draft_model: None,
                mmproj: None,
                image_max_pixels: None,
                draft_max: DEFAULT_DRAFT_MAX,
                prompt_cache_dir: None,
                parking_mib: None,
                disk_cache: None,
                kv_page_dir: Some(page_dir.clone()),
                kv_pool_mib: Some(1),
                kv_page_kib: None,
                moe_expert_cache_mib: None,
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                moe_expert_format: MoeExpertFormat::Auto,
                moe_fast_path: MoeFastPath::Off,
                max_materialize_bytes: None,
                offload_mode: OffloadMode::Auto,
                ram_budget_mib: None,
                moe_host_cache_mib: None,
                moe_expert_dir: None,
                prefetch_slots: 0,
                low_memory: false,
            };
            let err = match Engine::load(&model, options) {
                Ok(_) => panic!("paging unexpectedly loaded for {device}/{gpu_layers}"),
                Err(e) => e,
            };
            assert!(
                matches!(err, EngineError::KvPaging(_)),
                "expected KvPaging for {device}/{gpu_layers}, got {err}"
            );
        }
        assert!(
            !page_dir.exists(),
            "rejected paging must not create the page dir"
        );
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn paged_restore_write_failure_clears_slot_cache_and_recomputes() {
        let model = temp_test_path("paged-restore-fail.gguf");
        write_tiny_llama_model(&model);
        let root = model.parent().unwrap().to_path_buf();
        let page_dir = root.join("pages");
        let auto_dir = root.join("auto");
        let manual = root.join("pillow.lokikv");
        let options = EngineOptions {
            context_size: Some(32),
            device: Device::Gpu,
            max_slots: 1,
            prompt_cache: true,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::All,
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            speculative: SpeculativeMode::Off,
            draft_model: None,
            mmproj: None,
            image_max_pixels: None,
            draft_max: DEFAULT_DRAFT_MAX,
            prompt_cache_dir: Some(auto_dir.clone()),
            parking_mib: None,
            disk_cache: None,
            kv_page_dir: Some(page_dir),
            kv_pool_mib: Some(1),
            kv_page_kib: Some(4),
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: MoeExpertFormat::Auto,
            moe_fast_path: MoeFastPath::Off,
            max_materialize_bytes: None,
            offload_mode: OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        };
        let engine = match Engine::load(&model, options) {
            Ok(engine) => engine,
            Err(EngineError::KvPaging(msg)) => {
                eprintln!("skipping paged restore failure test: {msg}");
                let _ = std::fs::remove_dir_all(&root);
                return;
            }
            Err(e) => panic!("failed to load paged engine: {e}"),
        };
        let req = tiny_request(vec![3, 4, 5, 6, 7]);
        let first = engine.generate_text(&req).unwrap();
        assert!(!first.tokens.is_empty());
        assert!(engine.slot_statuses()[0].cached_tokens > 0);
        let saved = engine.save_slot_to(0, &manual).unwrap();
        assert!(saved.tokens > 0);
        assert!(engine.slot_statuses()[0].cached_tokens > 0);

        let paging = engine
            .inner
            .paging
            .as_ref()
            .expect("paged engine must expose GpuShared");
        // Fail on layer 1 so layer 0's page bytes are already written to the
        // paged container before the mid-loop failure.
        assert!(paging.set_test_paged_restore_failure(Some(1)));
        let err = engine.restore_slot_from(0, &manual).unwrap_err();
        assert!(
            format!("{err}").contains("injected KV restore write failure"),
            "unexpected restore error: {err}"
        );
        // Mid-restore failure invalidates the backend slot, resets runner pos,
        // and clears the engine's cached token prefix; slot remains usable.
        assert_eq!(engine.inner.slots[0].lock().unwrap().position(), 0);
        let stats_after_failure = engine.kv_paging_stats().unwrap();
        assert!(
            stats_after_failure.bytes_written > 0,
            "layer 0 bytes should have been written before layer 1 failed: {stats_after_failure:?}"
        );
        assert!(!stats_after_failure.poisoned);
        assert_eq!(engine.slot_statuses()[0].cached_tokens, 0);
        assert!(!engine.slot_statuses()[0].busy);
        assert_eq!(
            engine.inner.pool.lock().unwrap().persisted_tokens[0],
            None,
            "persisted tracking must be invalidated after failed restore"
        );

        assert!(paging.set_test_paged_restore_failure(None));
        let second = engine.generate_text(&req).unwrap();
        assert_eq!(
            second.tokens, first.tokens,
            "recomputed output must match clean baseline"
        );
        assert_eq!(
            second.stats.cached_prompt_tokens, 0,
            "must full-prefill, never reuse invalidated prefix"
        );
        // Autosave reconciled the auto-persist file with the recomputed cache.
        engine.flush_persistence().unwrap();
        let auto_path = slot_cache::auto_cache_path(&auto_dir, engine.inner.fingerprint, 0);
        assert!(
            auto_path.exists(),
            "auto cache must be rewritten after failed restore"
        );
        let sf = slot_cache::SnapshotFile::open(&auto_path).unwrap();
        sf.read_payload(&auto_path).unwrap();

        // Retry of the manual restore succeeds and the restored prefix is
        // reused for an identical continuation.
        let restored = engine.restore_slot_from(0, &manual).unwrap();
        assert_eq!(restored.tokens, saved.tokens);
        let third = engine.generate_text(&req).unwrap();
        assert_eq!(third.tokens, first.tokens);
        assert!(
            third.stats.cached_prompt_tokens > 0,
            "restored prefix should be reused after successful retry"
        );

        // A validation error (wrong payload) still leaves the existing cache
        // untouched and does not require clearing tokens.
        let before_cached = engine.slot_statuses()[0].cached_tokens;
        assert!(before_cached > 0);
        let bad = root.join("bad.lokikv");
        std::fs::write(&bad, b"LOKI-KV1 broken").unwrap();
        let err = engine.restore_slot_from(0, &bad).unwrap_err();
        assert!(!format!("{err}").contains("injected"), "{err}");
        assert_eq!(engine.slot_statuses()[0].cached_tokens, before_cached);

        drop(engine);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn engine_rejects_auto_gpu_layers_with_paging() {
        let model = temp_test_path("paged-auto.gguf");
        write_tiny_llama_model(&model);
        let page_dir = model.parent().unwrap().join("pages-auto");
        let options = EngineOptions {
            context_size: Some(16),
            device: Device::Gpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::Auto,
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            speculative: SpeculativeMode::Off,
            draft_model: None,
            mmproj: None,
            image_max_pixels: None,
            draft_max: DEFAULT_DRAFT_MAX,
            prompt_cache_dir: None,
            parking_mib: None,
            disk_cache: None,
            kv_page_dir: Some(page_dir.clone()),
            kv_pool_mib: Some(1),
            kv_page_kib: None,
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: MoeExpertFormat::Auto,
            moe_fast_path: MoeFastPath::Off,
            max_materialize_bytes: None,
            offload_mode: OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        };
        let err = match Engine::load(&model, options) {
            Ok(_) => panic!("--gpu-layers auto must be rejected with KV paging"),
            Err(e) => e,
        };
        assert!(matches!(err, EngineError::KvPaging(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("--gpu-layers auto"), "{msg}");
        assert!(msg.contains("--gpu-layers all"), "{msg}");
        assert!(msg.contains("fixed layer count"), "{msg}");
        assert!(
            !page_dir.exists(),
            "rejected auto paging must not create page files"
        );

        // Explicit fixed layer count (hybrid suffix paging) is accepted by validation.
        let mut fixed = EngineOptions {
            context_size: Some(16),
            device: Device::Gpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::Fixed(1),
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            speculative: SpeculativeMode::Off,
            draft_model: None,
            mmproj: None,
            image_max_pixels: None,
            draft_max: DEFAULT_DRAFT_MAX,
            prompt_cache_dir: None,
            parking_mib: None,
            disk_cache: None,
            kv_page_dir: Some(page_dir),
            kv_pool_mib: Some(1),
            kv_page_kib: None,
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: MoeExpertFormat::Auto,
            moe_fast_path: MoeFastPath::Off,
            max_materialize_bytes: None,
            offload_mode: OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        };
        assert!(validate_paging_options(&fixed).unwrap().is_some());
        fixed.gpu_layers = GpuLayers::All;
        assert!(validate_paging_options(&fixed).unwrap().is_some());
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    pub(super) fn moe_load_err(model: &Path, options: EngineOptions) -> EngineError {
        match Engine::load(model, options) {
            Ok(_) => panic!("Engine::load unexpectedly succeeded"),
            Err(e) => e,
        }
    }

    pub(super) fn moe_test_options(
        device: Device,
        max_slots: usize,
        prompt_cache: bool,
        gpu_weights: GpuWeightFormat,
    ) -> EngineOptions {
        EngineOptions {
            context_size: Some(64),
            device,
            max_slots,
            prompt_cache,
            gpu_weights,
            gpu_layers: GpuLayers::All,
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            speculative: SpeculativeMode::Off,
            draft_model: None,
            mmproj: None,
            image_max_pixels: None,
            draft_max: DEFAULT_DRAFT_MAX,
            prompt_cache_dir: None,
            parking_mib: None,
            disk_cache: None,
            kv_page_dir: None,
            kv_pool_mib: None,
            kv_page_kib: None,
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: MoeExpertFormat::Auto,
            moe_fast_path: MoeFastPath::Off,
            max_materialize_bytes: None,
            offload_mode: OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        }
    }

    pub(super) fn moe_request(tokens: Vec<u32>, max_tokens: usize) -> GenerateRequest {
        GenerateRequest {
            beginnings: Vec::new(),
            prompt: String::new(),
            prompt_tokens: Some(tokens),
            params: SamplingParams {
                ignore_eos: true,
                ..SamplingParams::greedy(max_tokens)
            },
            parse_reasoning: false,
            starts_in_reasoning: false,
            json_constraint: None,
            logit_bias: Vec::new(),
            logprobs: None,
        }
    }

    #[test]
    fn moe_engine_rejects_paging_zero_cache_tiny_budget_and_shared_experts() {
        use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
        use loki_gguf::GgmlType;

        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, _cfg) = write_tiny_moe_model("moe-errors", &spec);

        // MoE + paged KV is rejected up front with a clear KvPaging error and
        // creates no page directory.
        let page_dir = model.parent().unwrap().join("pages");
        let mut options = moe_test_options(Device::Auto, 1, false, GpuWeightFormat::F16);
        options.kv_page_dir = Some(page_dir.clone());
        let err = moe_load_err(&model, options);
        assert!(matches!(err, EngineError::KvPaging(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("MoE"), "{msg}");
        assert!(msg.contains("Phase 1"), "{msg}");
        assert!(msg.contains("--kv-page-dir"), "{msg}");
        assert!(
            !msg.contains("--gpu-layers 0"),
            "paging requires GPU; must not suggest CPU layers: {msg}"
        );
        assert!(
            !page_dir.exists(),
            "rejected MoE paging must not create its dir"
        );

        // --moe-expert-cache-mib 0 disables GPU MoE: Auto falls back to CPU.
        let mut options = moe_test_options(Device::Auto, 1, false, GpuWeightFormat::F16);
        options.moe_expert_cache_mib = Some(0);
        let engine = Engine::load(&model, options).unwrap();
        assert!(
            engine.info().backend.starts_with("cpu"),
            "expected CPU fallback, got {}",
            engine.info().backend
        );
        assert!(engine.moe_cache_stats().is_none());
        let out = engine
            .generate_text(&moe_request(vec![1, 2, 3], 3))
            .unwrap();
        assert_eq!(out.tokens.len(), 3);

        // Explicit GPU + 0 cache is an error naming the flag.
        let mut options = moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16);
        options.moe_expert_cache_mib = Some(0);
        let err = moe_load_err(&model, options);
        let msg = err.to_string();
        assert!(msg.contains("--moe-expert-cache-mib 0"), "{msg}");
        assert!(
            msg.contains("disables GPU MoE") || msg.contains("disabled"),
            "{msg}"
        );

        // Budget leaving less than one expert slot is an error naming flags.
        // A 4096-token KV cache on a 1 MiB VRAM budget consumes all headroom.
        let mut options = moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16);
        options.context_size = Some(4096);
        options.vram_budget_mib = Some(1);
        let err = moe_load_err(&model, options);
        let msg = err.to_string();
        assert!(
            msg.contains("no room for one expert slot")
                || msg.contains("smaller than one expert slot"),
            "{msg}"
        );
        assert!(msg.contains("--vram-budget-mib"), "{msg}");
        assert!(msg.contains("--moe-expert-cache-mib"), "{msg}");

        // Shared-expert tensors are still rejected by model validation.
        let mut spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        spec.shared_expert = true;
        let (shared_model, _gguf, _cfg) = write_tiny_moe_model("moe-shared", &spec);
        let mut options = moe_test_options(Device::Cpu, 1, false, GpuWeightFormat::F16);
        options.gpu_layers = GpuLayers::Fixed(0);
        let err = moe_load_err(&shared_model, options);
        assert!(
            matches!(&err, EngineError::UnsupportedFeature(m) if m.contains("shared-expert")),
            "unexpected shared-expert error: {err}"
        );
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
        let _ = std::fs::remove_dir_all(shared_model.parent().unwrap());
    }

    #[test]
    fn moe_cpu_engine_greedy_matches_per_token_reference_cache_snapshot_speculative() {
        use crate::forward::Runner;
        use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
        use loki_gguf::GgmlType;

        fn argmax(logits: &[f32]) -> u32 {
            let mut best = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                if v > logits[best] {
                    best = i;
                }
            }
            best as u32
        }

        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, gguf, cfg) = write_tiny_moe_model("moe-cpu-e2e", &spec);
        let root = model.parent().unwrap().to_path_buf();
        let prompt = vec![3u32, 7, 11, 2, 5, 9, 1, 14, 22, 8, 17, 6, 19, 4, 10, 13];
        let max_tokens = 8usize;

        // Per-token reference greedy decode (Runner::forward_token loop, which
        // uses the exact single-token MoE oracle path).
        let mut reference = Runner::new(Arc::new(gguf), cfg.clone(), 64, KvCacheType::F16).unwrap();
        let mut logits = Vec::new();
        for (i, &token) in prompt.iter().enumerate() {
            logits = reference.forward_token(token, i).unwrap().to_vec();
        }
        let mut ref_tokens = Vec::with_capacity(max_tokens);
        for step in 0..max_tokens {
            let tok = argmax(&logits);
            ref_tokens.push(tok);
            if step + 1 < max_tokens {
                logits = reference
                    .forward_token(tok, prompt.len() + step)
                    .unwrap()
                    .to_vec();
            }
        }

        let engine = Engine::load(
            &model,
            moe_test_options(Device::Cpu, 1, true, GpuWeightFormat::F16),
        )
        .unwrap();
        assert!(
            engine.info().backend.starts_with("cpu"),
            "{}",
            engine.info().backend
        );
        let req = moe_request(prompt.clone(), max_tokens);
        let out = engine.generate_text(&req).unwrap();
        assert_eq!(
            out.tokens, ref_tokens,
            "engine greedy vs per-token reference"
        );
        assert_eq!(out.stats.cached_prompt_tokens, 0);
        assert!(out.stats.prompt_tokens >= prompt.len());

        // Prompt-cache repeat reuses the prefix with identical greedy tokens.
        let repeat = engine.generate_text(&req).unwrap();
        assert!(
            repeat.stats.cached_prompt_tokens > 0,
            "CPU MoE prompt cache not reused: {:?}",
            repeat.stats
        );
        assert_eq!(repeat.tokens, ref_tokens);

        // Slot snapshot save/erase/restore round-trip on the CPU MoE engine.
        let snap = root.join("moe-cpu-slot.lokikv");
        let saved = engine.slot_statuses()[0].cached_tokens;
        assert!(saved >= prompt.len(), "cached_tokens {saved} < prompt len");
        let info = engine.save_slot_to(0, &snap).unwrap();
        assert_eq!(info.tokens, saved);
        assert_eq!(info.backend, "cpu");
        engine.erase_slot_cache(0).unwrap();
        let after_erase = engine.generate_text(&req).unwrap();
        assert_eq!(after_erase.stats.cached_prompt_tokens, 0);
        assert_eq!(after_erase.tokens, ref_tokens);
        let restored = engine.restore_slot_from(0, &snap).unwrap();
        assert_eq!(restored.tokens, saved);
        let after_restore = engine.generate_text(&req).unwrap();
        assert!(
            after_restore.stats.cached_prompt_tokens > 0,
            "restored CPU MoE prefix not reused: {:?}",
            after_restore.stats
        );
        assert_eq!(after_restore.tokens, ref_tokens);

        // Speculative prompt-lookup decoding uses the grouped verify_batch path
        // and must emit exactly the same greedy tokens.
        let spec_prompt = vec![1u32, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];
        let plain = Engine::load(
            &model,
            EngineOptions {
                prompt_cache: false,
                speculative: SpeculativeMode::Off,
                ..moe_test_options(Device::Cpu, 1, false, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        let spec_engine = Engine::load(
            &model,
            EngineOptions {
                prompt_cache: false,
                speculative: SpeculativeMode::Prompt,
                draft_max: 4,
                ..moe_test_options(Device::Cpu, 1, false, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        let spec_req = moe_request(spec_prompt.clone(), 6);
        let plain_out = plain.generate_text(&spec_req).unwrap();
        let spec_out = spec_engine.generate_text(&spec_req).unwrap();
        assert!(
            spec_out.stats.speculative_rounds >= 1,
            "CPU MoE speculative prompt-lookup did not run: {:?}",
            spec_out.stats
        );
        assert_eq!(spec_out.tokens, plain_out.tokens);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn moe_gpu_engine_multislot_prompt_cache_and_snapshot() {
        use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
        use loki_gguf::GgmlType;

        if !crate::gpu::gpu_test_available() {
            eprintln!(
                "skipping moe_gpu_engine_multislot_prompt_cache_and_snapshot: no usable wgpu adapter"
            );
            return;
        }
        let _serial = crate::gpu::GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, cfg) = write_tiny_moe_model("moe-engine", &spec);
        let root = model.parent().unwrap().to_path_buf();

        // --- Multi-slot concurrent requests with a tiny (1 MiB / 10-slot)
        // expert cache: every request must match the single-slot reference.
        let p0 = vec![3u32, 7, 11, 2, 5, 9];
        let p1 = vec![4u32, 8, 12, 1, 6, 10, 13];
        let reference = Engine::load(
            &model,
            moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F32),
        )
        .unwrap();
        let r0 = reference
            .generate_text(&moe_request(p0.clone(), 8))
            .unwrap();
        let r1 = reference
            .generate_text(&moe_request(p1.clone(), 8))
            .unwrap();
        assert_eq!(r0.tokens.len(), 8);
        assert_eq!(r1.tokens.len(), 8);
        let ref_stats = reference.moe_cache_stats().expect("GPU MoE stats");
        assert!(ref_stats.misses > 0, "{ref_stats:?}");
        assert_eq!(ref_stats.uploads, ref_stats.misses);
        assert_eq!(ref_stats.shards, 1);
        let slot_bytes = crate::moe_cache::ExpertSlotLayout::new(&cfg, GpuWeightFormat::F32)
            .unwrap()
            .slot_bytes;
        assert_eq!(ref_stats.uploaded_bytes, ref_stats.misses * slot_bytes);

        let multi = Engine::load(
            &model,
            EngineOptions {
                moe_expert_cache_mib: Some(1),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                ..moe_test_options(Device::Gpu, 2, false, GpuWeightFormat::F32)
            },
        )
        .unwrap();
        let req0 = moe_request(p0.clone(), 8);
        let req1 = moe_request(p1.clone(), 8);
        let e0 = multi.clone();
        let e1 = multi.clone();
        let h0 = std::thread::spawn(move || e0.generate_text(&req0).unwrap());
        let h1 = std::thread::spawn(move || e1.generate_text(&req1).unwrap());
        let o0 = h0.join().expect("slot 0 request panicked");
        let o1 = h1.join().expect("slot 1 request panicked");
        assert_eq!(
            o0.tokens, r0.tokens,
            "multi-slot slot0 tokens differ from reference"
        );
        assert_eq!(
            o1.tokens, r1.tokens,
            "multi-slot slot1 tokens differ from reference"
        );
        let st = multi.moe_cache_stats().unwrap();
        assert!(st.poisoned.is_none(), "{st:?}");
        assert!(st.misses > 0 && st.uploads == st.misses, "{st:?}");
        assert!(st.evictions > 0, "tiny shared cache should evict: {st:?}");
        assert_eq!(st.slots, 10, "{st:?}");

        // --- Prompt-cache prefix reuse + manual slot snapshot restore.
        let prompt = vec![3u32, 5, 7, 9, 11, 13, 15, 17];
        let engine = Engine::load(
            &model,
            EngineOptions {
                moe_expert_cache_mib: Some(2),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                ..moe_test_options(Device::Gpu, 1, true, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        let first = engine
            .generate_text(&moe_request(prompt.clone(), 1))
            .unwrap();
        assert_eq!(first.stats.cached_prompt_tokens, 0);
        let saved_tokens = engine.slot_statuses()[0].cached_tokens;
        assert!(
            saved_tokens >= prompt.len(),
            "cached {saved_tokens} < prompt"
        );
        let snap = root.join("moe-slot.lokikv");
        let info = engine.save_slot_to(0, &snap).unwrap();
        assert_eq!(info.tokens, saved_tokens);
        assert_eq!(info.kv_type, "f16");
        assert_eq!(info.backend, "gpu");
        assert_eq!(info.layers, cfg.n_layer);
        assert!(snap.exists());

        // Erase -> recompute produces identical tokens (prompt cache miss).
        engine.erase_slot_cache(0).unwrap();
        assert_eq!(engine.slot_statuses()[0].cached_tokens, 0);
        let after_erase = engine
            .generate_text(&moe_request(prompt.clone(), 1))
            .unwrap();
        assert_eq!(after_erase.stats.cached_prompt_tokens, 0);
        assert_eq!(after_erase.tokens, first.tokens);

        // Restore -> prefix is reused and output is identical.
        let restored = engine.restore_slot_from(0, &snap).unwrap();
        assert_eq!(restored.tokens, saved_tokens);
        assert_eq!(engine.slot_statuses()[0].cached_tokens, saved_tokens);
        let after_restore = engine
            .generate_text(&moe_request(prompt.clone(), 1))
            .unwrap();
        assert!(
            after_restore.stats.cached_prompt_tokens > 0,
            "restored snapshot prefix was not reused"
        );
        assert_eq!(after_restore.tokens, first.tokens);

        // Extend the restored prefix: output matches a fresh GPU engine.
        let extended: Vec<u32> = prompt.iter().copied().chain([19u32, 21]).collect();
        let out_ext = engine
            .generate_text(&moe_request(extended.clone(), 3))
            .unwrap();
        assert!(
            out_ext.stats.cached_prompt_tokens >= prompt.len(),
            "extended prompt did not reuse restored prefix: {:?}",
            out_ext.stats
        );
        let fresh = Engine::load(
            &model,
            EngineOptions {
                moe_expert_cache_mib: Some(2),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        let out_fresh = fresh
            .generate_text(&moe_request(extended.clone(), 3))
            .unwrap();
        assert_eq!(out_ext.tokens, out_fresh.tokens);
        assert_eq!(out_ext.tokens.len(), 3);

        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn moe_cpu_host_and_disk_expert_tiers_are_bit_exact() {
        use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
        use loki_gguf::GgmlType;
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, _cfg) = write_tiny_moe_model("offload-tier", &spec);
        let mut base = moe_test_options(Device::Cpu, 1, false, GpuWeightFormat::F16);
        base.gpu_layers = GpuLayers::Fixed(0);
        let baseline = Engine::load(&model, base.clone()).unwrap();
        let req = moe_request(vec![1, 2, 3, 4, 5, 6], 8);
        let out0 = baseline.generate_text(&req).unwrap();
        assert!(out0.tokens.len() >= 2);
        let plan0 = baseline
            .info()
            .offload
            .as_ref()
            .expect("default offload plan must be recorded");
        assert_eq!(plan0.resolved_mode, OffloadMode::Cpu);
        assert_eq!(plan0.n_gpu_layers, 0);

        // Host RAM LRU tier shared across two slots.
        let mut host_opts = base.clone();
        host_opts.max_slots = 2;
        host_opts.offload_mode = OffloadMode::Cpu;
        host_opts.moe_host_cache_mib = Some(16);
        let host_engine = Engine::load(&model, host_opts).unwrap();
        assert!(host_engine.info().backend.contains("offload tier cpu"));
        let out1 = host_engine.generate_text(&req).unwrap();
        assert_eq!(
            out1.tokens, out0.tokens,
            "host-tier decode must be bit-exact"
        );
        let plan1 = host_engine
            .info()
            .offload
            .as_ref()
            .expect("host tier offload plan");
        assert!(plan1.executed);
        assert_eq!(plan1.n_gpu_layers, 0);
        assert_eq!(plan1.resolved_mode, OffloadMode::Cpu);
        let st1 = host_engine.expert_tier_stats().expect("host tier stats");
        assert!(st1.host_enabled && !st1.disk_enabled);
        assert!(st1.host.budget_bytes == 16 * MIB);
        assert!(st1.host.entries > 0, "host cache should hold experts");
        assert_eq!(st1.host.misses > 0, true);
        let out1b = host_engine.generate_text(&req).unwrap();
        assert_eq!(out1b.tokens, out0.tokens);
        let st1b = host_engine.expert_tier_stats().unwrap();
        assert!(
            st1b.host.hits > st1.host.hits,
            "second request should reuse the shared host cache: {} vs {}",
            st1b.host.hits,
            st1.host.hits
        );

        // CPU+disk tier: build the pack, stream through a 3-slot ring with no
        // host cache, stay bit-exact.
        let dir = model.parent().unwrap().join("expert-pack");
        let mut disk_opts = base.clone();
        disk_opts.offload_mode = OffloadMode::CpuDisk;
        disk_opts.moe_expert_dir = Some(dir.clone());
        disk_opts.moe_host_cache_mib = Some(0);
        disk_opts.prefetch_slots = 3;
        let disk_engine = Engine::load(&model, disk_opts.clone()).unwrap();
        assert!(disk_engine.info().backend.contains("offload tier cpu+disk"));
        let out2 = disk_engine.generate_text(&req).unwrap();
        assert_eq!(
            out2.tokens, out0.tokens,
            "disk-tier decode must be bit-exact"
        );
        let st2 = disk_engine.expert_tier_stats().expect("disk tier stats");
        assert!(st2.disk_enabled && st2.pack_built_this_load);
        assert_eq!(st2.prefetch.slots, 3);
        assert!(st2.disk_records > 0 && st2.disk_bytes_read > 0);
        assert_eq!(st2.host.entries, 0);
        assert!(!st2.host_enabled);
        let pack_path = dir.join(crate::EXPERT_PACK_FILE_NAME);
        assert!(pack_path.exists(), "disk expert pack must be created");
        assert_eq!(std::fs::metadata(&pack_path).unwrap().len(), st2.pack_bytes);
        let plan2 = disk_engine.info().offload.as_ref().unwrap();
        assert_eq!(plan2.resolved_mode, OffloadMode::CpuDisk);
        assert_eq!(plan2.prefetch_slots, 3);
        assert!(plan2.staging_bytes > 0 && plan2.disk_pack_bytes > 0);

        // Reload the same pack with a host cache and 2-slot ring: no rebuild,
        // bit-exact, and reads populate the RAM LRU.
        let mut reuse_opts = disk_opts.clone();
        reuse_opts.moe_host_cache_mib = Some(4);
        reuse_opts.prefetch_slots = 2;
        let reuse_engine = Engine::load(&model, reuse_opts).unwrap();
        let out3 = reuse_engine.generate_text(&req).unwrap();
        assert_eq!(out3.tokens, out0.tokens);
        let out3b = reuse_engine.generate_text(&req).unwrap();
        assert_eq!(out3b.tokens, out0.tokens);
        let st3 = reuse_engine.expert_tier_stats().unwrap();
        assert!(!st3.pack_built_this_load);
        assert!(st3.host_enabled && st3.host.entries > 0);
        assert!(
            st3.host.hits > 0,
            "second request should hit the host cache"
        );
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn offload_policy_validation_reports_clear_errors() {
        use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
        use loki_gguf::GgmlType;
        let dense_model = temp_test_path("offload-dense-validation.gguf");
        write_tiny_llama_model(&dense_model);
        let dense_opts = EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            ..EngineOptions::default()
        };
        let load_err = |path: &Path, options: EngineOptions| -> String {
            match Engine::load(path, options) {
                Ok(_) => panic!("Engine::load unexpectedly succeeded"),
                Err(e) => e.to_string(),
            }
        };
        // CPU-disk dense (no expert pack) works as mmap demand paging.
        let mut o = dense_opts.clone();
        o.offload_mode = OffloadMode::CpuDisk;
        let engine = Engine::load(&dense_model, o).unwrap();
        let plan = engine.info().offload.as_ref().unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::CpuDisk);
        assert_eq!(plan.n_gpu_layers, 0);

        let mut o = dense_opts.clone();
        o.moe_expert_dir = Some(PathBuf::from("experts"));
        let msg = load_err(&dense_model, o);
        assert!(
            msg.contains("--moe-expert-dir requires an MoE model"),
            "{msg}"
        );

        let mut o = dense_opts.clone();
        o.moe_host_cache_mib = Some(8);
        let msg = load_err(&dense_model, o);
        assert!(
            msg.contains("--moe-host-cache-mib requires an MoE model"),
            "{msg}"
        );

        let mut o = dense_opts.clone();
        o.offload_mode = OffloadMode::Cpu;
        o.device = Device::Gpu;
        let msg = load_err(&dense_model, o);
        assert!(msg.contains("conflicts with --device gpu"), "{msg}");

        let mut o = dense_opts.clone();
        o.offload_mode = OffloadMode::GpuDisk;
        o.device = Device::Auto;
        let msg = load_err(&dense_model, o);
        assert!(msg.contains("requires --kv-page-dir"), "{msg}");

        let mut o = dense_opts;
        o.offload_mode = OffloadMode::CpuGpu;
        o.device = Device::Cpu;
        let msg = load_err(&dense_model, o);
        assert!(msg.contains("conflicts with --device cpu"), "{msg}");

        // Tiny MoE validation cases.
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (moe_model, _gguf, _cfg) = write_tiny_moe_model("offload-validation", &spec);
        let mut base = moe_test_options(Device::Auto, 1, false, GpuWeightFormat::F16);
        base.gpu_layers = GpuLayers::Fixed(0);

        let mut o = base.clone();
        o.offload_mode = OffloadMode::Gpu;
        o.vram_budget_mib = Some(1);
        let msg = load_err(&moe_model, o);
        assert!(msg.contains("impossible offload plan (gpu)"), "{msg}");
        assert!(msg.contains("exceeding the VRAM budget"), "{msg}");

        // MiMo2-only host cache flag is rejected on standard MoE models, while
        // the standard --moe-host-cache-mib field is accepted.
        let mut o = base.clone();
        o.host_expert_cache_mib = Some(8);
        let msg = load_err(&moe_model, o);
        assert!(
            msg.contains("only supported by the mimo2 GPU/hybrid backend"),
            "{msg}"
        );

        let mut o = base.clone();
        o.offload_mode = OffloadMode::CpuDisk;
        let msg = load_err(&moe_model, o);
        assert!(msg.contains("requires --moe-expert-dir"), "{msg}");

        let mut o = base.clone();
        o.offload_mode = OffloadMode::GpuRam;
        let msg = load_err(&moe_model, o);
        assert!(msg.contains("requires a positive host RAM budget"), "{msg}");

        let mut o = base.clone();
        o.offload_mode = OffloadMode::Gpu;
        let msg = load_err(&moe_model, o);
        assert!(msg.contains("conflicts with --gpu-layers 0"), "{msg}");

        let mut o = base.clone();
        o.offload_mode = OffloadMode::Cpu;
        o.prefetch_slots = 1;
        let msg = load_err(&moe_model, o);
        assert!(msg.contains("prefetch slots must be in 2..=4"), "{msg}");

        let mut o = base.clone();
        o.ram_budget_mib = Some(0);
        let msg = load_err(&moe_model, o);
        assert!(msg.contains("RAM budget must be positive"), "{msg}");

        // gpu+disk on MoE requires --moe-expert-dir; validation fails before
        // any pack directory is created.
        let mut o = base.clone();
        o.offload_mode = OffloadMode::GpuDisk;
        o.device = Device::Auto;
        o.vram_budget_mib = Some(512);
        o.gpu_layers = GpuLayers::All;
        let msg = load_err(&moe_model, o);
        assert!(
            msg.contains("gpu+disk for MoE requires --moe-expert-dir"),
            "{msg}"
        );

        // Explicit CPU mode overrides an implicit/all GPU layer default.
        let mut o = base;
        o.device = Device::Auto;
        o.gpu_layers = GpuLayers::All;
        o.offload_mode = OffloadMode::Cpu;
        let engine = Engine::load(&moe_model, o).unwrap();
        assert_eq!(
            engine.info().offload.as_ref().unwrap().resolved_mode,
            OffloadMode::Cpu
        );
        assert!(engine.info().backend.starts_with("cpu"));
        let _ = std::fs::remove_dir_all(dense_model.parent().unwrap());
        let _ = std::fs::remove_dir_all(moe_model.parent().unwrap());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn moe_gpu_modes_defer_pack_build_and_reconcile_plan_with_actual_backend() {
        use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
        use loki_gguf::GgmlType;
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, _cfg) = write_tiny_moe_model("offload-gpu-deferred", &spec);
        let root = model.parent().unwrap().to_path_buf();
        for (mode, extra_ram) in [(OffloadMode::CpuGpu, false), (OffloadMode::GpuRam, true)] {
            let dir = root.join(format!("unused-pack-{}", mode.as_str().replace('+', "_")));
            let mut o = moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16);
            o.gpu_layers = GpuLayers::Auto;
            o.offload_mode = mode;
            o.vram_budget_mib = Some(2048);
            o.moe_expert_dir = Some(dir.clone());
            if extra_ram {
                o.ram_budget_mib = Some(1024);
            }
            let engine = match Engine::load(&model, o) {
                Ok(engine) => engine,
                Err(e) => {
                    eprintln!(
                        "skipping moe_gpu_modes_defer_pack_build_and_reconcile_plan_with_actual_backend ({mode}): {e}"
                    );
                    let _ = std::fs::remove_dir_all(&root);
                    return;
                }
            };
            let plan = engine.info().offload.as_ref().expect("offload plan");
            assert!(plan.executed, "{mode}: plan must be reconciled");
            assert_eq!(plan.n_gpu_layers, engine.info().n_layer, "{mode}");
            assert!(
                matches!(plan.resolved_mode, OffloadMode::Gpu | OffloadMode::GpuDisk),
                "{mode}: expected full-GPU reconciliation, got {:?}",
                plan.resolved_mode
            );
            assert!(
                !dir.exists(),
                "{mode}: no CPU prefix -> first-use pack build must be deferred (found {})",
                dir.display()
            );
            // Full-GPU MoE now carries the configured host/disk expert tier
            // with deferred disk initialization (no pack built until use).
            let tier = engine
                .expert_tier_stats()
                .unwrap_or_else(|| panic!("{mode}: configured host/disk tier stats expected"));
            assert!(tier.disk_enabled, "{mode}");
            assert!(!tier.pack_built_this_load, "{mode}");
            assert_eq!(tier.pack_bytes, 0, "{mode}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn dense_cpu_disk_host_ram_lru_tier_is_bit_exact_and_bounded() {
        let model = temp_test_path("dense-host-tier.gguf");
        write_tiny_llama_model(&model);
        let req = GenerateRequest {
            beginnings: Vec::new(),
            prompt: String::new(),
            prompt_tokens: Some(vec![1, 2, 3, 4]),
            params: SamplingParams {
                ignore_eos: true,
                ..SamplingParams::greedy(6)
            },
            parse_reasoning: false,
            starts_in_reasoning: false,
            json_constraint: None,
            logit_bias: Vec::new(),
            logprobs: None,
        };
        let mut base = EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            ..EngineOptions::default()
        };
        let baseline = Engine::load(&model, base.clone()).unwrap();
        let base_out = baseline.generate_text(&req).unwrap();
        assert!(baseline.dense_tier_stats().is_none());

        // cpu+disk dense with an explicit RAM budget attaches the bounded
        // dense host-RAM LRU tier to the CPU runner.
        base.offload_mode = OffloadMode::CpuDisk;
        base.ram_budget_mib = Some(4);
        let engine = Engine::load(&model, base).unwrap();
        assert_eq!(
            engine.info().offload.as_ref().unwrap().resolved_mode,
            OffloadMode::CpuDisk
        );
        assert!(engine.info().backend.contains("dense host tier"));
        let out = engine.generate_text(&req).unwrap();
        assert_eq!(out.tokens, base_out.tokens);
        let st = engine.dense_tier_stats().expect("dense tier stats");
        assert!(st.enabled);
        assert_eq!(st.budget_bytes, 4 * MIB);
        assert!(st.entries > 0, "dense tier must cache weight tensors");
        assert!(st.misses > 0 && st.inserts > 0);
        assert!(st.used_bytes <= 4 * MIB);
        let hits = st.hits;
        let out2 = engine.generate_text(&req).unwrap();
        assert_eq!(out2.tokens, base_out.tokens);
        let st2 = engine.dense_tier_stats().unwrap();
        assert!(st2.hits > hits, "second request should reuse the dense LRU");
        assert_eq!(st2.entries, st.entries);
        assert!(engine
            .info()
            .offload
            .as_ref()
            .unwrap()
            .notes
            .iter()
            .any(|n| n.contains("dense host-RAM LRU tier active")));
        // Low-memory profile with an unset budget derives a bounded default.
        let low = EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            offload_mode: OffloadMode::CpuDisk,
            low_memory: true,
            ..EngineOptions::default()
        };
        let low_engine = Engine::load(&model, low).unwrap();
        let low_pre = low_engine
            .dense_tier_stats()
            .expect("low-memory dense tier");
        assert!(low_pre.enabled);
        assert!(low_pre.budget_bytes > 0);
        assert!(low_pre.budget_bytes <= 2048 * MIB);
        assert_eq!(low_pre.entries, 0);
        let low_out = low_engine.generate_text(&req).unwrap();
        assert_eq!(low_out.tokens, base_out.tokens);
        let low_st = low_engine.dense_tier_stats().unwrap();
        assert!(low_st.entries > 0 && low_st.used_bytes > 0);
        assert!(low_st.used_bytes <= low_st.budget_bytes);
        assert!(low_engine.info().backend.contains("dense host tier"));
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn moe_gpu_disk_expert_streaming_matches_mmap_gpu_and_cpu_paths() {
        use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
        use loki_gguf::GgmlType;
        // Raw Q4_K experts (raw GPU storage) and F32 experts (packed f16 GPU
        // storage) both stream from the NVMe pack through the prefetch ring.
        for (tag, spec) in [
            ("raw-q4k", TinyMoeSpec::q4k("qwen3moe")),
            ("packed-f32", TinyMoeSpec::small("qwen3moe", GgmlType::F32)),
        ] {
            let (model, _gguf, _cfg) =
                write_tiny_moe_model(&format!("offload-gpu-disk-{tag}"), &spec);
            let root = model.parent().unwrap().to_path_buf();
            let req = moe_request(vec![1, 2, 3, 4, 5, 6], 8);
            // CPU mmap baseline.
            let mut cpu_opts = moe_test_options(Device::Cpu, 1, false, GpuWeightFormat::F16);
            cpu_opts.gpu_layers = GpuLayers::Fixed(0);
            let cpu = Engine::load(&model, cpu_opts).unwrap();
            let cpu_out = cpu.generate_text(&req).unwrap();
            // Full-GPU mmap baseline (no host/disk tier).
            let mut gpu_opts = moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16);
            gpu_opts.gpu_layers = GpuLayers::All;
            gpu_opts.vram_budget_mib = Some(4096);
            let gpu = match Engine::load(&model, gpu_opts.clone()) {
                Ok(engine) => engine,
                Err(e) => {
                    eprintln!(
                        "skipping moe_gpu_disk_expert_streaming_matches_mmap_gpu_and_cpu_paths ({tag}): {e}"
                    );
                    let _ = std::fs::remove_dir_all(&root);
                    return;
                }
            };
            let gpu_out = gpu.generate_text(&req).unwrap();
            assert_eq!(gpu_out.tokens, cpu_out.tokens, "{tag}: GPU/CPU tokens");
            // GPU+disk: stream experts from the NVMe record pack with a
            // 3-slot prefetch ring and no host cache, deferred pack build.
            let dir = root.join(format!("expert-pack-{tag}"));
            let mut disk_opts = gpu_opts;
            disk_opts.offload_mode = OffloadMode::GpuDisk;
            disk_opts.moe_expert_dir = Some(dir.clone());
            disk_opts.moe_host_cache_mib = Some(0);
            disk_opts.prefetch_slots = 3;
            let disk = match Engine::load(&model, disk_opts) {
                Ok(engine) => engine,
                Err(e) => {
                    eprintln!(
                        "skipping moe_gpu_disk_expert_streaming_matches_mmap_gpu_and_cpu_paths ({tag}, disk load): {e}"
                    );
                    let _ = std::fs::remove_dir_all(&root);
                    return;
                }
            };
            let plan = disk.info().offload.as_ref().expect("offload plan");
            assert!(plan.executed, "{tag}");
            assert_eq!(plan.resolved_mode, OffloadMode::GpuDisk, "{tag}");
            assert_eq!(plan.n_gpu_layers, disk.info().n_layer, "{tag}");
            assert!(plan.disk_pack_bytes > 0 && plan.staging_bytes > 0, "{tag}");
            assert_eq!(plan.prefetch_slots, 3, "{tag}");
            let pre = disk.expert_tier_stats().expect("disk tier stats");
            assert!(pre.disk_enabled, "{tag}");
            assert!(!pre.pack_built_this_load, "{tag}: pack build deferred");
            assert_eq!(pre.pack_bytes, 0, "{tag}");
            assert!(
                !dir.join(crate::EXPERT_PACK_FILE_NAME).exists(),
                "{tag}: pack must not be built before first use"
            );
            let out = disk.generate_text(&req).unwrap();
            assert_eq!(out.tokens, gpu_out.tokens, "{tag}: GPU+disk tokens");
            assert_eq!(out.tokens, cpu_out.tokens, "{tag}: CPU tokens");
            let st = disk.expert_tier_stats().unwrap();
            assert!(st.disk_enabled && st.pack_built_this_load, "{tag}");
            assert!(st.pack_bytes > 0, "{tag}");
            assert!(st.disk_records > 0 && st.disk_bytes_read > 0, "{tag}");
            assert_eq!(st.prefetch.slots, 3, "{tag}");
            assert!(
                dir.join(crate::EXPERT_PACK_FILE_NAME).exists(),
                "{tag}: pack built on first use"
            );
            // Warm GPU cache: second request matches and needs no new disk
            // reads.
            let out2 = disk.generate_text(&req).unwrap();
            assert_eq!(out2.tokens, gpu_out.tokens, "{tag}: warm tokens");
            let st2 = disk.expert_tier_stats().unwrap();
            assert_eq!(st2.disk_records, st.disk_records, "{tag}");
            // Re-open the same pack with a bounded host cache: pack is reused
            // (validated, not rebuilt), RAM LRU populated, tokens unchanged.
            let mut warm_opts = moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16);
            warm_opts.gpu_layers = GpuLayers::All;
            warm_opts.vram_budget_mib = Some(4096);
            warm_opts.offload_mode = OffloadMode::GpuDisk;
            warm_opts.moe_expert_dir = Some(dir);
            warm_opts.moe_host_cache_mib = Some(16);
            warm_opts.prefetch_slots = 2;
            let warm = Engine::load(&model, warm_opts).unwrap();
            let out3 = warm.generate_text(&req).unwrap();
            assert_eq!(out3.tokens, gpu_out.tokens, "{tag}: reuse tokens");
            let st3 = warm.expert_tier_stats().unwrap();
            assert!(!st3.pack_built_this_load, "{tag}: reused pack");
            assert!(st3.host_enabled && st3.host.entries > 0, "{tag}");
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn moe_gpu_full_host_ram_tier_and_low_memory_budget_validation() {
        use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
        use loki_gguf::GgmlType;
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, _cfg) = write_tiny_moe_model("offload-gpu-host-ram", &spec);
        let root = model.parent().unwrap().to_path_buf();
        let req = moe_request(vec![1, 2, 3, 4, 5, 6], 8);
        let mut cpu_opts = moe_test_options(Device::Cpu, 1, false, GpuWeightFormat::F16);
        cpu_opts.gpu_layers = GpuLayers::Fixed(0);
        let cpu_out = Engine::load(&model, cpu_opts)
            .unwrap()
            .generate_text(&req)
            .unwrap();

        // Explicit host budget with gpu+ram resolving to a full-GPU outcome.
        let mut opts = moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16);
        opts.gpu_layers = GpuLayers::Auto;
        opts.vram_budget_mib = Some(4096);
        opts.offload_mode = OffloadMode::GpuRam;
        opts.ram_budget_mib = Some(16);
        let engine = match Engine::load(&model, opts) {
            Ok(engine) => engine,
            Err(e) => {
                eprintln!(
                    "skipping moe_gpu_full_host_ram_tier_and_low_memory_budget_validation: {e}"
                );
                let _ = std::fs::remove_dir_all(&root);
                return;
            }
        };
        let plan = engine.info().offload.as_ref().expect("offload plan");
        assert!(plan.executed);
        assert_eq!(plan.n_gpu_layers, engine.info().n_layer);
        assert!(plan.ram_resident_bytes > 0);
        assert!(plan
            .notes
            .iter()
            .any(|n| n.contains("full-GPU MoE expert cache misses")));
        let out = engine.generate_text(&req).unwrap();
        assert_eq!(out.tokens, cpu_out.tokens);
        let st = engine.expert_tier_stats().expect("host tier stats");
        assert!(st.host_enabled && !st.disk_enabled);
        assert_eq!(st.host.budget_bytes, 16 * MIB);
        assert!(st.host.entries > 0 && st.host.misses > 0);
        let out_b = engine.generate_text(&req).unwrap();
        assert_eq!(out_b.tokens, cpu_out.tokens);

        // --low-memory applies the RAM-aware automatic default (bounded by
        // 2 GiB) when no explicit budget is given.
        let mut low = moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16);
        low.gpu_layers = GpuLayers::Auto;
        low.vram_budget_mib = Some(4096);
        low.offload_mode = OffloadMode::GpuRam;
        low.low_memory = true;
        let profile = crate::ram_budget::HostBudgetProfile::detect(true);
        let expected_mib = crate::ram_budget::auto_host_cache_mib(profile);
        assert!(expected_mib <= 2048);
        let low_engine = Engine::load(&model, low).unwrap();
        let low_out = low_engine.generate_text(&req).unwrap();
        assert_eq!(low_out.tokens, cpu_out.tokens);
        let low_st = low_engine
            .expert_tier_stats()
            .expect("low-memory host tier");
        assert_eq!(low_st.host.budget_bytes, expected_mib * MIB);
        // Drop the first engine so the global claim is released before the
        // explicit-budget error checks below.
        drop(engine);
        drop(low_engine);

        // Explicit budget above the safe fraction of physical RAM fails
        // clearly before any GPU/tier allocation (low-memory cap = 25%).
        let mut over = moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16);
        over.gpu_layers = GpuLayers::Auto;
        over.vram_budget_mib = Some(4096);
        over.offload_mode = OffloadMode::GpuRam;
        over.low_memory = true;
        over.ram_budget_mib = Some(profile.total_ram_mib() * 3 / 4 + 1);
        let err = match Engine::load(&model, over) {
            Ok(_) => panic!("oversized low-memory host budget unexpectedly loaded"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("safe limit"), "{err}");
        assert!(err.contains("low-memory profile"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod moe_audit_tests {
    #![allow(unused_imports)]
    use super::tests::{moe_load_err, moe_request, moe_test_options};
    use super::*;
    use crate::config::{GpuWeightFormat, KvCacheType, MoeFastPath};
    use crate::moe_cache::{plan_expert_cache, ExpertSlotLayout, MoePoolLimits};
    use crate::planner::plan_moe_gpu_layers;
    use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
    use loki_gguf::GgmlType;

    const HUGE_POOL: MoePoolLimits = MoePoolLimits {
        max_buffer_size: 1 << 34,
        max_storage_binding_size: 1 << 32,
    };

    #[test]
    fn moe_auto_and_fixed_budget_validation_errors() {
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, _cfg) = write_tiny_moe_model("moe-budget-errors", &spec);
        let base = moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16);

        // Explicit cache reserve larger than the VRAM budget (fixed layers,
        // explicit GPU): clear error naming both flags.
        let options = EngineOptions {
            vram_budget_mib: Some(1),
            moe_expert_cache_mib: Some(2),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..base.clone()
        };
        let err = moe_load_err(&model, options);
        let msg = err.to_string();
        assert!(msg.contains("--vram-budget-mib"), "{msg}");
        assert!(msg.contains("--moe-expert-cache-mib"), "{msg}");
        assert!(msg.contains("exceeds") || msg.contains("MoE plan"), "{msg}");

        // Explicit cache equal to the budget still cannot cover dense scratch:
        // no silent over-budget allocation.
        let options = EngineOptions {
            vram_budget_mib: Some(1),
            moe_expert_cache_mib: Some(1),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..base.clone()
        };
        let err = moe_load_err(&model, options);
        let msg = err.to_string();
        assert!(msg.contains("--vram-budget-mib"), "{msg}");
        assert!(msg.contains("--moe-expert-cache-mib"), "{msg}");
        assert!(msg.contains("MoE plan exceeds --vram-budget-mib"), "{msg}");

        // Budget 0 is rejected even with an explicit cache override.
        let options = EngineOptions {
            vram_budget_mib: Some(0),
            moe_expert_cache_mib: Some(1),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..base.clone()
        };
        let err = moe_load_err(&model, options);
        assert!(
            err.to_string().contains("VRAM budget must be positive"),
            "{err}"
        );

        // Auto layers + explicit reserve exceeding budget errors rather than
        // silently falling back to CPU.
        let options = EngineOptions {
            device: Device::Auto,
            gpu_layers: GpuLayers::Auto,
            vram_budget_mib: Some(2),
            moe_expert_cache_mib: Some(8),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..base.clone()
        };
        let err = moe_load_err(&model, options);
        let msg = err.to_string();
        assert!(msg.contains("--vram-budget-mib"), "{msg}");
        assert!(msg.contains("--moe-expert-cache-mib"), "{msg}");

        // Fixed(1) explicit cache is validated against the budget too.
        let options = EngineOptions {
            gpu_layers: GpuLayers::Fixed(1),
            vram_budget_mib: Some(1),
            moe_expert_cache_mib: Some(2),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..base.clone()
        };
        let err = moe_load_err(&model, options);
        let msg = err.to_string();
        assert!(
            msg.contains("--vram-budget-mib") && msg.contains("--moe-expert-cache-mib"),
            "{msg}"
        );

        // Fixed-layer budget failures propagate under Device::Auto (no silent
        // CPU fallback): explicit reserve > budget, dense+headroom+reserve >
        // budget, and default cache with no room for one slot all surface a
        // clear EngineError::Inference naming the relevant flags.
        let fixed_auto_cases = [
            (
                "explicit reserve over budget",
                EngineOptions {
                    device: Device::Auto,
                    gpu_layers: GpuLayers::Fixed(1),
                    vram_budget_mib: Some(1),
                    moe_expert_cache_mib: Some(2),
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    ..base.clone()
                },
                vec![
                    "--vram-budget-mib",
                    "--moe-expert-cache-mib",
                    "--device cpu",
                ],
            ),
            (
                "explicit reserve plus dense exceeds budget",
                EngineOptions {
                    device: Device::Auto,
                    gpu_layers: GpuLayers::Fixed(1),
                    vram_budget_mib: Some(1),
                    moe_expert_cache_mib: Some(1),
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    ..base.clone()
                },
                vec![
                    "MoE plan exceeds --vram-budget-mib",
                    "--vram-budget-mib",
                    "--moe-expert-cache-mib",
                    "--device cpu",
                ],
            ),
            (
                "default cache no room for one slot",
                EngineOptions {
                    device: Device::Auto,
                    gpu_layers: GpuLayers::Fixed(1),
                    context_size: Some(4096),
                    vram_budget_mib: Some(1),
                    moe_expert_cache_mib: None,
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    ..base.clone()
                },
                vec![
                    "no room for one expert slot",
                    "--vram-budget-mib",
                    "--moe-expert-cache-mib",
                    "--device cpu",
                ],
            ),
        ];
        for (name, options, needles) in fixed_auto_cases {
            let err = moe_load_err(&model, options);
            assert!(
                matches!(&err, EngineError::Inference(_)),
                "{name}: expected Inference error, got {err}"
            );
            let msg = err.to_string();
            for needle in needles {
                assert!(msg.contains(needle), "{name}: missing {needle:?} in {msg}");
            }
        }

        // Auto default budget with no feasible GPU MoE plan (huge KV/scratch):
        // explicit GPU errors clearly; Auto documents CPU fallback.
        let options = EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::Auto,
            context_size: Some(4096),
            vram_budget_mib: Some(1),
            ..base.clone()
        };
        let err = moe_load_err(&model, options);
        assert!(
            err.to_string()
                .contains("auto GPU layer planner selected 0 GPU layers"),
            "{err}"
        );
        let options = EngineOptions {
            device: Device::Auto,
            gpu_layers: GpuLayers::Auto,
            context_size: Some(4096),
            vram_budget_mib: Some(1),
            ..base
        };
        let engine = Engine::load(&model, options).unwrap();
        assert!(
            engine
                .info()
                .backend
                .starts_with("cpu (auto: 0/2 GPU layers fit"),
            "{}",
            engine.info().backend
        );
        assert!(engine.moe_cache_stats().is_none());
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    fn moe_budget_validation_runs_before_cpu_and_disabled_early_returns() {
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, _cfg) = write_tiny_moe_model("moe-budget-early", &spec);
        let base = moe_test_options(Device::Auto, 1, false, GpuWeightFormat::F16);
        let zero_cases = [
            (
                "cpu device budget 0",
                EngineOptions {
                    device: Device::Cpu,
                    vram_budget_mib: Some(0),
                    ..base.clone()
                },
            ),
            (
                "fixed zero layers budget 0",
                EngineOptions {
                    device: Device::Gpu,
                    gpu_layers: GpuLayers::Fixed(0),
                    vram_budget_mib: Some(0),
                    ..base.clone()
                },
            ),
            (
                "auto layers cache disabled budget 0",
                EngineOptions {
                    device: Device::Auto,
                    gpu_layers: GpuLayers::Auto,
                    moe_expert_cache_mib: Some(0),
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    vram_budget_mib: Some(0),
                    ..base.clone()
                },
            ),
            (
                "fixed layers cache disabled budget 0",
                EngineOptions {
                    device: Device::Auto,
                    gpu_layers: GpuLayers::Fixed(1),
                    moe_expert_cache_mib: Some(0),
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    vram_budget_mib: Some(0),
                    ..base.clone()
                },
            ),
        ];
        for (name, options) in zero_cases {
            let err = moe_load_err(&model, options);
            assert!(
                matches!(&err, EngineError::Inference(_)),
                "{name}: expected Inference error, got {err}"
            );
            assert!(
                err.to_string().contains("VRAM budget must be positive"),
                "{name}: {err}"
            );
        }
        let overflow_cases = [
            (
                "cpu device budget overflow",
                EngineOptions {
                    device: Device::Cpu,
                    vram_budget_mib: Some(u64::MAX),
                    ..base.clone()
                },
            ),
            (
                "fixed zero layers budget overflow",
                EngineOptions {
                    device: Device::Gpu,
                    gpu_layers: GpuLayers::Fixed(0),
                    vram_budget_mib: Some(u64::MAX),
                    ..base.clone()
                },
            ),
            (
                "auto layers cache disabled budget overflow",
                EngineOptions {
                    device: Device::Auto,
                    gpu_layers: GpuLayers::Auto,
                    moe_expert_cache_mib: Some(0),
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    vram_budget_mib: Some(u64::MAX),
                    ..base
                },
            ),
        ];
        for (name, options) in overflow_cases {
            let err = moe_load_err(&model, options);
            assert!(
                matches!(&err, EngineError::Inference(_)),
                "{name}: expected Inference error, got {err}"
            );
            assert!(err.to_string().contains("too large"), "{name}: {err}");
        }
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn moe_gpu_auto_planner_respects_cache_budget_and_hybrid_tokens() {
        if !crate::gpu::gpu_test_available() {
            eprintln!(
                "skipping moe_gpu_auto_planner_respects_cache_budget_and_hybrid_tokens: no usable wgpu adapter"
            );
            return;
        }
        let _serial = crate::gpu::GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, gguf, cfg) = write_tiny_moe_model("moe-engine-auto", &spec);
        let root = model.parent().unwrap().to_path_buf();
        let slot_bytes = ExpertSlotLayout::new(&cfg, GpuWeightFormat::F16)
            .unwrap()
            .slot_bytes;

        // Default cache (None), 1 MiB VRAM budget: dense n=2 exceeds the usable
        // budget while n=1 fits with a positive expert-cache remainder.
        let budget1 = 1u64;
        let expected = plan_moe_gpu_layers(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            budget1,
            None,
        )
        .unwrap();
        assert_eq!(
            expected.plan.gpu_layers,
            1,
            "expected boundary 1 GPU layer: {}",
            expected.plan.summary()
        );
        assert!(expected.cache_bytes >= slot_bytes);
        assert_eq!(expected.plan.moe_cache_bytes, Some(expected.cache_bytes));
        assert!(expected.plan.total_bytes <= budget1 * MIB);
        assert!(expected.plan.breakdown().contains("moe cache"));
        let expected_pool = plan_expert_cache(
            &cfg,
            GpuWeightFormat::F16,
            expected.plan.gpu_layers,
            expected.cache_bytes,
            HUGE_POOL,
        )
        .unwrap();
        assert!(expected_pool.total_bytes <= expected.cache_bytes);

        let options = EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::Auto,
            context_size: Some(64),
            max_slots: 1,
            prompt_cache: false,
            gpu_weights: GpuWeightFormat::F16,
            kv_type: KvCacheType::F16,
            vram_budget_mib: Some(budget1),
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
        };
        let hybrid = Engine::load(&model, options.clone()).unwrap();
        let label = hybrid.info().backend.clone();
        assert!(
            label.starts_with("hybrid(auto): 1 GPU layers (last) + 1 CPU layers on"),
            "{label}"
        );
        assert!(label.contains("moe expert cache"), "{label}");
        assert!(label.contains("moe cache"), "{label}");
        let stats = hybrid.moe_cache_stats().expect("GPU MoE stats");
        assert_eq!(stats.slots, expected_pool.total_slots, "{stats:?}");
        assert_eq!(stats.shards, 1);
        assert!(stats.poisoned.is_none());

        // Conditioned fixture: hybrid greedy tokens match full all-GPU tokens.
        let prompt = vec![3u32, 7, 11, 2, 5, 9];
        let req = moe_request(prompt.clone(), 6);
        let h_out = hybrid.generate_text(&req).unwrap();
        let all_gpu = Engine::load(
            &model,
            EngineOptions {
                gpu_layers: GpuLayers::All,
                moe_expert_cache_mib: Some(2),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                vram_budget_mib: None,
                ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        let g_out = all_gpu.generate_text(&req).unwrap();
        assert_eq!(h_out.tokens.len(), 6);
        assert_eq!(
            h_out.tokens, g_out.tokens,
            "hybrid vs all-GPU greedy tokens"
        );

        // Explicit cache reserve with Auto full-model budget: reserve 1 MiB,
        // budget 4 MiB; planner picks the largest layer count fitting dense +
        // headroom + 1 MiB reserve and total_bytes stays within budget.
        let expected2 = plan_moe_gpu_layers(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            4,
            Some(1),
        )
        .unwrap();
        assert_eq!(expected2.plan.gpu_layers, cfg.n_layer);
        assert_eq!(expected2.cache_bytes, MIB);
        assert_eq!(expected2.plan.moe_cache_bytes, Some(MIB));
        assert!(expected2.plan.total_bytes <= 4 * MIB);
        let expected_pool2 = plan_expert_cache(
            &cfg,
            GpuWeightFormat::F16,
            expected2.plan.gpu_layers,
            expected2.cache_bytes,
            HUGE_POOL,
        )
        .unwrap();
        assert_eq!(
            expected_pool2.total_slots,
            (cfg.n_layer * cfg.n_expert) as u32
        );
        let auto_explicit = Engine::load(
            &model,
            EngineOptions {
                device: Device::Gpu,
                gpu_layers: GpuLayers::Auto,
                context_size: Some(64),
                max_slots: 1,
                prompt_cache: false,
                gpu_weights: GpuWeightFormat::F16,
                kv_type: KvCacheType::F16,
                vram_budget_mib: Some(4),
                moe_expert_cache_mib: Some(1),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        let label2 = auto_explicit.info().backend.clone();
        assert!(label2.starts_with("gpu(auto): 2 GPU layers"), "{label2}");
        assert!(label2.contains("moe expert cache"), "{label2}");
        assert!(label2.contains("moe cache"), "{label2}");
        let st2 = auto_explicit.moe_cache_stats().unwrap();
        assert_eq!(st2.slots, expected_pool2.total_slots);
        assert_eq!(st2.shards, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn moe_gpu_engine_hybrid_prompt_cache_snapshot_and_speculative() {
        if !crate::gpu::gpu_test_available() {
            eprintln!(
                "skipping moe_gpu_engine_hybrid_prompt_cache_snapshot_and_speculative: no usable wgpu adapter"
            );
            return;
        }
        let _serial = crate::gpu::GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, cfg) = write_tiny_moe_model("moe-engine-hybrid", &spec);
        let root = model.parent().unwrap().to_path_buf();
        let prompt = vec![3u32, 7, 11, 2, 5, 9];

        let full_engine = Engine::load(
            &model,
            EngineOptions {
                gpu_layers: GpuLayers::All,
                moe_expert_cache_mib: Some(2),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        let hybrid_engine = Engine::load(
            &model,
            EngineOptions {
                gpu_layers: GpuLayers::Fixed(1),
                prompt_cache: true,
                moe_expert_cache_mib: Some(2),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                ..moe_test_options(Device::Gpu, 1, true, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        let label = hybrid_engine.info().backend.clone();
        assert!(
            label.starts_with("hybrid: 1 GPU layers (last) + 1 CPU layers on"),
            "{label}"
        );
        assert!(label.contains("moe expert cache"), "{label}");

        // Hybrid prefill/decode matches full-GPU greedy tokens.
        let req = moe_request(prompt.clone(), 8);
        let full_out = full_engine.generate_text(&req).unwrap();
        let hyb_first = hybrid_engine.generate_text(&req).unwrap();
        assert_eq!(hyb_first.stats.cached_prompt_tokens, 0);
        assert_eq!(
            hyb_first.tokens, full_out.tokens,
            "hybrid engine vs full GPU tokens"
        );
        // Prompt-cache repeat reuses the prefix with identical output.
        let hyb_repeat = hybrid_engine.generate_text(&req).unwrap();
        assert!(
            hyb_repeat.stats.cached_prompt_tokens > 0,
            "hybrid prompt cache not reused: {:?}",
            hyb_repeat.stats
        );
        assert_eq!(hyb_repeat.tokens, hyb_first.tokens);

        // Hybrid slot snapshot save/erase/restore round-trip.
        let snap = root.join("hybrid-slot.lokikv");
        let saved_tokens = hybrid_engine.slot_statuses()[0].cached_tokens;
        assert!(saved_tokens >= prompt.len());
        let info = hybrid_engine.save_slot_to(0, &snap).unwrap();
        assert_eq!(info.tokens, saved_tokens);
        assert_eq!(info.backend, "hybrid");
        assert_eq!(info.kv_type, "f16");
        assert_eq!(info.layers, cfg.n_layer);
        hybrid_engine.erase_slot_cache(0).unwrap();
        assert_eq!(hybrid_engine.slot_statuses()[0].cached_tokens, 0);
        let after_erase = hybrid_engine.generate_text(&req).unwrap();
        assert_eq!(after_erase.stats.cached_prompt_tokens, 0);
        assert_eq!(after_erase.tokens, hyb_first.tokens);
        let restored = hybrid_engine.restore_slot_from(0, &snap).unwrap();
        assert_eq!(restored.tokens, saved_tokens);
        let after_restore = hybrid_engine.generate_text(&req).unwrap();
        assert!(after_restore.stats.cached_prompt_tokens > 0);
        assert_eq!(after_restore.tokens, hyb_first.tokens);

        // Extended prompt after restore: hybrid output matches full GPU and
        // reuses a nonzero cached prefix.
        let extended: Vec<u32> = prompt.iter().copied().chain([19u32, 23]).collect();
        let ext_req = moe_request(extended, 3);
        let h_ext = hybrid_engine.generate_text(&ext_req).unwrap();
        let f_ext = full_engine.generate_text(&ext_req).unwrap();
        assert!(h_ext.stats.cached_prompt_tokens > 0, "{:?}", h_ext.stats);
        assert_eq!(h_ext.tokens, f_ext.tokens);

        // Speculative prompt-lookup verify on full-GPU and hybrid GPU MoE.
        let spec_prompt = vec![1u32, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];
        for (name, gpu_layers) in [("full", GpuLayers::All), ("hybrid", GpuLayers::Fixed(1))] {
            let base_opts = || EngineOptions {
                gpu_layers,
                prompt_cache: false,
                moe_expert_cache_mib: Some(2),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
            };
            let plain = Engine::load(
                &model,
                EngineOptions {
                    speculative: SpeculativeMode::Off,
                    ..base_opts()
                },
            )
            .unwrap();
            let spec_engine = Engine::load(
                &model,
                EngineOptions {
                    speculative: SpeculativeMode::Prompt,
                    draft_max: 4,
                    ..base_opts()
                },
            )
            .unwrap();
            let req = moe_request(spec_prompt.clone(), 6);
            let plain_out = plain.generate_text(&req).unwrap();
            let spec_out = spec_engine.generate_text(&req).unwrap();
            assert!(
                spec_out.stats.speculative_rounds >= 1,
                "{name}: speculative prompt-lookup did not run: {:?}",
                spec_out.stats
            );
            assert_eq!(
                spec_out.tokens, plain_out.tokens,
                "{name}: speculative tokens differ from non-speculative"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn moe_gpu_fast_path_auto_vs_off_engine_and_default_planner() {
        if !crate::gpu::gpu_test_available() {
            eprintln!(
                "skipping moe_gpu_fast_path_auto_vs_off_engine_and_default_planner: no usable wgpu adapter"
            );
            return;
        }
        let _serial = crate::gpu::GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, cfg) = write_tiny_moe_model("moe-fast-engine", &spec);
        let root = model.parent().unwrap().to_path_buf();
        let base = EngineOptions {
            moe_expert_cache_mib: Some(2),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
        };
        // Default planner with explicit 2 MiB pool reserve fits the complete
        // 16-key cache (slot 49152 B * 16 = 768 KiB + ring reserve) and the
        // layer-aligned plan.
        let auto = Engine::load(
            &model,
            EngineOptions {
                moe_fast_path: MoeFastPath::Auto,
                max_materialize_bytes: None,
                ..base.clone()
            },
        )
        .unwrap();
        let off = Engine::load(
            &model,
            EngineOptions {
                moe_fast_path: MoeFastPath::Off,
                max_materialize_bytes: None,
                ..base.clone()
            },
        )
        .unwrap();
        assert_eq!(auto.info().backend, off.info().backend);
        let prompt: Vec<u32> = (0..40).map(|i| ((i * 7 + 3) % 60) as u32).collect();
        let req = moe_request(prompt.clone(), 8);
        let out_off = off.generate_text(&req).unwrap();
        let out_auto = auto.generate_text(&req).unwrap();
        assert_eq!(out_auto.tokens.len(), 8);
        assert_eq!(out_auto.tokens, out_off.tokens);
        let perf = auto.moe_perf_stats().unwrap();
        assert!(perf.fast_calls >= 8, "{perf:?}");
        assert!(perf.fast_layers >= 8 * cfg.n_layer as u64, "{perf:?}");
        assert_eq!(perf.fast_submits, perf.fast_calls, "{perf:?}");
        let off_perf = off.moe_perf_stats().unwrap();
        assert_eq!(off_perf.fast_calls, 0, "{off_perf:?}");
        assert_eq!(off_perf.fast_layers, 0, "{off_perf:?}");
        assert_eq!(off_perf.fast_submits, 0, "{off_perf:?}");
        let st = auto.moe_cache_stats().unwrap();
        assert_eq!(st.slots, (cfg.n_layer * cfg.n_expert) as u32);
        assert_eq!(st.evictions, 0, "{st:?}");
        assert!(st.hits > 0, "{st:?}");
        // Off never uses the fast path even with a complete resident cache.
        let p2: Vec<u32> = (0..8).map(|i| ((i * 7 + 3) % 60) as u32).collect();
        let _ = off.generate_text(&moe_request(p2, 4));
        assert_eq!(off.moe_perf_stats().unwrap().fast_calls, 0);
        // Default planner (no explicit cache MiB) also fits the complete
        // small key space and reaches the fast path.
        let def = Engine::load(
            &model,
            EngineOptions {
                moe_fast_path: MoeFastPath::Auto,
                max_materialize_bytes: None,
                ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        assert_eq!(
            def.moe_cache_stats().unwrap().slots,
            (cfg.n_layer * cfg.n_expert) as u32
        );
        let p3: Vec<u32> = (0..40).map(|i| ((i * 7 + 3) % 60) as u32).collect();
        let dout = def.generate_text(&moe_request(p3, 8)).unwrap();
        assert_eq!(dout.tokens, out_off.tokens);
        assert!(def.moe_perf_stats().unwrap().fast_calls >= 8);

        // Auto fast path with prompt cache: repeated prompt reuses the cached
        // prefix, a slot snapshot save/erase/restore round-trips, and the
        // restored prefix still runs on the complete-cache fast path.
        let auto_cache = Engine::load(
            &model,
            EngineOptions {
                prompt_cache: true,
                moe_fast_path: MoeFastPath::Auto,
                max_materialize_bytes: None,
                ..base.clone()
            },
        )
        .unwrap();
        let cache_req = moe_request(prompt.clone(), 8);
        let cache_first = auto_cache.generate_text(&cache_req).unwrap();
        assert_eq!(cache_first.tokens, out_off.tokens);
        assert!(auto_cache.moe_perf_stats().unwrap().fast_calls >= 8);
        let cache_repeat = auto_cache.generate_text(&cache_req).unwrap();
        assert!(
            cache_repeat.stats.cached_prompt_tokens > 0,
            "fast prompt cache not reused: {:?}",
            cache_repeat.stats
        );
        assert_eq!(cache_repeat.tokens, cache_first.tokens);
        let snap = root.join("fast-slot.lokikv");
        let saved_tokens = auto_cache.slot_statuses()[0].cached_tokens;
        assert!(saved_tokens >= prompt.len());
        let saved_info = auto_cache.save_slot_to(0, &snap).unwrap();
        assert_eq!(saved_info.tokens, saved_tokens);
        auto_cache.erase_slot_cache(0).unwrap();
        assert_eq!(auto_cache.slot_statuses()[0].cached_tokens, 0);
        let after_erase = auto_cache.generate_text(&cache_req).unwrap();
        assert_eq!(after_erase.tokens, cache_first.tokens);
        let restored_info = auto_cache.restore_slot_from(0, &snap).unwrap();
        assert_eq!(restored_info.tokens, saved_tokens);
        let before_restored_fast = auto_cache.moe_perf_stats().unwrap().fast_calls;
        let after_restore = auto_cache.generate_text(&cache_req).unwrap();
        assert!(
            after_restore.stats.cached_prompt_tokens > 0,
            "restored fast prompt cache not reused: {:?}",
            after_restore.stats
        );
        assert_eq!(after_restore.tokens, cache_first.tokens);
        assert!(
            auto_cache.moe_perf_stats().unwrap().fast_calls > before_restored_fast,
            "restored-prefix decode did not use the fast path"
        );

        // Prompt-lookup speculative decoding on Auto fast-ready engines:
        // verify rows use the fast batch path and greedy tokens match the
        // non-speculative engine.
        let load_spec = |speculative: SpeculativeMode| {
            Engine::load(
                &model,
                EngineOptions {
                    speculative,
                    draft_max: 4,
                    moe_fast_path: MoeFastPath::Auto,
                    max_materialize_bytes: None,
                    ..base.clone()
                },
            )
            .unwrap()
        };
        let plain = load_spec(SpeculativeMode::Off);
        let spec_engine = load_spec(SpeculativeMode::Prompt);
        let warm_req = moe_request(prompt.clone(), 1);
        let _ = plain.generate_text(&warm_req).unwrap();
        let _ = spec_engine.generate_text(&warm_req).unwrap();
        assert_eq!(plain.moe_cache_stats().unwrap().evictions, 0);
        assert_eq!(spec_engine.moe_cache_stats().unwrap().evictions, 0);
        let spec_prompt = vec![1u32, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];
        let spec_req = moe_request(spec_prompt, 6);
        let before_spec_fast = spec_engine.moe_perf_stats().unwrap().fast_calls;
        let plain_out = plain.generate_text(&spec_req).unwrap();
        let spec_out = spec_engine.generate_text(&spec_req).unwrap();
        assert!(
            spec_out.stats.speculative_rounds >= 1,
            "speculative prompt-lookup did not run: {:?}",
            spec_out.stats
        );
        assert_eq!(spec_out.tokens, plain_out.tokens);
        assert!(
            spec_engine.moe_perf_stats().unwrap().fast_calls > before_spec_fast,
            "speculative verify rows did not use the fast path"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn moe_gpu_pinned_partial_fast_path_engine_and_prompt_cache() {
        use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
        use loki_gguf::GgmlType;

        if !crate::gpu::gpu_test_available() {
            eprintln!(
                "skipping moe_gpu_pinned_partial_fast_path_engine_and_prompt_cache: no usable wgpu adapter"
            );
            return;
        }
        let _serial = crate::gpu::GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        spec.n_layer = 3;
        let (model, _gguf, cfg) = write_tiny_moe_model("moe-pinned-engine", &spec);
        assert_eq!(cfg.n_layer, 3);
        let slot_bytes = crate::moe_cache::ExpertSlotLayout::new(&cfg, GpuWeightFormat::F16)
            .unwrap()
            .slot_bytes;
        assert_eq!(slot_bytes, 49_152);
        let root = model.parent().unwrap().to_path_buf();
        let prompt: Vec<u32> = (0..40).map(|i| ((i * 7 + 3) % 60) as u32).collect();
        let req = moe_request(prompt.clone(), 8);
        // 1 MiB pool / 49152 B slot = 21 slots of 24 keys -> P=2, D=5.
        let base = EngineOptions {
            moe_expert_cache_mib: Some(1),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
        };
        let off = Engine::load(
            &model,
            EngineOptions {
                moe_fast_path: MoeFastPath::Off,
                max_materialize_bytes: None,
                ..base.clone()
            },
        )
        .unwrap();
        let auto = Engine::load(
            &model,
            EngineOptions {
                moe_fast_path: MoeFastPath::Auto,
                max_materialize_bytes: None,
                ..base.clone()
            },
        )
        .unwrap();
        assert_eq!(auto.info().backend, off.info().backend);
        let st_auto_start = auto.moe_cache_stats().expect("GPU MoE stats");
        assert_eq!(st_auto_start.slots, 21, "{st_auto_start:?}");
        assert_eq!(st_auto_start.keys, 24, "{st_auto_start:?}");
        assert_eq!(st_auto_start.pinned_layers, Some(2), "{st_auto_start:?}");
        assert_eq!(st_auto_start.pinned_slots, Some(16), "{st_auto_start:?}");
        assert_eq!(st_auto_start.resident, 16, "{st_auto_start:?}");
        assert_eq!(st_auto_start.misses, 16, "{st_auto_start:?}");
        assert_eq!(st_auto_start.uploads, 16, "{st_auto_start:?}");
        assert_eq!(st_auto_start.waves, 0, "{st_auto_start:?}");
        assert!(st_auto_start.poisoned.is_none(), "{st_auto_start:?}");
        let st_off_start = off.moe_cache_stats().unwrap();
        assert_eq!(st_off_start.slots, 21, "{st_off_start:?}");
        assert_eq!(st_off_start.keys, 24, "{st_off_start:?}");
        assert_eq!(st_off_start.pinned_layers, Some(0), "{st_off_start:?}");
        assert_eq!(st_off_start.pinned_slots, Some(0), "{st_off_start:?}");
        assert_eq!(st_off_start.resident, 0, "{st_off_start:?}");
        assert_eq!(st_off_start.misses, 0, "{st_off_start:?}");
        assert_eq!(st_off_start.uploads, 0, "{st_off_start:?}");
        let auto_start_perf = auto.moe_perf_stats().expect("GPU MoE perf stats");
        assert_eq!(auto_start_perf.preload_slots, 16, "{auto_start_perf:?}");
        assert_eq!(
            auto_start_perf.preload_bytes,
            16 * slot_bytes,
            "{auto_start_perf:?}"
        );
        assert!(
            auto_start_perf.preload_ns > 0,
            "preload time missing: {auto_start_perf:?}"
        );
        assert_eq!(auto_start_perf.fast_calls, 0, "{auto_start_perf:?}");
        let off_start_perf = off.moe_perf_stats().expect("GPU MoE perf stats");
        assert_eq!(off_start_perf.preload_slots, 0, "{off_start_perf:?}");
        assert_eq!(off_start_perf.preload_bytes, 0, "{off_start_perf:?}");
        assert_eq!(off_start_perf.preload_ns, 0, "{off_start_perf:?}");

        let out_off = off.generate_text(&req).unwrap();
        let out_auto = auto.generate_text(&req).unwrap();
        assert_eq!(out_auto.tokens.len(), 8);
        assert_eq!(
            out_auto.tokens, out_off.tokens,
            "partial pinned Auto vs Off greedy tokens"
        );
        let perf = auto.moe_perf_stats().unwrap();
        assert!(perf.fast_calls > 0, "{perf:?}");
        assert_eq!(perf.fast_layers, 2 * perf.fast_calls, "{perf:?}");
        assert_eq!(perf.fast_submits, perf.fast_calls, "{perf:?}");
        assert!(perf.router_syncs > 0, "{perf:?}");
        assert_eq!(perf.router_syncs, perf.fast_calls, "{perf:?}");
        assert_eq!(perf.ffn_submits, perf.fast_calls, "{perf:?}");
        assert_eq!(
            perf.preload_slots, auto_start_perf.preload_slots,
            "{perf:?}"
        );
        assert_eq!(
            perf.preload_bytes, auto_start_perf.preload_bytes,
            "{perf:?}"
        );
        assert_eq!(perf.preload_ns, auto_start_perf.preload_ns, "{perf:?}");
        let off_perf = off.moe_perf_stats().unwrap();
        assert_eq!(off_perf.fast_calls, 0, "{off_perf:?}");
        assert_eq!(off_perf.fast_layers, 0, "{off_perf:?}");
        assert_eq!(off_perf.fast_submits, 0, "{off_perf:?}");
        let st_auto = auto.moe_cache_stats().unwrap();
        assert_eq!(st_auto.pinned_layers, Some(2));
        assert_eq!(st_auto.pinned_slots, Some(16));
        assert!(st_auto.evictions > 0, "{st_auto:?}");
        assert_eq!(st_auto.uploads, st_auto.misses, "{st_auto:?}");
        assert!(st_auto.poisoned.is_none(), "{st_auto:?}");

        // Prompt-cache repeat + slot snapshot save/erase/restore still work on
        // the partial pinned Auto engine.
        let auto_cache = Engine::load(
            &model,
            EngineOptions {
                prompt_cache: true,
                moe_fast_path: MoeFastPath::Auto,
                max_materialize_bytes: None,
                ..base.clone()
            },
        )
        .unwrap();
        let cache_req = moe_request(prompt.clone(), 8);
        let cache_first = auto_cache.generate_text(&cache_req).unwrap();
        assert_eq!(cache_first.tokens, out_off.tokens);
        let perf_first = auto_cache.moe_perf_stats().unwrap();
        assert!(perf_first.fast_calls > 0, "{perf_first:?}");
        assert_eq!(perf_first.fast_layers, 2 * perf_first.fast_calls);
        assert_eq!(perf_first.preload_slots, 16, "{perf_first:?}");
        assert_eq!(perf_first.preload_bytes, 16 * slot_bytes, "{perf_first:?}");
        assert!(perf_first.preload_ns > 0, "{perf_first:?}");
        let cache_repeat = auto_cache.generate_text(&cache_req).unwrap();
        assert!(
            cache_repeat.stats.cached_prompt_tokens > 0,
            "partial pinned prompt cache not reused: {:?}",
            cache_repeat.stats
        );
        assert_eq!(cache_repeat.tokens, cache_first.tokens);
        let snap = root.join("pinned-slot.lokikv");
        let saved_tokens = auto_cache.slot_statuses()[0].cached_tokens;
        assert!(saved_tokens >= prompt.len());
        let saved_info = auto_cache.save_slot_to(0, &snap).unwrap();
        assert_eq!(saved_info.tokens, saved_tokens);
        auto_cache.erase_slot_cache(0).unwrap();
        assert_eq!(auto_cache.slot_statuses()[0].cached_tokens, 0);
        let after_erase = auto_cache.generate_text(&cache_req).unwrap();
        assert_eq!(after_erase.stats.cached_prompt_tokens, 0);
        assert_eq!(after_erase.tokens, cache_first.tokens);
        let restored_info = auto_cache.restore_slot_from(0, &snap).unwrap();
        assert_eq!(restored_info.tokens, saved_tokens);
        let before_restored_fast = auto_cache.moe_perf_stats().unwrap();
        let after_restore = auto_cache.generate_text(&cache_req).unwrap();
        assert!(
            after_restore.stats.cached_prompt_tokens > 0,
            "restored partial pinned prompt cache not reused: {:?}",
            after_restore.stats
        );
        assert_eq!(after_restore.tokens, cache_first.tokens);
        let after_restored_fast = auto_cache.moe_perf_stats().unwrap();
        assert!(
            after_restored_fast.fast_calls > before_restored_fast.fast_calls,
            "restored partial pinned decode did not use the fast prefix"
        );
        assert_eq!(
            after_restored_fast.fast_layers,
            2 * after_restored_fast.fast_calls
        );
        let st_cache = auto_cache.moe_cache_stats().unwrap();
        assert_eq!(st_cache.pinned_layers, Some(2));
        assert_eq!(st_cache.pinned_slots, Some(16));
        assert_eq!(st_cache.slots, 21);
        assert!(st_cache.poisoned.is_none(), "{st_cache:?}");
        assert_eq!(st_cache.uploads, st_cache.misses);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn moe_gpu_engine_poisoned_stats_and_serialized_schema() {
        if !crate::gpu::gpu_test_available() {
            eprintln!(
                "skipping moe_gpu_engine_poisoned_stats_and_serialized_schema: no usable wgpu adapter"
            );
            return;
        }
        let _serial = crate::gpu::GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, _cfg) = write_tiny_moe_model("moe-engine-poison", &spec);
        let root = model.parent().unwrap().to_path_buf();
        let engine = Engine::load(
            &model,
            EngineOptions {
                moe_expert_cache_mib: Some(2),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        let shared = engine
            .inner
            .moe_shared
            .as_ref()
            .expect("GPU MoE engine must retain its shared GPU handle");
        assert!(shared.set_test_moe_pack_failure(Some("audit injected poison".into())));
        let err = engine
            .generate_text(&moe_request(vec![1, 2], 2))
            .unwrap_err();
        assert!(err.to_string().contains("audit injected poison"), "{err}");
        shared.clear_test_moe_pack_failure();
        let stats = engine.moe_cache_stats().expect("/props stats available");
        assert!(
            stats
                .poisoned
                .as_deref()
                .is_some_and(|m| m.contains("audit injected poison")),
            "{stats:?}"
        );
        // Same JSON shape `/props` embeds under `moe_cache`.
        let value = serde_json::to_value(&stats).unwrap();
        assert!(value["poisoned"]
            .as_str()
            .unwrap()
            .contains("audit injected poison"));
        assert!(value["slots"].as_u64().unwrap() > 0);
        assert_eq!(value["uploads"], value["misses"]);
        // Subsequent requests fail cleanly (fail-stop) with the same poison.
        let err = engine
            .generate_text(&moe_request(vec![1, 2], 2))
            .unwrap_err();
        assert!(err.to_string().contains("poisoned"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod moe_raw_audit_tests {
    #![allow(unused_imports)]
    use super::tests::{moe_load_err, moe_request, moe_test_options};
    use super::*;
    use crate::config::{GpuWeightFormat, MoeExpertFormat};
    use crate::moe_cache::{ExpertSlotLayout, ExpertStorageMode, RawExpertKind, RawQuantType};
    use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
    use loki_gguf::GgmlType;

    #[test]
    fn moe_engine_raw_format_rejects_unsupported_experts() {
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (model, _gguf, _cfg) = write_tiny_moe_model("moe-raw-unsupported", &spec);
        let base = moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16);
        let cases = [
            (
                "gpu fixed",
                EngineOptions {
                    moe_expert_format: MoeExpertFormat::Raw,
                    moe_fast_path: MoeFastPath::Off,
                    max_materialize_bytes: None,
                    moe_expert_cache_mib: Some(2),
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    ..base.clone()
                },
            ),
            (
                "auto fixed",
                EngineOptions {
                    device: Device::Auto,
                    gpu_layers: GpuLayers::Fixed(1),
                    moe_expert_format: MoeExpertFormat::Raw,
                    moe_fast_path: MoeFastPath::Off,
                    max_materialize_bytes: None,
                    moe_expert_cache_mib: Some(2),
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    ..base.clone()
                },
            ),
            (
                "auto layers",
                EngineOptions {
                    device: Device::Auto,
                    gpu_layers: GpuLayers::Auto,
                    moe_expert_format: MoeExpertFormat::Raw,
                    moe_fast_path: MoeFastPath::Off,
                    max_materialize_bytes: None,
                    moe_expert_cache_mib: Some(2),
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    ..base.clone()
                },
            ),
        ];
        for (name, options) in cases {
            let err = moe_load_err(&model, options);
            assert!(
                matches!(&err, EngineError::Inference(_)),
                "{name}: expected Inference error, got {err}"
            );
            let msg = err.to_string();
            assert!(msg.contains("--moe-expert-format raw"), "{name}: {msg}");
            assert!(msg.contains("unsupported raw GGML type"), "{name}: {msg}");
            assert!(msg.contains("F32"), "{name}: {msg}");
        }
        let _ = std::fs::remove_dir_all(model.parent().unwrap());
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn moe_engine_auto_raw_and_explicit_formats() {
        if !crate::gpu::gpu_test_available() {
            eprintln!("skipping moe_engine_auto_raw_and_explicit_formats: no usable wgpu adapter");
            return;
        }
        let _serial = crate::gpu::GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::raw_moe("qwen3moe", GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K);
        let (model, _gguf, cfg) = write_tiny_moe_model("moe-raw-engine", &spec);
        let root = model.parent().unwrap().to_path_buf();
        let kind = RawExpertKind {
            gate_ty: RawQuantType::Q4_K,
            down_ty: RawQuantType::Q6_K,
        };
        let raw_slot = ExpertSlotLayout::from_storage(&cfg, ExpertStorageMode::Raw(kind))
            .unwrap()
            .slot_bytes;
        let f16_slot = ExpertSlotLayout::new(&cfg, GpuWeightFormat::F16)
            .unwrap()
            .slot_bytes;
        let q8_slot = ExpertSlotLayout::new(&cfg, GpuWeightFormat::Q8_0)
            .unwrap()
            .slot_bytes;
        assert_eq!(raw_slot, 128_000);
        assert_eq!(f16_slot, 393_216);
        let keys = (cfg.n_layer * cfg.n_expert) as u32;
        let cache_bytes = 2 * MIB;
        let base = EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::All,
            moe_expert_cache_mib: Some(2),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
        };
        let req = moe_request(vec![3, 7, 11, 2, 5, 9], 4);

        // Auto on Q4_K/Q6_K selects raw storage, uses the smaller raw slots,
        // and names the raw types in the backend label.
        let auto = Engine::load(&model, base.clone()).unwrap();
        let auto_label = auto.info().backend.clone();
        assert!(
            auto_label.contains("moe experts raw Q4_K/Q6_K"),
            "{auto_label}"
        );
        assert!(auto_label.contains("moe expert cache"), "{auto_label}");
        let st = auto.moe_cache_stats().unwrap();
        assert_eq!(st.storage.as_deref(), Some("raw"));
        assert_eq!(st.expert_format.as_deref(), Some("Q4_K/Q6_K"));
        assert_eq!(st.gate_type.as_deref(), Some("Q4_K"));
        assert_eq!(st.down_type.as_deref(), Some("Q6_K"));
        assert_eq!(st.slot_bytes, Some(raw_slot));
        let raw_slots = (cache_bytes / raw_slot).min(u64::from(keys)) as u32;
        assert_eq!(st.slots, raw_slots);
        assert!(raw_slots > (cache_bytes / f16_slot).min(u64::from(keys)) as u32);
        let auto_out = auto.generate_text(&req).unwrap();
        assert_eq!(auto_out.tokens.len(), 4);

        // Explicit raw matches auto raw storage.
        let raw = Engine::load(
            &model,
            EngineOptions {
                moe_expert_format: MoeExpertFormat::Raw,
                moe_fast_path: MoeFastPath::Off,
                max_materialize_bytes: None,
                ..base.clone()
            },
        )
        .unwrap();
        let raw_st = raw.moe_cache_stats().unwrap();
        assert_eq!(raw_st.storage.as_deref(), Some("raw"));
        assert_eq!(raw_st.slot_bytes, Some(raw_slot));
        let raw_out = raw.generate_text(&req).unwrap();
        assert_eq!(raw_out.tokens, auto_out.tokens);

        // Explicit f16/q8_0 force the packed Phase-1 path and larger slots.
        let packed = Engine::load(
            &model,
            EngineOptions {
                moe_expert_format: MoeExpertFormat::F16,
                moe_fast_path: MoeFastPath::Off,
                max_materialize_bytes: None,
                ..base.clone()
            },
        )
        .unwrap();
        let p_label = packed.info().backend.clone();
        assert!(!p_label.contains("moe experts raw"), "{p_label}");
        let pst = packed.moe_cache_stats().unwrap();
        assert_eq!(pst.storage.as_deref(), Some("packed"));
        assert_eq!(pst.expert_format.as_deref(), Some("f16"));
        assert_eq!(pst.gate_type, None);
        assert_eq!(pst.down_type, None);
        assert_eq!(pst.slot_bytes, Some(f16_slot));
        assert_eq!(pst.slots, 5); // floor(2 MiB / 393216)
        let packed_out = packed.generate_text(&req).unwrap();
        assert_eq!(packed_out.tokens.len(), 4);

        let packed_q8 = Engine::load(
            &model,
            EngineOptions {
                moe_expert_format: MoeExpertFormat::Q8_0,
                moe_fast_path: MoeFastPath::Off,
                max_materialize_bytes: None,
                ..base.clone()
            },
        )
        .unwrap();
        let q8_st = packed_q8.moe_cache_stats().unwrap();
        assert_eq!(q8_st.storage.as_deref(), Some("packed"));
        assert_eq!(q8_st.expert_format.as_deref(), Some("q8_0"));
        assert_eq!(q8_st.slot_bytes, Some(q8_slot));
        assert!(q8_slot > raw_slot && q8_slot < f16_slot);

        // Fixed layer count (hybrid GPU suffix) also resolves and uses raw
        // storage.
        let hybrid = Engine::load(
            &model,
            EngineOptions {
                gpu_layers: GpuLayers::Fixed(1),
                ..base.clone()
            },
        )
        .unwrap();
        let h_label = hybrid.info().backend.clone();
        assert!(h_label.starts_with("hybrid: 1 GPU layers"), "{h_label}");
        assert!(h_label.contains("moe experts raw Q4_K/Q6_K"), "{h_label}");
        let hst = hybrid.moe_cache_stats().unwrap();
        assert_eq!(hst.storage.as_deref(), Some("raw"));
        assert_eq!(hst.slot_bytes, Some(raw_slot));
        let h_out = hybrid.generate_text(&req).unwrap();
        assert_eq!(h_out.tokens.len(), 4);

        // F32-source experts stay on the packed path with Auto.
        let f32_spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (f32_model, _f32_gguf, f32_cfg) = write_tiny_moe_model("moe-packed-engine", &f32_spec);
        let f32_slot = ExpertSlotLayout::new(&f32_cfg, GpuWeightFormat::F16)
            .unwrap()
            .slot_bytes;
        let f32_engine = Engine::load(
            &f32_model,
            EngineOptions {
                moe_expert_cache_mib: Some(2),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                ..moe_test_options(Device::Gpu, 1, false, GpuWeightFormat::F16)
            },
        )
        .unwrap();
        let f32_label = f32_engine.info().backend.clone();
        assert!(!f32_label.contains("moe experts raw"), "{f32_label}");
        let fst = f32_engine.moe_cache_stats().unwrap();
        assert_eq!(fst.storage.as_deref(), Some("packed"));
        assert_eq!(fst.expert_format.as_deref(), Some("f16"));
        assert_eq!(fst.slot_bytes, Some(f32_slot));

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(f32_model.parent().unwrap());
    }

    #[test]
    fn glm5_auto_cpu_fallback_rejects_explicit_gpu_only_options() {
        let base = EngineOptions {
            device: Device::Auto,
            context_size: Some(64),
            max_slots: 1,
            prompt_cache: false,
            ..EngineOptions::default()
        };
        assert!(validate_glm5_next_auto_cpu_fallback(&base).is_ok());
        let mut layers = base.clone();
        layers.gpu_layers = GpuLayers::Fixed(4);
        assert!(validate_glm5_next_auto_cpu_fallback(&layers).is_ok());
        let mut auto_layers = base.clone();
        auto_layers.gpu_layers = GpuLayers::Auto;
        assert!(validate_glm5_next_auto_cpu_fallback(&auto_layers).is_ok());
        for mutate in [
            (|o: &mut EngineOptions| o.vram_budget_mib = Some(8192)) as fn(&mut EngineOptions),
            |o: &mut EngineOptions| o.moe_expert_cache_mib = Some(1024),
            |o: &mut EngineOptions| o.host_expert_cache_mib = Some(2048),
            |o: &mut EngineOptions| o.moe_host_cache_mib = Some(2048),
            |o: &mut EngineOptions| o.moe_expert_format = MoeExpertFormat::Raw,
            |o: &mut EngineOptions| o.moe_fast_path = MoeFastPath::Off,
        ] {
            let mut o = base.clone();
            mutate(&mut o);
            match validate_glm5_next_auto_cpu_fallback(&o) {
                Err(EngineError::UnsupportedFeature(msg)) => {
                    assert!(msg.starts_with("glm5-next: "), "{msg}");
                }
                other => {
                    panic!("explicit GPU-only option must be rejected on CPU fallback: {other:?}")
                }
            }
        }
    }

    #[test]
    fn validate_mimo2_options_accepts_gpu_hybrid_and_rejects_deferred_features() {
        let base = EngineOptions {
            device: Device::Cpu,
            context_size: Some(64),
            max_slots: 1,
            prompt_cache: false,
            ..EngineOptions::default()
        };
        assert!(validate_mimo2_options(&base).is_ok());
        let mut auto = base.clone();
        auto.device = Device::Auto;
        assert!(validate_mimo2_options(&auto).is_ok());
        let mut fixed0 = base.clone();
        fixed0.gpu_layers = GpuLayers::Fixed(0);
        assert!(validate_mimo2_options(&fixed0).is_ok());
        let mut gpu_auto = base.clone();
        gpu_auto.device = Device::Auto;
        gpu_auto.gpu_layers = GpuLayers::Auto;
        gpu_auto.vram_budget_mib = Some(8192);
        gpu_auto.moe_expert_cache_mib = Some(1024);
        gpu_auto.host_expert_cache_mib = Some(4096);
        gpu_auto.mimo2_prefill_chunk = Some(8);
        gpu_auto.moe_expert_format = MoeExpertFormat::Raw;
        gpu_auto.moe_fast_path = MoeFastPath::Off;
        assert!(
            validate_mimo2_options(&gpu_auto).is_ok(),
            "GPU/hybrid options must be accepted: {:?}",
            validate_mimo2_options(&gpu_auto)
        );
        for layers in [GpuLayers::All, GpuLayers::Fixed(4), GpuLayers::Fixed(0)] {
            let mut gpu = base.clone();
            gpu.device = Device::Gpu;
            gpu.gpu_layers = layers;
            assert!(
                validate_mimo2_options(&gpu).is_ok(),
                "device gpu with layers {layers} must validate"
            );
        }

        let reject = |opts: EngineOptions, needle: &str| match validate_mimo2_options(&opts) {
            Err(EngineError::UnsupportedFeature(msg)) => {
                assert!(msg.starts_with("mimo2:"), "{msg}");
                assert!(msg.contains(needle), "{msg}");
            }
            other => panic!("expected mimo2 option rejection containing {needle:?}, got {other:?}"),
        };
        // CPU-only backend keeps rejecting GPU/expert-cache options.
        let mut o = base.clone();
        o.gpu_layers = GpuLayers::Fixed(4);
        reject(o, "hybrid/GPU layer offload");
        let mut o = base.clone();
        o.gpu_layers = GpuLayers::Auto;
        reject(o, "GPU layer planning");
        let mut o = base.clone();
        o.moe_expert_cache_mib = Some(1024);
        reject(o, "MoE expert cache");
        let mut o = base.clone();
        o.host_expert_cache_mib = Some(1024);
        reject(o, "MoE expert cache");
        let mut o = base.clone();
        o.mimo2_prefill_chunk = Some(8);
        reject(o, "prefill chunk");
        let mut o = base.clone();
        o.moe_expert_format = MoeExpertFormat::Raw;
        reject(o, "MoE expert cache");
        let mut o = base.clone();
        o.vram_budget_mib = Some(8192);
        reject(o, "GPU memory/weight");
        // GPU path still rejects packed weight/expert formats and bad budgets.
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.gpu_layers = GpuLayers::Fixed(49);
        reject(o, "exceeds mimo2 text layers");
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.moe_expert_format = MoeExpertFormat::Q8_0;
        reject(o, "MoE expert cache");
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.gpu_weights = GpuWeightFormat::F32;
        reject(o, "GPU memory/weight");
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.host_expert_cache_mib = Some(crate::mimo2::MAX_HOST_EXPERT_CACHE_MIB + 1);
        reject(o, "host expert cache budget");
        for bad in [0usize, MAX_MIMO2_PREFILL_CHUNK + 1] {
            let mut o = base.clone();
            o.device = Device::Gpu;
            o.mimo2_prefill_chunk = Some(bad);
            reject(o, "prefill chunk");
        }
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.vram_budget_mib = Some(0);
        assert!(matches!(
            validate_mimo2_options(&o),
            Err(EngineError::Inference(_))
        ));
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.moe_expert_cache_mib = Some(MAX_EXPERT_CACHE_MIB + 1);
        reject(o, "expert cache budget");
        // Speculative decoding options are forwarded to the CPU runner (and
        // fall back to standard decode on GPU/hybrid backends); other deferred
        // features remain rejected on both CPU and GPU paths.
        for gpu in [false, true] {
            let mut base2 = base.clone();
            if gpu {
                base2.device = Device::Gpu;
            }
            let mut o = base2.clone();
            o.speculative = SpeculativeMode::Prompt;
            assert!(
                validate_mimo2_options(&o).is_ok(),
                "speculative prompt must validate"
            );
            let mut o = base2.clone();
            o.speculative = SpeculativeMode::Draft;
            o.draft_model = Some(PathBuf::from("draft.gguf"));
            assert!(
                validate_mimo2_options(&o).is_ok(),
                "speculative draft options must validate"
            );
            let mut o = base2.clone();
            o.prompt_cache_dir = Some(PathBuf::from("cache"));
            reject(o, "prompt-cache snapshots");
            let mut o = base2.clone();
            o.kv_page_dir = Some(PathBuf::from("pages"));
            reject(o, "paged KV cache");
            let mut o = base2.clone();
            o.kv_pool_mib = Some(64);
            reject(o, "paged KV cache");
            let mut o = base2.clone();
            o.kv_page_kib = Some(16);
            reject(o, "paged KV cache");
            let mut o = base2;
            o.kv_type = KvCacheType::Int8;
            reject(o, "f32 KV cache");
        }
    }

    #[test]
    fn adapter_option_validators_accept_speculative_modes() {
        let base = EngineOptions {
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            context_size: Some(64),
            max_slots: 1,
            ..EngineOptions::default()
        };
        for mode in [SpeculativeMode::Prompt, SpeculativeMode::Auto] {
            let opts = EngineOptions {
                speculative: mode,
                ..base.clone()
            };
            assert!(validate_minimaxm3_options(&opts).is_ok());
            assert!(validate_mimo2_options(&opts).is_ok());
            assert!(validate_glm5_next_options(&opts).is_ok());
            assert!(validate_muse_options(&opts).is_ok());
            assert!(validate_qwen4exp_options(&opts).is_ok());
            assert!(validate_deepseek_v41_options(&opts).is_ok());
        }
        let draft = EngineOptions {
            speculative: SpeculativeMode::Draft,
            draft_model: Some(PathBuf::from("draft.gguf")),
            ..base
        };
        assert!(validate_minimaxm3_options(&draft).is_ok());
        assert!(validate_mimo2_options(&draft).is_ok());
        assert!(validate_glm5_next_options(&draft).is_ok());
        assert!(validate_muse_options(&draft).is_ok());
        assert!(validate_qwen4exp_options(&draft).is_ok());
        assert!(validate_deepseek_v41_options(&draft).is_ok());
    }

    #[test]
    fn adapter_draft_model_rejects_incompatible_tokenizer_before_decode() {
        use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
        use loki_gguf::GgmlType;

        let target = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("minimaxm3_tiny.gguf");
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (draft_path, _gguf, _cfg) = write_tiny_moe_model("adapter-draft-vocab", &spec);
        let opts = EngineOptions {
            device: Device::Cpu,
            context_size: Some(64),
            max_slots: 1,
            prompt_cache: false,
            gpu_layers: GpuLayers::Fixed(0),
            speculative: SpeculativeMode::Draft,
            draft_model: Some(draft_path.clone()),
            draft_max: 4,
            ..EngineOptions::default()
        };
        match Engine::load(&target, opts) {
            Err(EngineError::DraftModel(msg)) => {
                assert!(
                    msg.contains("vocabulary size 64 differs from target vocabulary size 32"),
                    "{msg}"
                );
            }
            Err(other) => panic!("expected DraftModel vocabulary mismatch, got {other}"),
            Ok(_) => panic!("expected DraftModel vocabulary mismatch, got success"),
        }
        if let Some(root) = draft_path.parent() {
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[test]
    fn deepseek_auto_cpu_fallback_validates_gpu_only_options() {
        let base = EngineOptions {
            device: Device::Auto,
            gpu_layers: GpuLayers::All,
            ..EngineOptions::default()
        };
        assert!(validate_deepseek_v41_auto_cpu_fallback(&base).is_ok());
        let reject = |opts: EngineOptions, needle: &str| {
            let err = validate_deepseek_v41_auto_cpu_fallback(&opts)
                .expect_err("GPU-only option must be rejected on the CPU fallback");
            let msg = err.to_string();
            assert!(msg.contains("deepseek_v41:"), "{msg}");
            assert!(msg.contains(needle), "{msg} missing {needle:?}");
        };
        let mut o = base.clone();
        o.host_expert_cache_mib = Some(1);
        reject(o, "GPU MoE expert cache options");
        let mut o = base.clone();
        o.moe_expert_format = MoeExpertFormat::Raw;
        reject(o, "GPU MoE expert cache options");
        let mut o = base.clone();
        o.vram_budget_mib = Some(1);
        reject(o, "GPU memory/weight options");
        let mut o = base.clone();
        o.moe_expert_cache_mib = Some(1);
        reject(o, "GPU MoE expert cache options");
    }

    #[test]
    fn qwen4_mimo2_muse_auto_cpu_fallback_rejects_gpu_only_options() {
        let base = EngineOptions {
            device: Device::Auto,
            gpu_layers: GpuLayers::All,
            ..EngineOptions::default()
        };
        assert!(validate_qwen4exp_auto_cpu_fallback(&base).is_ok());
        assert!(validate_mimo2_auto_cpu_fallback(&base).is_ok());
        assert!(validate_muse_auto_cpu_fallback(&base).is_ok());

        // Explicit GPU-only budgets/caches/formats must not be silently
        // ignored when Device::Auto falls back to the CPU runner.
        let mut vram = base.clone();
        vram.vram_budget_mib = Some(1024);
        for (arch, validate) in [
            (
                "qwen4exp",
                validate_qwen4exp_auto_cpu_fallback
                    as fn(&EngineOptions) -> Result<(), EngineError>,
            ),
            ("mimo2", validate_mimo2_auto_cpu_fallback),
            ("muse-glimmer", validate_muse_auto_cpu_fallback),
        ] {
            let msg = validate(&vram)
                .expect_err("auto fallback must reject explicit VRAM budget")
                .to_string();
            assert!(msg.contains(arch), "{arch}: {msg}");
        }

        let mut cache = base.clone();
        cache.moe_expert_cache_mib = Some(1024);
        for (arch, validate) in [
            (
                "qwen4exp",
                validate_qwen4exp_auto_cpu_fallback
                    as fn(&EngineOptions) -> Result<(), EngineError>,
            ),
            ("mimo2", validate_mimo2_auto_cpu_fallback),
            ("muse-glimmer", validate_muse_auto_cpu_fallback),
        ] {
            let msg = validate(&cache)
                .expect_err("auto fallback must reject explicit expert cache budget")
                .to_string();
            assert!(msg.contains(arch), "{arch}: {msg}");
        }

        let mut raw = base.clone();
        raw.moe_expert_format = MoeExpertFormat::Raw;
        assert!(validate_mimo2_auto_cpu_fallback(&raw).is_err());
        assert!(validate_muse_auto_cpu_fallback(&raw).is_err());
        let mut chunk = base.clone();
        chunk.mimo2_prefill_chunk = Some(8);
        assert!(validate_mimo2_auto_cpu_fallback(&chunk).is_err());
        let mut weights = base.clone();
        weights.gpu_weights = GpuWeightFormat::F32;
        assert!(validate_qwen4exp_auto_cpu_fallback(&weights).is_err());
        assert!(validate_muse_auto_cpu_fallback(&weights).is_err());
    }
}
