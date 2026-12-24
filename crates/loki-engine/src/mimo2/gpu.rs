//! GPU/hybrid forward pass for the MiMo-V2.6-Flash (`mimo2`) architecture.
//!
//! Non-expert weights (embeddings, attention, dense FFN, routers, output head)
//! are uploaded once into VRAM in their raw GGUF storage (Q8_0 raw blocks or
//! F32). Routed MoE experts live in a host-RAM tier (`host_experts`) and are
//! evaluated on the CPU, except for the most used ones, which are kept in spare
//! VRAM and run on the GPU. With the tier disabled, experts are streamed from the
//! mapped file into a bounded VRAM LRU cache in per-layer waves instead and
//! evaluated by raw Q3_K/Q4_K/Q5_K WGSL kernels over a contiguous active-expert
//! buffer. F32 expert tensors (synthetic/tiny fixtures only) are uploaded
//! directly and evaluated with the generic F32 GEMV kernels.
//!
//! A partial layer count executes the first `layers` blocks on the GPU and
//! hands the residual stream to the CPU runner for the remaining blocks
//! (`Mimo2HybridRunner`). The CPU-only `Mimo2Runner` path is unchanged.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use loki_gguf::{GgmlType, GgufFile};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::config::{KvCacheType, MoeFastPath};
use crate::gpu::QUANT_SEGMENTS_WGSL;
use crate::gpu_awake::GpuKeepAwake;
use crate::gpu_checkpoint::Checkpoints;
use crate::gpu_context::{Placement, Resize};
use crate::gpu_gemm::{with_products, Groups};
use crate::gpu_memory::WeightBuffer;
use crate::gpu_stream::{ExpertStream, OnDemand};
use crate::host_experts::{
    default_host_expert_budget_mib, release_mapping, EvalScratch, ExpertActivation, ExpertLayer,
    ExpertView, HostExperts, RoutedExpert, VramExperts,
};
use crate::keeps::{Both, InVram, Keeps, Marks, Memory, Rows, Vram};
use crate::mimo2::config::Mimo2Config;
use crate::mimo2::ops::{moe_route, rope_inv_freq};
use crate::mimo2::runner::{validate_runner_config, Mimo2Runner};
use crate::mimo2::{
    Mimo2GpuSummary, DEFAULT_MIMO2_PREFILL_CHUNK, MAX_HOST_EXPERT_CACHE_MIB,
    MAX_MIMO2_PREFILL_CHUNK,
};
use crate::planner::{budget_bytes_from_mib, DEFAULT_VRAM_BUDGET_MIB, MIB, VRAM_HEADROOM_PERCENT};
use crate::prompt_images::PromptImages;
use crate::EngineError;

fn gpu_err(msg: impl Into<String>) -> EngineError {
    EngineError::Inference(format!("mimo2 gpu: {}", msg.into()))
}

fn align_up_u64(n: u64, align: u64) -> u64 {
    if n == 0 {
        0
    } else {
        n.saturating_add(align - 1) / align * align
    }
}

/// Optional tuning knobs for the public GPU/hybrid runners.
#[derive(Debug, Clone, Copy)]
pub struct Mimo2GpuOptions {
    pub vram_budget_mib: Option<u64>,
    pub expert_cache_mib: Option<u64>,
    /// Host-RAM expert tier budget in MiB. Experts outside the VRAM cache are
    /// evaluated on the CPU from this tier (`None` uses the RAM that is
    /// available now minus a reserve; `Some(0)` disables the tier and stages
    /// every VRAM miss across the bus instead; explicit positive values must
    /// fit at least one expert; GPU/hybrid only).
    pub host_expert_cache_mib: Option<u64>,
    /// Batched prompt prefill chunk size in tokens (`None` uses 16, or 4 in
    /// low-memory mode; `1` disables batched prefill, values above 32 are
    /// rejected).
    pub prefill_chunk: Option<usize>,
    /// Low-memory profile: caps automatic host cache at 1 GiB and default
    /// prefill chunk at 4 tokens.
    pub low_memory: bool,
    pub fast_path: MoeFastPath,
    /// Test/tuning cap on VRAM expert-cache slots (0 = no cache).
    pub max_cache_slots: Option<u32>,
    /// Test/tuning cap on slots per cache shard.
    pub shard_slot_limit: Option<u32>,
}

impl Default for Mimo2GpuOptions {
    fn default() -> Self {
        Self {
            vram_budget_mib: None,
            expert_cache_mib: None,
            host_expert_cache_mib: None,
            prefill_chunk: None,
            low_memory: false,
            fast_path: MoeFastPath::Auto,
            max_cache_slots: None,
            shard_slot_limit: None,
        }
    }
}

/// KV rows of a layer for `capacity` positions: full layers reserve `capacity`
/// rows, sliding layers `min(capacity, swa_span)`.
fn mimo2_kv_rows(cfg: &Mimo2Config, layer: usize, capacity: usize) -> usize {
    if cfg.is_swa(layer) {
        capacity.min(cfg.swa_span)
    } else {
        capacity
    }
}

/// Bytes of the half-float key and value of one position.
fn mimo2_kv_row_bytes(cfg: &Mimo2Config, layer: usize) -> u64 {
    (cfg.kv_heads(layer) as u64)
        .saturating_mul((cfg.head_dim + cfg.v_head_dim) as u64)
        .saturating_mul(2)
}

/// Exact half-float KV bytes of a GPU layer for `capacity` positions.
pub(crate) fn mimo2_gpu_kv_layer_bytes(cfg: &Mimo2Config, layer: usize, capacity: usize) -> u64 {
    (mimo2_kv_rows(cfg, layer, capacity) as u64).saturating_mul(mimo2_kv_row_bytes(cfg, layer))
}

/// Exact half-float KV bytes for text layers `start_layer..end_layer`.
pub(crate) fn mimo2_gpu_kv_layers_bytes(
    cfg: &Mimo2Config,
    capacity: usize,
    start_layer: usize,
    end_layer: usize,
) -> u64 {
    let start = start_layer.min(cfg.text_layers);
    let end = end_layer.min(cfg.text_layers).max(start);
    let mut total = 0u64;
    for layer in start..end {
        total = total.saturating_add(mimo2_gpu_kv_layer_bytes(cfg, layer, capacity));
    }
    total
}

/// Bytes of the attention scores of one token.
fn score_bytes(cfg: &Mimo2Config, capacity: usize) -> u64 {
    (cfg.n_head as u64)
        .saturating_mul(capacity as u64)
        .saturating_mul(4)
}

/// Exact float count of the aux buffer (norms/sinks/router biases/inv freqs).
fn aux_float_count(cfg: &Mimo2Config, layers: usize) -> Result<u64, EngineError> {
    let layers = layers.min(cfg.text_layers);
    let mut total = 0u64;
    for layer in 0..layers {
        total = total
            .checked_add(2 * cfg.n_embd as u64)
            .ok_or_else(|| gpu_err("aux layout overflow"))?;
        if cfg.is_swa(layer) {
            total = total
                .checked_add(cfg.n_head as u64)
                .ok_or_else(|| gpu_err("aux layout overflow"))?;
        }
        if cfg.is_moe(layer) {
            total = total
                .checked_add(cfg.n_expert as u64)
                .ok_or_else(|| gpu_err("aux layout overflow"))?;
        }
    }
    total = total
        .checked_add(cfg.n_embd as u64)
        .and_then(|v| v.checked_add(cfg.rope_dim as u64))
        .ok_or_else(|| gpu_err("aux layout overflow"))?;
    Ok(total)
}

/// Validate a storage-buffer allocation against device limits (pure helper
/// used by both the runtime allocator and tests).
fn check_storage_size(
    label: &str,
    size: u64,
    max_buffer: u64,
    max_binding: u64,
) -> Result<(), String> {
    let limit = max_buffer.min(max_binding);
    if size > limit {
        return Err(format!(
            "{label} needs {size} bytes, above the device storage buffer limit {limit} bytes (max_buffer_size {max_buffer}, max_storage_buffer_binding_size {max_binding})"
        ));
    }
    Ok(())
}

/// Runtime routed-expert cache counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mimo2ExpertCacheStats {
    pub slots: u32,
    pub shards: u32,
    pub slot_bytes: u64,
    pub resident: u32,
    /// Unique-key VRAM expert cache hits: decode counts each selected expert
    /// once (top-k ids are distinct); batched prefill counts each unique
    /// expert per MoE layer wave once even when multiple token/rank pairs share
    /// it (the active wave is therefore reused by those pairs).
    pub hits: u64,
    /// Unique-key VRAM expert cache misses (same per-wave deduplication as
    /// `hits`; one miss is staged/uploaded once per unique key).
    pub misses: u64,
    pub evictions: u64,
    /// Unique-key VRAM uploads (`misses` that were written to the active wave,
    /// including streaming runs without a VRAM cache).
    pub uploads: u64,
    pub uploaded_bytes: u64,
    /// Host-RAM expert tier capacity in experts (`0` = disabled).
    #[serde(default)]
    pub host_slots: u32,
    /// Experts currently resident in the host tier.
    #[serde(default)]
    pub host_resident: u32,
    /// Bytes of lazy host slot buffers allocated so far.
    #[serde(default)]
    pub host_allocated_bytes: u64,
    /// Host-tier lookups that found the expert resident or already loading.
    #[serde(default)]
    pub host_hits: u64,
    /// Host-tier lookups that had to read the expert from storage.
    #[serde(default)]
    pub host_misses: u64,
    #[serde(default)]
    pub host_evictions: u64,
    /// Experts loaded by the background fill of unused host slots.
    #[serde(default)]
    pub host_prefetches: u64,
}

// ---------------------------------------------------------------------------
// Uniform parameter blocks (must match the WGSL structs exactly)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemvParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    res_off: u32,
    row_start: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedParams {
    token: u32,
    out_off: u32,
    hidden: u32,
    _p0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormParams {
    n: u32,
    in_off: u32,
    out_off: u32,
    weight_off: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SiluParams {
    n: u32,
    a_off: u32,
    b_off: u32,
    out_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    pos: u32,
    n_q_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    v_head_dim: u32,
    rope_half: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    k_cache_off: u32,
    v_cache_off: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    value_scale: f32,
    is_ring: u32,
    span: u32,
    inv_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnParams {
    pos: u32,
    start: u32,
    n_q_head: u32,
    n_kv_head: u32,
    group: u32,
    head_dim: u32,
    v_head_dim: u32,
    q_off: u32,
    out_off: u32,
    scores_off: u32,
    k_cache_off: u32,
    v_cache_off: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    score_stride: u32,
    scale: f32,
    sink_off: u32,
    is_ring: u32,
    span: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CombineParams {
    n: u32,
    res_off: u32,
    tmp_stride: u32,
    topk: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScaleAddParams {
    n: u32,
    res_off: u32,
    src_off: u32,
    rank: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RouteParams {
    n_expert: u32,
    top_k: u32,
    bias_off: u32,
    router_off: u32,
    n_tokens: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemvBatchParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    res_off: u32,
    row_start: u32,
    n_tokens: u32,
    /// Distance between the results of two tokens.
    out_step: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedBatchParams {
    n_tokens: u32,
    hidden: u32,
    out_off: u32,
    is_q8: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BatchRopeParams {
    pos_start: u32,
    n_tokens: u32,
    n_q_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    v_head_dim: u32,
    rope_half: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    qkv_stride: u32,
    k_cache_off: u32,
    v_cache_off: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    value_scale: f32,
    is_ring: u32,
    span: u32,
    inv_off: u32,
    store_temp: u32,
    k_tmp_stride: u32,
    v_tmp_stride: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnBatchParams {
    pos_start: u32,
    n_tokens: u32,
    n_q_head: u32,
    n_kv_head: u32,
    group: u32,
    head_dim: u32,
    v_head_dim: u32,
    q_off: u32,
    out_off: u32,
    qkv_stride: u32,
    out_stride: u32,
    k_cache_off: u32,
    v_cache_off: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    score_stride: u32,
    scale: f32,
    sink_off: u32,
    is_ring: u32,
    span: u32,
    temp_k_stride: u32,
    temp_v_stride: u32,
    store_temp: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SiluBatchParams {
    n_tokens: u32,
    n: u32,
    a_off: u32,
    b_off: u32,
    out_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CombineBatchParams {
    n: u32,
    res_off: u32,
    tmp_stride: u32,
    topk: u32,
    token_start: u32,
    wave_tokens: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExpertParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    slots_off: u32,
    outputs_off: u32,
    slot_words: u32,
    mat_off_words: u32,
    row_words: u32,
    topk: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

// ---------------------------------------------------------------------------
// Activation layout and pipeline/bind-group helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct ActLayout {
    h: u32,
    normed: u32,
    qkv: u32,
    attn_out: u32,
    gate: u32,
    up: u32,
    act: u32,
    router: u32,
    tmp_down: u32,
    logits: u32,
    total_floats: u32,
}

impl ActLayout {
    fn new(cfg: &Mimo2Config) -> Result<Self, EngineError> {
        let hidden = cfg.n_embd;
        let ff_scratch = cfg.n_ff_dense.max(cfg.n_ff_expert).max(1);
        let max_qkv = (0..cfg.text_layers)
            .map(|l| cfg.qkv_rows(l))
            .max()
            .unwrap_or(0);
        let attn_out = cfg.n_head * cfg.v_head_dim;
        let mut cur = 0usize;
        let mut alloc = |n: usize| -> Result<u32, EngineError> {
            let off = cur;
            cur = cur
                .checked_add(n.next_multiple_of(4))
                .ok_or_else(|| gpu_err("activation layout overflow"))?;
            if cur > u32::MAX as usize {
                return Err(gpu_err("activation layout exceeds 2^32 floats"));
            }
            Ok(off as u32)
        };
        let h = alloc(hidden)?;
        let normed = alloc(hidden)?;
        let qkv = alloc(max_qkv)?;
        let attn_out = alloc(attn_out)?;
        let gate = alloc(ff_scratch)?;
        let up = alloc(ff_scratch)?;
        let act = alloc(ff_scratch)?;
        let router = alloc(cfg.n_expert.max(1))?;
        let tmp_down = alloc(hidden)?;
        let logits = alloc(cfg.n_vocab)?;
        Ok(Self {
            h,
            normed,
            qkv,
            attn_out,
            gate,
            up,
            act,
            router,
            tmp_down,
            logits,
            total_floats: cur as u32,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct BatchActLayout {
    h: u32,
    normed: u32,
    qkv: u32,
    attn_out: u32,
    gate: u32,
    up: u32,
    act: u32,
    router: u32,
    total_floats: u32,
}

impl BatchActLayout {
    fn new(cfg: &Mimo2Config, batch_max: usize) -> Result<Self, EngineError> {
        let b = batch_max.max(1);
        let hidden = cfg.n_embd;
        let ff_scratch = cfg.n_ff_dense.max(cfg.n_ff_expert).max(1);
        let max_qkv = (0..cfg.text_layers)
            .map(|l| cfg.qkv_rows(l))
            .max()
            .unwrap_or(0);
        let attn_out = cfg.n_head * cfg.v_head_dim;
        let mut cur = 0usize;
        let mut alloc = |n: usize| -> Result<u32, EngineError> {
            let size = n
                .next_multiple_of(4)
                .checked_mul(b)
                .ok_or_else(|| gpu_err("batch activation layout overflow"))?;
            let off = cur;
            cur = cur
                .checked_add(size)
                .ok_or_else(|| gpu_err("batch activation layout overflow"))?;
            if cur > u32::MAX as usize {
                return Err(gpu_err("batch activation layout exceeds 2^32 floats"));
            }
            Ok(off as u32)
        };
        let h = alloc(hidden)?;
        let normed = alloc(hidden)?;
        let qkv = alloc(max_qkv)?;
        let attn_out = alloc(attn_out)?;
        let gate = alloc(ff_scratch)?;
        let up = alloc(ff_scratch)?;
        let act = alloc(ff_scratch)?;
        let router = alloc(cfg.n_expert.max(1))?;
        Ok(Self {
            h,
            normed,
            qkv,
            attn_out,
            gate,
            up,
            act,
            router,
            total_floats: cur as u32,
        })
    }
}

fn batch_buffer_sizes(
    cfg: &Mimo2Config,
    capacity: usize,
    layers: usize,
    batch_max: usize,
    topk: usize,
) -> Result<[u64; 10], EngineError> {
    let b = batch_max.max(1) as u64;
    let layout = BatchActLayout::new(cfg, batch_max.max(1))?;
    let mut max_k_row = 0u64;
    let mut max_v_row = 0u64;
    for layer in 0..layers.min(cfg.text_layers) {
        let kvh = cfg.kv_heads(layer) as u64;
        max_k_row = max_k_row.max(kvh * cfg.head_dim as u64);
        max_v_row = max_v_row.max(kvh * cfg.v_head_dim as u64);
    }
    let mul = |a: u64, b: u64| -> Result<u64, EngineError> {
        a.checked_mul(b)
            .ok_or_else(|| gpu_err("batch buffer byte estimate overflow"))
    };
    let bp = mul(b, topk as u64)?;
    let route_bytes = align_up_u64(mul(bp, 4)?, 256);
    let sizes = [
        align_up_u64(mul(layout.total_floats as u64, 4)?, 256),
        align_up_u64(
            mul(mul(b, cfg.n_head as u64)?, mul(capacity as u64, 4)?)?,
            256,
        ),
        align_up_u64(mul(bp, mul(cfg.n_ff_expert as u64, 4)?)?, 256),
        align_up_u64(mul(bp, mul(cfg.n_embd as u64, 4)?)?, 256),
        align_up_u64(mul(b, 4)?, 256),
        route_bytes,
        route_bytes,
        route_bytes,
        align_up_u64(mul(mul(b, max_k_row)?, 2)?, 256),
        align_up_u64(mul(mul(b, max_v_row)?, 2)?, 256),
    ];
    let _ = layers;
    Ok(sizes)
}

fn host_cache_slots_for_budget(
    mib: u64,
    slot_bytes: u64,
    explicit: bool,
) -> Result<u64, EngineError> {
    if mib == 0 {
        return Ok(0);
    }
    let bytes = mib
        .checked_mul(MIB)
        .ok_or_else(|| gpu_err("host expert cache budget overflow"))?;
    if slot_bytes == 0 {
        if explicit {
            return Err(gpu_err(format!(
                "--host-expert-cache-mib {mib} requested but these GPU layers contain no raw-cached MoE experts"
            )));
        }
        return Ok(0);
    }
    let slots = bytes / slot_bytes;
    if explicit && slots == 0 {
        return Err(gpu_err(format!(
            "--host-expert-cache-mib {mib} MiB is smaller than one packed expert slot ({:.2} MiB)",
            slot_bytes as f64 / MIB as f64
        )));
    }
    Ok(slots)
}

/// Upper bound on any single batch activation/scratch buffer allocation, used
/// to fall back to sequential prefill before `make_storage` could fail on the
/// adapter's storage buffer/binding limits.
fn batch_buffer_max_bytes(
    cfg: &Mimo2Config,
    capacity: usize,
    layers: usize,
    batch_max: usize,
    topk: usize,
) -> Result<u64, EngineError> {
    Ok(batch_buffer_sizes(cfg, capacity, layers, batch_max, topk)?
        .into_iter()
        .max()
        .unwrap_or(0))
}

fn batch_scratch_fits_device(
    cfg: &Mimo2Config,
    capacity: usize,
    layers: usize,
    batch_max: usize,
    topk: usize,
    max_buffer: u64,
    max_binding: u64,
) -> Result<bool, EngineError> {
    Ok(
        batch_buffer_max_bytes(cfg, capacity, layers, batch_max, topk)?
            <= max_buffer.min(max_binding),
    )
}

fn batch_buffer_bytes(
    cfg: &Mimo2Config,
    capacity: usize,
    layers: usize,
    batch_max: usize,
    topk: usize,
) -> Result<u64, EngineError> {
    let sizes = batch_buffer_sizes(cfg, capacity, layers, batch_max, topk)?;
    let mut total = 0u64;
    for size in sizes {
        total = total.saturating_add(size);
    }
    Ok(total)
}

#[derive(Debug)]
struct BatchWavePlan {
    t0: usize,
    t1: usize,
    experts: Vec<u32>,
    slots: Vec<u32>,
}

/// Greedily pack contiguous token waves whose union of selected experts fits
/// `wave_cap` (which must be at least `topk` so one token always fits). Slots
/// map every `(local_token, rank)` pair of the wave to its unique expert index.
fn plan_batch_moe_waves(
    route_ids: &[u32],
    len: usize,
    topk: usize,
    wave_cap: usize,
) -> Result<Vec<BatchWavePlan>, EngineError> {
    if topk == 0 || wave_cap < topk {
        return Err(gpu_err(format!(
            "batch MoE wave cannot fit a single token ({topk} experts, {wave_cap} wave slots)"
        )));
    }
    if route_ids.len() < len.saturating_mul(topk) {
        return Err(gpu_err("batched MoE route ids are truncated"));
    }
    let mut plans: Vec<BatchWavePlan> = Vec::new();
    let mut t0 = 0usize;
    while t0 < len {
        let mut union: Vec<u32> = Vec::new();
        let mut t1 = t0;
        while t1 < len {
            let mut next = union.clone();
            for r in 0..topk {
                let expert = route_ids[t1 * topk + r];
                if !next.contains(&expert) {
                    next.push(expert);
                }
            }
            if next.len() <= wave_cap {
                union = next;
                t1 += 1;
            } else {
                break;
            }
        }
        if t1 == t0 {
            return Err(gpu_err(format!(
                "batch MoE wave cannot fit a single token ({topk} experts, {wave_cap} wave slots)"
            )));
        }
        let mut slots = Vec::with_capacity((t1 - t0) * topk);
        for t in t0..t1 {
            for r in 0..topk {
                let expert = route_ids[t * topk + r];
                let pos = union
                    .iter()
                    .position(|&e| e == expert)
                    .ok_or_else(|| gpu_err("missing expert in batch wave union"))?;
                slots.push(pos as u32);
            }
        }
        plans.push(BatchWavePlan {
            t0,
            t1,
            experts: union,
            slots,
        });
        t0 = t1;
    }
    Ok(plans)
}

struct BatchLayerOps {
    norm1: NormOp,
    norm2: NormOp,
    qkv: GemvOp,
    attn_out: GemvOp,
    dense: Option<DenseOps>,
    router: Option<GemvOp>,
    route: Option<RouteOp>,
}

struct BatchRawOps {
    experts: ExpertBinds,
    combine: RawBindOp,
}

struct BatchBuffers {
    layout: BatchActLayout,
    act: wgpu::Buffer,
    scores: wgpu::Buffer,
    moe_act: wgpu::Buffer,
    moe_tmp: wgpu::Buffer,
    tokens: wgpu::Buffer,
    route_ids: wgpu::Buffer,
    route_weights: wgpu::Buffer,
    route_slots: wgpu::Buffer,
    bk_tmp: wgpu::Buffer,
    bv_tmp: wgpu::Buffer,
    embed_kind: GemvKind,
    embed_param: wgpu::Buffer,
    embed_bg: wgpu::BindGroup,
}

#[allow(dead_code)]
struct BatchOps {
    batch_max: usize,
    layout: BatchActLayout,
    act: wgpu::Buffer,
    scores: wgpu::Buffer,
    moe_act: wgpu::Buffer,
    moe_tmp: wgpu::Buffer,
    tokens: wgpu::Buffer,
    route_ids: wgpu::Buffer,
    route_weights: wgpu::Buffer,
    route_slots: wgpu::Buffer,
    bk_tmp: wgpu::Buffer,
    bv_tmp: wgpu::Buffer,
    embed_kind: GemvKind,
    #[allow(dead_code)]
    embed_param: wgpu::Buffer,
    embed_bg: wgpu::BindGroup,
    layers: Vec<BatchLayerOps>,
    rope_param: wgpu::Buffer,
    attn_param: wgpu::Buffer,
    raw: BatchRawOps,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    source: &str,
    entry: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: entry,
        compilation_options: Default::default(),
    })
}

fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    })
}

fn make_uniform(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

fn make_storage(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    extra: wgpu::BufferUsages,
) -> Result<wgpu::Buffer, EngineError> {
    let limits = device.limits();
    let max_buffer = limits.max_buffer_size;
    let max_binding = limits.max_storage_buffer_binding_size as u64;
    check_storage_size(label, size, max_buffer, max_binding).map_err(gpu_err)?;
    Ok(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
    }))
}

fn write_bytes(queue: &wgpu::Queue, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
    if data.len() % 4 == 0 {
        queue.write_buffer(buffer, offset, data);
    } else {
        let mut padded = data.to_vec();
        while padded.len() % 4 != 0 {
            padded.push(0);
        }
        queue.write_buffer(buffer, offset, &padded);
    }
}

fn write_param<T: Pod>(queue: &wgpu::Queue, buffer: &wgpu::Buffer, value: &T) {
    queue.write_buffer(buffer, 0, bytemuck::bytes_of(value));
}

fn bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    entries: &[wgpu::BindGroupEntry<'_>],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries,
    })
}

fn bind_buf<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

struct Mimo2Pipelines {
    gemv_f32: wgpu::ComputePipeline,
    gemv_q8: wgpu::ComputePipeline,
    /// One pipeline per entry of [`GEMV4_LANES`].
    gemv4_q8: [wgpu::ComputePipeline; 3],
    /// Many tokens at once; see [`GEMM_MIN_ROWS`].
    /// For both sizes of [`Groups`].
    gemm_q8: [wgpu::ComputePipeline; 2],
    embed_f32: wgpu::ComputePipeline,
    embed_q8: wgpu::ComputePipeline,
    rmsnorm: wgpu::ComputePipeline,
    silu_mul: wgpu::ComputePipeline,
    rope_fused: wgpu::ComputePipeline,
    attn: wgpu::ComputePipeline,
    combine: wgpu::ComputePipeline,
    scale_add: wgpu::ComputePipeline,
    route_select: wgpu::ComputePipeline,
    embed_batch: wgpu::ComputePipeline,
    gemv_batch_f32: wgpu::ComputePipeline,
    gemv_batch_q8: wgpu::ComputePipeline,
    rope_batch: wgpu::ComputePipeline,
    attn_batch: wgpu::ComputePipeline,
    silu_batch: wgpu::ComputePipeline,
    combine_batch: wgpu::ComputePipeline,
    raw_gate_up_q3k: wgpu::ComputePipeline,
    /// Indexed by [`RawDownKind`].
    raw_down: [wgpu::ComputePipeline; RawDownKind::ALL.len()],
}

struct Mimo2Layouts {
    gemv: wgpu::BindGroupLayout,
    silu: wgpu::BindGroupLayout,
    rope: wgpu::BindGroupLayout,
    attn: wgpu::BindGroupLayout,
    combine: wgpu::BindGroupLayout,
    scale: wgpu::BindGroupLayout,
    route: wgpu::BindGroupLayout,
    raw: wgpu::BindGroupLayout,
    embed_batch: wgpu::BindGroupLayout,
    rope_batch: wgpu::BindGroupLayout,
    attn_batch: wgpu::BindGroupLayout,
    gemv_layout: wgpu::PipelineLayout,
    silu_layout: wgpu::PipelineLayout,
    rope_layout: wgpu::PipelineLayout,
    attn_layout: wgpu::PipelineLayout,
    combine_layout: wgpu::PipelineLayout,
    scale_layout: wgpu::PipelineLayout,
    route_layout: wgpu::PipelineLayout,
    raw_layout: wgpu::PipelineLayout,
    embed_batch_layout: wgpu::PipelineLayout,
    rope_batch_layout: wgpu::PipelineLayout,
    attn_batch_layout: wgpu::PipelineLayout,
}

impl Mimo2Layouts {
    fn new(device: &wgpu::Device) -> Self {
        let gemv = make_layout(
            device,
            "mimo2-gemv-bgl",
            &[
                storage_entry(0, false),
                storage_entry(1, true),
                uniform_entry(2),
            ],
        );
        let silu = make_layout(
            device,
            "mimo2-silu-bgl",
            &[storage_entry(0, false), uniform_entry(2)],
        );
        let rope = make_layout(
            device,
            "mimo2-rope-bgl",
            &[
                storage_entry(0, false),
                storage_entry(1, false),
                storage_entry(2, true),
                uniform_entry(3),
            ],
        );
        let attn = make_layout(
            device,
            "mimo2-attn-bgl",
            &[
                storage_entry(0, false),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                uniform_entry(4),
            ],
        );
        let combine = make_layout(
            device,
            "mimo2-combine-bgl",
            &[
                storage_entry(0, false),
                storage_entry(1, true),
                storage_entry(2, true),
                uniform_entry(3),
            ],
        );
        let scale = make_layout(
            device,
            "mimo2-scale-bgl",
            &[
                storage_entry(0, false),
                storage_entry(1, true),
                uniform_entry(2),
            ],
        );
        let route = make_layout(
            device,
            "mimo2-route-bgl",
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                uniform_entry(4),
            ],
        );
        let embed_batch = make_layout(
            device,
            "mimo2-embed-batch-bgl",
            &[
                storage_entry(0, false),
                storage_entry(1, true),
                storage_entry(2, true),
                uniform_entry(3),
            ],
        );
        let rope_batch = make_layout(
            device,
            "mimo2-rope-batch-bgl",
            &[
                storage_entry(0, false),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
                uniform_entry(5),
            ],
        );
        let attn_batch = make_layout(
            device,
            "mimo2-attn-batch-bgl",
            &[
                storage_entry(0, false),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                uniform_entry(6),
            ],
        );
        let raw = make_layout(
            device,
            "mimo2-raw-bgl",
            &[
                storage_entry(0, false),
                storage_entry(1, true),
                uniform_entry(2),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        );
        let gemv_layout = pipeline_layout(device, "mimo2-gemv-pl", &gemv);
        let silu_layout = pipeline_layout(device, "mimo2-silu-pl", &silu);
        let rope_layout = pipeline_layout(device, "mimo2-rope-pl", &rope);
        let attn_layout = pipeline_layout(device, "mimo2-attn-pl", &attn);
        let combine_layout = pipeline_layout(device, "mimo2-combine-pl", &combine);
        let scale_layout = pipeline_layout(device, "mimo2-scale-pl", &scale);
        let route_layout = pipeline_layout(device, "mimo2-route-pl", &route);
        let raw_layout = pipeline_layout(device, "mimo2-raw-pl", &raw);
        let embed_batch_layout = pipeline_layout(device, "mimo2-embed-batch-pl", &embed_batch);
        let rope_batch_layout = pipeline_layout(device, "mimo2-rope-batch-pl", &rope_batch);
        let attn_batch_layout = pipeline_layout(device, "mimo2-attn-batch-pl", &attn_batch);
        Self {
            gemv,
            silu,
            rope,
            attn,
            combine,
            scale,
            route,
            raw,
            embed_batch,
            rope_batch,
            attn_batch,
            gemv_layout,
            silu_layout,
            rope_layout,
            attn_layout,
            combine_layout,
            scale_layout,
            route_layout,
            raw_layout,
            embed_batch_layout,
            rope_batch_layout,
            attn_batch_layout,
        }
    }
}

fn expert_shader_source(kind: &str) -> String {
    let kernels = include_str!("../shaders/mimo2_experts4.wgsl").replace("KIND", kind);
    format!("{QUANT_SEGMENTS_WGSL}{kernels}")
}

fn build_pipelines(device: &wgpu::Device, layouts: &Mimo2Layouts) -> Mimo2Pipelines {
    Mimo2Pipelines {
        gemv_f32: make_pipeline(
            device,
            &layouts.gemv_layout,
            "mimo2-gemv-f32",
            include_str!("../shaders/mimo2_gemv_f32.wgsl"),
            "main",
        ),
        gemv_q8: make_pipeline(
            device,
            &layouts.gemv_layout,
            "mimo2-gemv-q8",
            include_str!("../shaders/mimo2_gemv_q8.wgsl"),
            "main",
        ),
        gemm_q8: Groups::ALL.map(|groups| {
            let source = with_products(
                &[("matrix", "q8_0", "vector")],
                groups,
                include_str!("../shaders/gemm_q8_0.wgsl"),
            );
            make_pipeline(
                device,
                &layouts.gemv_layout,
                "mimo2-gemm-q8",
                &source,
                "main",
            )
        }),
        gemv4_q8: GEMV4_LANES.map(|lanes| {
            make_pipeline(
                device,
                &layouts.gemv_layout,
                "mimo2-gemv4-q8",
                &format!(
                    "{QUANT_SEGMENTS_WGSL}{}",
                    include_str!("../shaders/mimo2_gemv4_q8.wgsl")
                        .replace("LANES", &lanes.to_string())
                ),
                "main",
            )
        }),
        embed_f32: make_pipeline(
            device,
            &layouts.gemv_layout,
            "mimo2-embed-f32",
            include_str!("../shaders/mimo2_embed_f32.wgsl"),
            "main",
        ),
        embed_q8: make_pipeline(
            device,
            &layouts.gemv_layout,
            "mimo2-embed-q8",
            include_str!("../shaders/mimo2_embed_q8.wgsl"),
            "main",
        ),
        rmsnorm: make_pipeline(
            device,
            &layouts.gemv_layout,
            "mimo2-rmsnorm",
            include_str!("../shaders/rmsnorm.wgsl"),
            "main",
        ),
        silu_mul: make_pipeline(
            device,
            &layouts.silu_layout,
            "mimo2-silu-mul",
            include_str!("../shaders/silu_mul.wgsl"),
            "main",
        ),
        rope_fused: make_pipeline(
            device,
            &layouts.rope_layout,
            "mimo2-rope-fused",
            include_str!("../shaders/mimo2_rope_kv.wgsl"),
            "main",
        ),
        attn: make_pipeline(
            device,
            &layouts.attn_layout,
            "mimo2-attn",
            include_str!("../shaders/mimo2_attn.wgsl"),
            "main",
        ),
        combine: make_pipeline(
            device,
            &layouts.combine_layout,
            "mimo2-combine",
            include_str!("../shaders/mimo2_expert_combine.wgsl"),
            "main",
        ),
        scale_add: make_pipeline(
            device,
            &layouts.scale_layout,
            "mimo2-scale-add",
            include_str!("../shaders/mimo2_scale_add.wgsl"),
            "main",
        ),
        route_select: make_pipeline(
            device,
            &layouts.route_layout,
            "mimo2-route-select",
            include_str!("../shaders/mimo2_route.wgsl"),
            "main",
        ),
        embed_batch: make_pipeline(
            device,
            &layouts.embed_batch_layout,
            "mimo2-embed-batch",
            include_str!("../shaders/mimo2_embed_batch.wgsl"),
            "main",
        ),
        gemv_batch_f32: make_pipeline(
            device,
            &layouts.gemv_layout,
            "mimo2-gemv-batch-f32",
            include_str!("../shaders/mimo2_gemv_batch_f32.wgsl"),
            "main",
        ),
        gemv_batch_q8: make_pipeline(
            device,
            &layouts.gemv_layout,
            "mimo2-gemv-batch-q8",
            include_str!("../shaders/mimo2_gemv_batch_q8.wgsl"),
            "main",
        ),
        rope_batch: make_pipeline(
            device,
            &layouts.rope_batch_layout,
            "mimo2-rope-batch",
            include_str!("../shaders/mimo2_rope_kv_batch.wgsl"),
            "main",
        ),
        attn_batch: make_pipeline(
            device,
            &layouts.attn_batch_layout,
            "mimo2-attn-batch",
            include_str!("../shaders/mimo2_attn_batch.wgsl"),
            "main",
        ),
        silu_batch: make_pipeline(
            device,
            &layouts.silu_layout,
            "mimo2-silu-batch",
            include_str!("../shaders/mimo2_silu_batch.wgsl"),
            "main",
        ),
        combine_batch: make_pipeline(
            device,
            &layouts.combine_layout,
            "mimo2-combine-batch",
            include_str!("../shaders/mimo2_expert_combine_batch.wgsl"),
            "main",
        ),
        raw_gate_up_q3k: make_pipeline(
            device,
            &layouts.raw_layout,
            "mimo2-raw-gate-up-q3k",
            &expert_shader_source("q3k"),
            "gate_up",
        ),
        raw_down: ["q3k", "q4k", "q5k"].map(|kind| {
            make_pipeline(
                device,
                &layouts.raw_layout,
                &format!("mimo2-raw-down-{kind}"),
                &expert_shader_source(kind),
                "down",
            )
        }),
    }
}

// ---------------------------------------------------------------------------
// Weight metadata / upload
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GemvKind {
    F32,
    /// Q8_0 matrices of any shape, one row per workgroup.
    Q8,
    /// Q8_0 matrices whose rows and columns suit the four-row kernel.
    Q8Rows4,
}

/// Smaller matrices do not fill the GPU with the workgroups of `gpu_gemm.rs`.
const GEMM_MIN_ROWS: u32 = 256;

/// Workgroup widths of the four-row Q8_0 kernel.
const GEMV4_LANES: [u32; 3] = [32, 64, 128];
/// Invocations needed to keep the GPU busy: projections with few rows use wider
/// workgroups so their rows finish sooner.
const GEMV4_FILL: u32 = 65_536;

fn gemv4_width(rows: u32) -> usize {
    GEMV4_LANES
        .iter()
        .position(|lanes| rows / 4 * lanes >= GEMV4_FILL)
        .unwrap_or(GEMV4_LANES.len() - 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawDownKind {
    Q3K,
    Q4K,
    Q5K,
}

impl RawDownKind {
    const ALL: [Self; 3] = [Self::Q3K, Self::Q4K, Self::Q5K];

    fn from_ggml(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::Q3_K => Some(Self::Q3K),
            GgmlType::Q4_K => Some(Self::Q4K),
            GgmlType::Q5_K => Some(Self::Q5K),
            _ => None,
        }
    }
    fn row_words(self, cols: usize) -> u32 {
        let (bs, ts) = match self {
            Self::Q3K => (256usize, 110usize),
            Self::Q4K => (256usize, 144usize),
            Self::Q5K => (256usize, 176usize),
        };
        let row_bytes = cols / bs * ts;
        ((row_bytes + 3) / 4) as u32
    }
}

#[allow(dead_code)]
struct GpuMatrix {
    buffer: WeightBuffer,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    byte_len: u64,
}

impl GpuMatrix {
    fn gemv_kind(&self) -> Result<GemvKind, EngineError> {
        match self.ty {
            GgmlType::F32 => Ok(GemvKind::F32),
            GgmlType::Q8_0 if self.rows % 4 == 0 && self.cols % 64 == 0 => Ok(GemvKind::Q8Rows4),
            GgmlType::Q8_0 => Ok(GemvKind::Q8),
            other => Err(gpu_err(format!(
                "matrix type {:?} is not supported by the mimo2 GPU backend (supported: F32, Q8_0)",
                other
            ))),
        }
    }
}

fn upload_matrix(
    device: &Arc<wgpu::Device>,
    queue: &wgpu::Queue,
    gguf: &GgufFile,
    name: &str,
) -> Result<GpuMatrix, EngineError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let ty = info.ty;
    if !matches!(ty, GgmlType::F32 | GgmlType::Q8_0) {
        return Err(gpu_err(format!(
            "tensor '{name}' uses {:?}; mimo2 GPU dense matrices support F32 and raw Q8_0",
            ty
        )));
    }
    let cols = *info.dims.first().unwrap_or(&0) as usize;
    let rows = if info.dims.len() >= 2 {
        info.dims[1] as usize
    } else {
        1
    };
    if ty == GgmlType::Q8_0 && cols % 32 != 0 {
        return Err(gpu_err(format!(
            "tensor '{name}' has {cols} columns, not a multiple of the Q8_0 block size 32"
        )));
    }
    let bytes = gguf.tensor_bytes(name)?;
    let padded = align_up_u64(bytes.len() as u64, 4).max(4);
    let limits = device.limits();
    check_storage_size(
        name,
        padded,
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size as u64,
    )
    .map_err(gpu_err)?;
    let buffer = WeightBuffer::new(device, name, padded);
    write_bytes(queue, &buffer, 0, bytes);
    Ok(GpuMatrix {
        buffer,
        ty,
        rows,
        cols,
        byte_len: bytes.len() as u64,
    })
}

fn tensor_bytes_for(gguf: &GgufFile, name: &str) -> Result<u64, EngineError> {
    gguf.tensor(name)
        .map(|t| t.byte_len as u64)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))
}

struct AuxLayout {
    attn_norm: Vec<u32>,
    ffn_norm: Vec<u32>,
    output_norm: u32,
    sinks: Vec<Option<u32>>,
    inv_full: u32,
    inv_swa: u32,
    values: Vec<f32>,
    bias_off: Vec<Option<u32>>,
    bytes: u64,
}

fn build_aux(gguf: &GgufFile, cfg: &Mimo2Config, layers: usize) -> Result<AuxLayout, EngineError> {
    let mut values: Vec<f32> = Vec::new();
    let mut push = |vals: &[f32]| -> u32 {
        let off = values.len() as u32;
        values.extend_from_slice(vals);
        off
    };
    let read = |name: &str, expect: usize| -> Result<Vec<f32>, EngineError> {
        let vals = gguf.tensor_f32(name)?;
        if vals.len() != expect {
            return Err(gpu_err(format!(
                "tensor '{name}' has {} values, expected {expect}",
                vals.len()
            )));
        }
        Ok(vals)
    };
    let hidden = cfg.n_embd;
    let mut attn_norm = Vec::with_capacity(layers);
    let mut ffn_norm = Vec::with_capacity(layers);
    let mut sinks = Vec::with_capacity(layers);
    let mut bias_off = Vec::with_capacity(layers);
    for layer in 0..layers {
        let p = format!("blk.{layer}.");
        attn_norm.push(push(&read(&format!("{p}attn_norm.weight"), hidden)?));
        ffn_norm.push(push(&read(&format!("{p}ffn_norm.weight"), hidden)?));
        if cfg.is_swa(layer) {
            sinks.push(Some(push(&read(
                &format!("{p}attn_sinks.weight"),
                cfg.n_head,
            )?)));
        } else {
            sinks.push(None);
        }
        if cfg.is_moe(layer) {
            let b = read(&format!("{p}exp_probs_b.bias"), cfg.n_expert)?;
            let off = push(&b);
            bias_off.push(Some(off));
        } else {
            bias_off.push(None);
        }
    }
    let output_norm = push(&read("output_norm.weight", hidden)?);
    let inv_full = push(&rope_inv_freq(cfg.rope_theta, cfg.rope_dim));
    let inv_swa = push(&rope_inv_freq(cfg.rope_theta_swa, cfg.rope_dim));
    let bytes = values.len() as u64 * 4;
    Ok(AuxLayout {
        attn_norm,
        ffn_norm,
        output_norm,
        sinks,
        inv_full,
        inv_swa,
        values,
        bias_off,
        bytes,
    })
}

// ---------------------------------------------------------------------------
// Expert metadata, slot layout, cache
// ---------------------------------------------------------------------------

#[derive(Clone)]
#[allow(dead_code)]
struct ExpertLayerMeta {
    gate_name: String,
    up_name: String,
    down_name: String,
    gate_ty: GgmlType,
    down_ty: GgmlType,
    gate_rows: usize,
    down_rows: usize,
    gate_row_bytes: usize,
    down_row_bytes: usize,
    gate_row_words: u32,
    down_row_words: u32,
    gate_mat_words: u32,
    gate_per_expert_bytes: u64,
    up_per_expert_bytes: u64,
    down_per_expert_bytes: u64,
}

enum ExpertBackend {
    Raw { down_kind: RawDownKind },
    F32(F32ExpertGpu),
}

struct F32ExpertGpu {
    gate_ops: Vec<GemvOp>,
    up_ops: Vec<GemvOp>,
    down_ops: Vec<GemvOp>,
    _weights: Vec<WeightBuffer>,
}

struct SharedLayer {
    // static geometry/offsets
    is_swa: bool,
    is_moe: bool,
    kv_heads: usize,
    q_rows: usize,
    k_rows: usize,
    inv_off: u32,
    sink_off: Option<u32>,
    /// Halves of a key; the value of the same position follows.
    k_row: u32,
    /// Halves of a key and a value.
    kv_row: u32,
    kv_span: u32,
    // weight matrices (kept alive alongside their bind groups)
    _qkv_mat: GpuMatrix,
    _attn_out_mat: GpuMatrix,
    _dense_mats: Option<[GpuMatrix; 3]>,
    _router_mat: Option<GpuMatrix>,
    expert_meta: Option<ExpertLayerMeta>,
    expert_backend: Option<ExpertBackend>,
    // static bind groups / param buffers
    norm1: NormOp,
    norm2: NormOp,
    qkv: GemvOp,
    attn_out: GemvOp,
    dense: Option<DenseOps>,
    router: Option<GemvOp>,
    route: Option<RouteOp>,
}

struct NormOp {
    #[allow(dead_code)]
    param: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct SiluOp {
    #[allow(dead_code)]
    param: wgpu::Buffer,
    bg: wgpu::BindGroup,
    n: u32,
}

struct DenseOps {
    gate: GemvOp,
    up: GemvOp,
    silu: SiluOp,
    down: GemvOp,
}

struct GemvOp {
    kind: GemvKind,
    #[allow(dead_code)]
    param: wgpu::Buffer,
    bg: wgpu::BindGroup,
    rows: u32,
}

struct RouteOp {
    #[allow(dead_code)]
    param: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct EmbedOp {
    kind: GemvKind,
    param: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct RawBindOp {
    #[allow(dead_code)]
    param: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

/// Gate/up and down projections of a set of experts in one weight buffer.
struct ExpertBinds {
    gate_up: RawBindOp,
    /// One entry per [`RawDownKind`] the model uses.
    down: [Option<RawBindOp>; RawDownKind::ALL.len()],
}

/// Buffers an [`ExpertBinds`] works on.
struct ExpertBuffers<'a> {
    act: &'a wgpu::Buffer,
    /// Slot of each (token, expert) pair, see `mimo2_experts4.wgsl`.
    route: &'a wgpu::Buffer,
    weights: &'a wgpu::Buffer,
    moe_act: &'a wgpu::Buffer,
    moe_tmp: &'a wgpu::Buffer,
}

impl ExpertBinds {
    fn new(
        device: &wgpu::Device,
        layouts: &Mimo2Layouts,
        label: &str,
        buffers: ExpertBuffers<'_>,
        gate_up: ExpertParams,
        cfg: &Mimo2Config,
        down_kinds: &[RawDownKind],
    ) -> Self {
        let make = |params: ExpertParams| {
            let param = make_uniform(device, label, bytemuck::bytes_of(&params));
            let bg = bind_group(
                device,
                &layouts.raw,
                label,
                &[
                    bind_buf(0, buffers.act),
                    bind_buf(1, buffers.route),
                    bind_buf(2, &param),
                    bind_buf(3, buffers.weights),
                    bind_buf(4, buffers.moe_act),
                    bind_buf(5, buffers.moe_tmp),
                ],
            );
            RawBindOp { param, bg }
        };
        let down = RawDownKind::ALL.map(|kind| {
            down_kinds.contains(&kind).then(|| {
                make(ExpertParams {
                    rows: cfg.n_embd as u32,
                    cols: cfg.n_ff_expert as u32,
                    in_off: 0,
                    mat_off_words: 2 * gate_up.rows * gate_up.row_words,
                    row_words: kind.row_words(cfg.n_ff_expert),
                    ..gate_up
                })
            })
        });
        Self {
            gate_up: make(gate_up),
            down,
        }
    }

    /// Encode both projections for `pairs` (token, expert) pairs.
    fn encode<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        pipelines: &'a Mimo2Pipelines,
        cfg: &Mimo2Config,
        down_kind: RawDownKind,
        pairs: u32,
    ) -> Result<(), EngineError> {
        let down = self.down[down_kind as usize]
            .as_ref()
            .ok_or_else(|| gpu_err("raw down op missing for expert type"))?;
        pass.set_pipeline(&pipelines.raw_gate_up_q3k);
        pass.set_bind_group(0, &self.gate_up.bg, &[]);
        pass.dispatch_workgroups((cfg.n_ff_expert / 4) as u32, 1, pairs);
        pass.set_pipeline(&pipelines.raw_down[down_kind as usize]);
        pass.set_bind_group(0, &down.bg, &[]);
        pass.dispatch_workgroups((cfg.n_embd / 4) as u32, 1, pairs);
        Ok(())
    }
}

struct RawOps {
    /// Experts copied to `active` for this layer.
    experts: ExpertBinds,
    combine: RawBindOp,
    /// Cached experts, evaluated in place: one set of bindings per shard.
    shard_experts: Vec<ExpertBinds>,
    /// Per shard `n_expert_used` slots followed by as many output indices.
    shard_routes: wgpu::Buffer,
    shards: Vec<wgpu::Buffer>,
    shard_slots: Vec<u32>,
    active: wgpu::Buffer,
    slot_bytes: u64,
    slot_words: u32,
    active_slots: u32,
}

struct ScaleAddOp {
    #[allow(dead_code)]
    param: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct RawSlotLayout {
    slot_words: u32,
    slot_bytes: u64,
    gate_row_words: u32,
    raw_layer_count: usize,
    moe_layer_count: usize,
    total_keys: u32,
}

fn raw_slot_layout(
    gguf: &GgufFile,
    cfg: &Mimo2Config,
    layers: usize,
) -> Result<Option<RawSlotLayout>, EngineError> {
    let mut raw_layers = 0usize;
    let mut moe_layers = 0usize;
    let mut gate_row_words = 0u32;
    let mut max_down_words = 0u32;
    let hidden = cfg.n_embd;
    let ff = cfg.n_ff_expert;
    for layer in 0..layers.min(cfg.text_layers) {
        if !cfg.is_moe(layer) {
            continue;
        }
        moe_layers += 1;
        let p = format!("blk.{layer}.");
        let gate = gguf
            .tensor(&format!("{p}ffn_gate_exps.weight"))
            .ok_or_else(|| EngineError::MissingTensor(format!("{p}ffn_gate_exps.weight")))?;
        let up = gguf
            .tensor(&format!("{p}ffn_up_exps.weight"))
            .ok_or_else(|| EngineError::MissingTensor(format!("{p}ffn_up_exps.weight")))?;
        let down = gguf
            .tensor(&format!("{p}ffn_down_exps.weight"))
            .ok_or_else(|| EngineError::MissingTensor(format!("{p}ffn_down_exps.weight")))?;
        if gate.ty == GgmlType::F32 && up.ty == GgmlType::F32 && down.ty == GgmlType::F32 {
            continue;
        }
        if gate.ty != GgmlType::Q3_K || up.ty != GgmlType::Q3_K {
            return Err(gpu_err(format!(
                "blk.{layer} raw expert gate/up type {:?} is not supported by the mimo2 GPU backend (supported: Q3_K gate/up with Q3_K/Q4_K/Q5_K down, or F32 experts)",
                gate.ty
            )));
        }
        let down_kind = RawDownKind::from_ggml(down.ty).ok_or_else(|| {
            gpu_err(format!(
                "blk.{layer} raw expert down type {:?} is not supported by the mimo2 GPU backend (supported: Q3_K, Q4_K, Q5_K)",
                down.ty
            ))
        })?;
        let _ = ff;
        let gw = RawDownKind::Q3K.row_words(hidden);
        let dw = down_kind.row_words(ff);
        gate_row_words = gw;
        max_down_words = max_down_words.max((hidden as u32).saturating_mul(dw));
        raw_layers += 1;
    }
    if raw_layers == 0 {
        return Ok(None);
    }
    let gate_mat_words = (ff as u32).saturating_mul(gate_row_words);
    let slot_words = gate_mat_words
        .saturating_mul(2)
        .saturating_add(max_down_words);
    let slot_bytes = align_up_u64(slot_words as u64 * 4, 256);
    Ok(Some(RawSlotLayout {
        slot_words,
        slot_bytes,
        gate_row_words,
        raw_layer_count: raw_layers,
        moe_layer_count: moe_layers,
        total_keys: (raw_layers as u32).saturating_mul(cfg.n_expert as u32),
    }))
}

struct ExpertCache {
    slots: Vec<Option<u32>>,
    key_map: HashMap<u32, u32>,
    last_used: Vec<u64>,
    clock: u64,
    shard_slots: Vec<u32>,
    shard_offsets: Vec<u32>,
    slot_bytes: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    uploads: u64,
    uploaded_bytes: u64,
}

impl ExpertCache {
    fn new(shard_slots: Vec<u32>, slot_bytes: u64) -> Self {
        let mut shard_offsets = Vec::with_capacity(shard_slots.len());
        let mut acc = 0u32;
        for &s in &shard_slots {
            shard_offsets.push(acc);
            acc = acc.saturating_add(s);
        }
        let total = acc as usize;
        Self {
            slots: vec![None; total],
            key_map: HashMap::new(),
            last_used: vec![0; total],
            clock: 1,
            shard_slots,
            shard_offsets,
            slot_bytes,
            hits: 0,
            misses: 0,
            evictions: 0,
            uploads: 0,
            uploaded_bytes: 0,
        }
    }

    fn total_slots(&self) -> u32 {
        self.slots.len() as u32
    }

    fn location(&self, global: u32) -> (u32, u32) {
        let mut shard = 0usize;
        for (i, &off) in self.shard_offsets.iter().enumerate() {
            if global >= off {
                shard = i;
            } else {
                break;
            }
        }
        (shard as u32, global - self.shard_offsets[shard])
    }

    /// Read-only lookup used before host staging; does not touch LRU state or
    /// publish a missing key.
    fn lookup_hit(&self, key: u32) -> Option<u32> {
        self.key_map.get(&key).copied()
    }

    /// Refresh the LRU stamp of an existing key and return its slot.
    fn touch_key(&mut self, key: u32) -> Option<u32> {
        let slot = *self.key_map.get(&key)?;
        self.last_used[slot as usize] = self.clock;
        self.clock = self.clock.wrapping_add(1);
        Some(slot)
    }

    /// Publish a miss after its host staging data is ready; returns the
    /// global slot (or the existing slot if a duplicate key was committed
    /// earlier in the same layer). Returns `None` when no cache slots exist.
    fn commit_miss(&mut self, key: u32) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        if let Some(&slot) = self.key_map.get(&key) {
            self.last_used[slot as usize] = self.clock;
            self.clock = self.clock.wrapping_add(1);
            return Some(slot);
        }
        let mut victim: Option<u32> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.is_none() {
                victim = Some(i as u32);
                break;
            }
        }
        if victim.is_none() {
            let mut best = 0u32;
            let mut best_t = u64::MAX;
            for (i, &t) in self.last_used.iter().enumerate() {
                if t < best_t {
                    best_t = t;
                    best = i as u32;
                }
            }
            if let Some(old_key) = self.slots[best as usize].take() {
                self.key_map.remove(&old_key);
                self.evictions += 1;
            }
            victim = Some(best);
        }
        let slot = victim?;
        self.slots[slot as usize] = Some(key);
        self.key_map.insert(key, slot);
        self.last_used[slot as usize] = self.clock;
        self.clock = self.clock.wrapping_add(1);
        Some(slot)
    }

    fn free_slots(&self) -> usize {
        self.slots.len() - self.key_map.len()
    }

    fn evict(&mut self, key: u32) {
        if let Some(slot) = self.key_map.remove(&key) {
            self.slots[slot as usize] = None;
            self.evictions += 1;
        }
    }

    fn stats(&self) -> Mimo2ExpertCacheStats {
        Mimo2ExpertCacheStats {
            slots: self.total_slots(),
            shards: self.shard_slots.len() as u32,
            slot_bytes: self.slot_bytes,
            resident: self.slots.iter().filter(|s| s.is_some()).count() as u32,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            uploads: self.uploads,
            uploaded_bytes: self.uploaded_bytes,
            ..Mimo2ExpertCacheStats::default()
        }
    }
}

struct GpuExecState {
    cache: ExpertCache,
    staging: Vec<u8>,
    readback: wgpu::Buffer,
    readback_elems: usize,
    /// Experts this pass evaluated on the CPU: `(layer, expert)`.
    cpu_experts: Vec<(usize, u32)>,
    /// Weighted CPU expert outputs, `[tokens, n_embd]`.
    cpu_out: Vec<f32>,
    eval_scratch: EvalScratch,
    long: OnDemand<LongChunk>,
}

/// Tokens per [`LongChunk`] worth a try when there is no memory for more.
const FEWEST_LONG_TOKENS: usize = 128;

/// Buffers for the prompt tokens of one pass over all layers.
struct LongChunk {
    tokens: usize,
    /// Residuals, `[tokens, n_embd]`.
    hidden: wgpu::Buffer,
    /// Runs the experts, on the CPU and the GPU at the same time.
    stream: ExpertStream,
    /// Router logits and expert inputs.
    readback: wgpu::Buffer,
}

impl LongChunk {
    fn new(
        shared: &Mimo2GpuShared,
        host: &HostExperts,
        tokens: usize,
    ) -> Result<Self, EngineError> {
        let row = tokens as u64 * 4;
        let hidden = shared.cfg.n_embd as u64 * row;
        let stream = ExpertStream::new(&shared.device, &shared.queue, host, tokens)?;
        let resize = Resize::begin(&shared.device, &shared.queue);
        let readback = shared.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mimo2-long-readback"),
            size: hidden + shared.cfg.n_expert as u64 * row,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            tokens,
            hidden: resize.allocate("mimo2-long-hidden", hidden, Placement::Vram)?,
            stream,
            readback,
        })
    }
}

/// Selected experts and expert input of one MoE layer.
struct RoutedInputs {
    ids: Vec<u32>,
    weights: Vec<f32>,
    /// Normalized FFN input, `[tokens, n_embd]`.
    x: Vec<f32>,
}

impl RoutedInputs {
    fn routes(&self, used: usize) -> Vec<RoutedExpert> {
        let picks = self.ids.iter().zip(&self.weights).enumerate();
        picks
            .map(|(index, (&expert, &weight))| RoutedExpert {
                token: (index / used) as u32,
                expert,
                weight,
            })
            .collect()
    }
}

pub(crate) struct Mimo2GpuShared {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    cfg: Mimo2Config,
    capacity: usize,
    layers: usize,
    gguf: Arc<GgufFile>,
    aux: wgpu::Buffer,
    #[allow(dead_code)]
    aux_layout: AuxLayout,
    act: wgpu::Buffer,
    act_layout: ActLayout,
    scores: wgpu::Buffer,
    #[allow(dead_code)]
    moe_act: wgpu::Buffer,
    #[allow(dead_code)]
    moe_tmp: wgpu::Buffer,
    #[allow(dead_code)]
    expert_w: wgpu::Buffer,
    #[allow(dead_code)]
    route: wgpu::Buffer,
    route_ids: wgpu::Buffer,
    layouts: Mimo2Layouts,
    pipelines: Mimo2Pipelines,
    layers_data: Vec<SharedLayer>,
    embed: EmbedOp,
    output_norm: Option<NormOp>,
    head: Option<GemvOp>,
    raw: Option<RawOps>,
    scale_add_ops: Vec<ScaleAddOp>,
    f32_expert_silu: Option<SiluOp>,
    exec: std::sync::Mutex<GpuExecState>,
    /// Host tier evaluating VRAM misses on the CPU (`None`: stage them).
    host: Option<HostExperts>,
    /// Bridges the CPU phases of host-tier passes.
    awake: Option<GpuKeepAwake>,
    prefill_chunk: usize,
    batch: Option<BatchOps>,
    #[allow(dead_code)]
    dense_weight_bytes: u64,
    #[allow(dead_code)]
    budget_mib: u64,
    prefetch: bool,
    summary_base: Mimo2GpuSummary,
}

impl Mimo2GpuShared {
    #[allow(clippy::too_many_arguments)]
    fn new(
        gguf: Arc<GgufFile>,
        cfg: Mimo2Config,
        capacity: usize,
        slots: usize,
        layers: usize,
        budget_mib: u64,
        expert_cache_mib: Option<u64>,
        prefetch: bool,
        cpu_kv_bytes: usize,
        max_cache_slots: Option<u32>,
        shard_slot_limit: Option<u32>,
        host_expert_cache_mib: Option<u64>,
        prefill_chunk: usize,
        low_memory: bool,
    ) -> Result<Arc<Self>, EngineError> {
        validate_runner_config(&cfg)?;
        if cfg.n_expert_used > 256 {
            return Err(gpu_err(format!(
                "GPU router supports at most 256 selected experts; config uses {}",
                cfg.n_expert_used
            )));
        }
        let explicit_host_cache = host_expert_cache_mib.is_some();
        let host_cache_mib =
            host_expert_cache_mib.unwrap_or_else(|| default_host_expert_budget_mib(low_memory));
        if host_cache_mib > MAX_HOST_EXPERT_CACHE_MIB {
            return Err(gpu_err(format!(
                "host expert cache budget {host_cache_mib} MiB exceeds the supported maximum {MAX_HOST_EXPERT_CACHE_MIB} MiB"
            )));
        }
        if prefill_chunk == 0 || prefill_chunk > MAX_MIMO2_PREFILL_CHUNK {
            return Err(gpu_err(format!(
                "prefill chunk {prefill_chunk} is outside 1..={MAX_MIMO2_PREFILL_CHUNK}"
            )));
        }
        if capacity == 0 {
            return Err(gpu_err("context capacity must be positive"));
        }
        if layers == 0 || layers > cfg.text_layers {
            return Err(gpu_err(format!(
                "GPU layer count {layers} is outside 1..={}",
                cfg.text_layers
            )));
        }
        let slots = slots.max(1);
        let budget_bytes = budget_bytes_from_mib(budget_mib)?;
        let allowed = budget_bytes
            .saturating_mul(100)
            .checked_div(100 + VRAM_HEADROOM_PERCENT)
            .unwrap_or(0);

        #[cfg(not(test))]
        let (adapter_info, device, queue) = crate::gpu::create_gpu_device().map_err(gpu_err)?;
        #[cfg(test)]
        let (adapter_info, device, queue) = crate::gpu::test_shared_device().map_err(gpu_err)?;
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 6 {
            return Err(gpu_err(format!(
                "raw expert kernels need 6 storage buffers per shader stage; device supports {}",
                limits.max_storage_buffers_per_shader_stage
            )));
        }
        let adapter_label = format!(
            "{} ({}, {})",
            adapter_info.name, adapter_info.backend, adapter_info.device_type
        );

        let layouts = Mimo2Layouts::new(&device);
        let pipelines = build_pipelines(&device, &layouts);

        let aux_layout = build_aux(&gguf, &cfg, layers)?;
        if aux_layout.values.len() as u64 != aux_float_count(&cfg, layers)? {
            return Err(gpu_err("aux layout float count mismatch"));
        }
        let aux = make_storage(
            &device,
            "mimo2-aux",
            aux_layout.bytes,
            wgpu::BufferUsages::empty(),
        )?;
        write_bytes(&queue, &aux, 0, bytemuck::cast_slice(&aux_layout.values));

        let act_layout = ActLayout::new(&cfg)?;
        let act_bytes = act_layout.total_floats as u64 * 4;
        let act = make_storage(
            &device,
            "mimo2-act",
            act_bytes,
            wgpu::BufferUsages::COPY_SRC,
        )?;

        let scores_elems = cfg
            .n_head
            .checked_mul(capacity)
            .ok_or_else(|| gpu_err("attention score scratch overflow"))?;
        let scores = make_storage(
            &device,
            "mimo2-scores",
            scores_elems as u64 * 4,
            wgpu::BufferUsages::empty(),
        )?;
        let topk = cfg.n_expert_used.max(1);
        let moe_act = make_storage(
            &device,
            "mimo2-moe-act",
            (topk * cfg.n_ff_expert) as u64 * 4,
            wgpu::BufferUsages::empty(),
        )?;
        let moe_tmp = make_storage(
            &device,
            "mimo2-moe-tmp",
            (topk * cfg.n_embd) as u64 * 4,
            wgpu::BufferUsages::empty(),
        )?;
        let expert_w = make_storage(
            &device,
            "mimo2-expert-w",
            (topk.max(4)) as u64 * 4,
            wgpu::BufferUsages::COPY_DST,
        )?;
        let route = make_storage(
            &device,
            "mimo2-route",
            (topk.max(4)) as u64 * 4,
            wgpu::BufferUsages::COPY_DST,
        )?;
        let route_slots: Vec<u32> = (0..topk as u32).collect();
        write_bytes(&queue, &route, 0, bytemuck::cast_slice(&route_slots));
        let route_ids = make_storage(
            &device,
            "mimo2-route-ids",
            (topk.max(4)) as u64 * 4,
            wgpu::BufferUsages::COPY_SRC,
        )?;

        if cfg.head_dim % 2 != 0 || cfg.v_head_dim % 2 != 0 {
            return Err(gpu_err(format!(
                "head sizes {}/{} must be even",
                cfg.head_dim, cfg.v_head_dim
            )));
        }
        let kv_bytes_gpu_slot = mimo2_gpu_kv_layers_bytes(&cfg, capacity, 0, layers);
        let kv_bytes_gpu_layer = (0..layers)
            .map(|layer| mimo2_gpu_kv_layer_bytes(&cfg, layer, capacity))
            .max()
            .unwrap_or(0);
        let kv_bytes_gpu = usize::try_from(kv_bytes_gpu_slot)
            .map_err(|_| gpu_err("mimo2 GPU KV cache size overflow"))?;
        let max_buffer = limits.max_buffer_size;
        let max_binding = limits.max_storage_buffer_binding_size as u64;
        if kv_bytes_gpu_layer > max_buffer || kv_bytes_gpu_layer > max_binding {
            return Err(gpu_err(format!(
                "mimo2 GPU KV cache needs {} MiB per layer for context {}, above device buffer limit {} MiB; lower --ctx-size",
                kv_bytes_gpu_layer / MIB,
                capacity,
                (max_buffer.min(max_binding)) / MIB
            )));
        }
        let kv_bytes_gpu_total_u64 = kv_bytes_gpu_slot
            .checked_mul(slots as u64)
            .ok_or_else(|| gpu_err("mimo2 GPU KV cache slot total overflow"))?;
        let kv_bytes_gpu_total = usize::try_from(kv_bytes_gpu_total_u64)
            .map_err(|_| gpu_err("mimo2 GPU KV cache slot total overflow"))?;

        // Expert slot layout / cache budget.
        let raw_layout = raw_slot_layout(&gguf, &cfg, layers)?;
        let slot_bytes = raw_layout.as_ref().map(|l| l.slot_bytes).unwrap_or(0);
        let topk_u = topk as u32;
        // Batched prefill only supports raw-expert MoE layers (F32-expert
        // fixtures use the sequential fallback), and every batch scratch
        // buffer must fit the adapter's storage buffer/binding limits.
        let all_moe_raw = raw_layout
            .as_ref()
            .map(|l| l.raw_layer_count == l.moe_layer_count)
            .unwrap_or(false);
        let slot_limit = max_buffer.min(max_binding);
        let mut batch_enabled = all_moe_raw
            && prefill_chunk > 1
            && batch_scratch_fits_device(
                &cfg,
                capacity,
                layers,
                prefill_chunk,
                topk,
                max_buffer,
                max_binding,
            )?;
        let active_base_bytes = raw_layout
            .as_ref()
            .map(|l| l.slot_bytes.saturating_mul(topk_u as u64))
            .unwrap_or(0);
        let mut active_slots = if batch_enabled {
            topk_u.saturating_mul(2).max(topk_u)
        } else {
            topk_u
        };
        let mut active_bytes = raw_layout
            .as_ref()
            .map(|l| l.slot_bytes.saturating_mul(active_slots as u64))
            .unwrap_or(0);
        let mut batch_extra_bytes = if batch_enabled {
            batch_buffer_bytes(&cfg, capacity, layers, prefill_chunk, topk)?
        } else {
            0
        };
        if let Some(layout) = raw_layout.as_ref() {
            if layout.slot_bytes > slot_limit {
                return Err(gpu_err(format!(
                    "expert slot ({} bytes) exceeds device storage binding limit {} bytes; use --gpu-layers 0 or another adapter",
                    layout.slot_bytes, slot_limit
                )));
            }
            if active_bytes > slot_limit && batch_enabled {
                // Fall back to per-token prefill when the doubled batch wave
                // buffer does not fit the device storage binding limit.
                batch_enabled = false;
                active_slots = topk_u;
                active_bytes = active_base_bytes;
                batch_extra_bytes = 0;
            }
            if active_bytes > slot_limit {
                return Err(gpu_err(format!(
                    "active expert wave ({} bytes) exceeds device storage binding limit {} bytes; use --gpu-layers 0 or another adapter",
                    active_bytes, slot_limit
                )));
            }
        }

        // Estimate fixed VRAM (weights + KV + scratch + active wave).
        let mut dense_weight_bytes = 0u64;
        let mut f32_expert_bytes = 0u64;
        dense_weight_bytes += tensor_bytes_for(&gguf, "token_embd.weight")?;
        if layers == cfg.text_layers {
            dense_weight_bytes += tensor_bytes_for(&gguf, "output.weight")?;
        }
        for layer in 0..layers {
            let p = format!("blk.{layer}.");
            let mut layer_bytes = 0u64;
            for suffix in ["attn_qkv.weight", "attn_output.weight"] {
                layer_bytes += tensor_bytes_for(&gguf, &format!("{p}{suffix}"))?;
            }
            if cfg.is_moe(layer) {
                layer_bytes += tensor_bytes_for(&gguf, &format!("{p}ffn_gate_inp.weight"))?;
                let gate = gguf.tensor(&format!("{p}ffn_gate_exps.weight")).unwrap();
                let up = gguf.tensor(&format!("{p}ffn_up_exps.weight")).unwrap();
                let down = gguf.tensor(&format!("{p}ffn_down_exps.weight")).unwrap();
                if gate.ty == GgmlType::F32 && up.ty == GgmlType::F32 && down.ty == GgmlType::F32 {
                    f32_expert_bytes += gate.byte_len + up.byte_len + down.byte_len;
                }
            } else {
                for suffix in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                    layer_bytes += tensor_bytes_for(&gguf, &format!("{p}{suffix}"))?;
                }
            }
            dense_weight_bytes += layer_bytes;
        }
        let fixed_f32_expert = f32_expert_bytes;
        let base_fixed_other = align_up_u64(act_bytes, 256)
            + align_up_u64(scores_elems as u64 * 4, 256)
            + align_up_u64((topk * cfg.n_ff_expert) as u64 * 4, 256)
            + align_up_u64((topk * cfg.n_embd) as u64 * 4, 256)
            + align_up_u64(aux_layout.bytes, 256)
            + 2 * MIB;
        let mut fixed_other =
            base_fixed_other + align_up_u64(active_bytes, 256) + batch_extra_bytes;
        let mut fixed_total = dense_weight_bytes
            .saturating_add(fixed_f32_expert)
            .saturating_add(kv_bytes_gpu_total_u64)
            .saturating_add(fixed_other);
        if fixed_total > allowed && batch_enabled {
            // Fall back to per-token prefill if the batched scratch/active-wave
            // reservation alone pushes fixed allocations past the budget.
            let alt_other = base_fixed_other + align_up_u64(active_base_bytes, 256);
            let alt_total = dense_weight_bytes
                .saturating_add(fixed_f32_expert)
                .saturating_add(kv_bytes_gpu_total_u64)
                .saturating_add(alt_other);
            if alt_total <= allowed {
                batch_enabled = false;
                active_slots = topk_u;
                active_bytes = active_base_bytes;
                batch_extra_bytes = 0;
                fixed_other = alt_other;
                fixed_total = alt_total;
            }
        }
        let _ = batch_extra_bytes;
        if fixed_total > allowed {
            return Err(gpu_err(format!(
                "mimo2 GPU layers {layers}/{} x {slots} slot(s) need about {} MiB (weights {} MiB, KV {} MiB, scratch {} MiB) which exceeds the {} MiB VRAM budget after {:.0}% headroom; lower --ctx-size, lower --gpu-layers, lower --max-slots, or raise --vram-budget-mib",
                cfg.text_layers,
                fixed_total.div_ceil(MIB),
                (dense_weight_bytes + fixed_f32_expert).div_ceil(MIB),
                kv_bytes_gpu_total_u64.div_ceil(MIB),
                fixed_other.div_ceil(MIB),
                budget_mib,
                VRAM_HEADROOM_PERCENT
            )));
        }
        let effective_prefill_chunk = if batch_enabled { prefill_chunk } else { 1 };

        let total_keys = raw_layout.as_ref().map(|l| l.total_keys).unwrap_or(0);
        let topk_u32 = topk as u32;
        let mut planned_slots = match expert_cache_mib {
            Some(mib) => {
                let bytes = mib
                    .checked_mul(MIB)
                    .ok_or_else(|| gpu_err("expert cache budget overflow"))?;
                if mib > 0 && slot_bytes == 0 {
                    return Err(gpu_err(format!(
                        "--moe-expert-cache-mib {mib} requested but these GPU layers contain no raw-cached MoE experts"
                    )));
                }
                if mib > 0 && bytes > allowed.saturating_sub(fixed_total) {
                    return Err(gpu_err(format!(
                        "mimo2 VRAM budget {} MiB is too small for fixed allocations ({} MiB) plus requested expert cache ({} MiB) after headroom; reduce --moe-expert-cache-mib or raise --vram-budget-mib",
                        budget_mib,
                        fixed_total.div_ceil(MIB),
                        bytes.div_ceil(MIB)
                    )));
                }
                if slot_bytes == 0 {
                    0
                } else {
                    (bytes / slot_bytes).min(total_keys as u64) as u32
                }
            }
            None => {
                if slot_bytes == 0 || total_keys == 0 {
                    0
                } else {
                    let leftover = allowed.saturating_sub(fixed_total);
                    (leftover / slot_bytes).min(total_keys as u64) as u32
                }
            }
        };
        if let Some(cap) = max_cache_slots {
            planned_slots = planned_slots.min(cap);
        }
        if planned_slots > 0 && planned_slots < topk_u32 {
            if expert_cache_mib.is_some() {
                return Err(gpu_err(format!(
                    "mimo2 expert cache needs at least one top-k wave ({topk_u32} slots); the budget/cap allows only {planned_slots} slot(s)"
                )));
            }
            planned_slots = 0;
        }
        let actual_cache_bytes: u64 = planned_slots as u64 * slot_bytes;
        if let Some(mib) = expert_cache_mib {
            if mib > 0 && planned_slots == 0 {
                return Err(gpu_err(format!(
                    "--moe-expert-cache-mib {mib} MiB is smaller than one expert slot ({:.2} MiB)",
                    slot_bytes as f64 / MIB as f64
                )));
            }
        }
        if fixed_total.saturating_add(actual_cache_bytes) > allowed {
            return Err(gpu_err(format!(
                "mimo2 VRAM budget {} MiB is too small for fixed allocations ({} MiB) plus requested expert cache ({} MiB) after headroom; reduce --moe-expert-cache-mib or raise --vram-budget-mib",
                budget_mib,
                fixed_total.div_ceil(MIB),
                actual_cache_bytes.div_ceil(MIB)
            )));
        }
        let mut shard_cap = if slot_bytes > 0 {
            let limit = max_buffer.min(max_binding);
            (limit / slot_bytes).max(1) as u32
        } else {
            1
        };
        if let Some(limit) = shard_slot_limit {
            shard_cap = shard_cap.min(limit.max(1));
        }
        let mut shard_slots: Vec<u32> = Vec::new();
        let mut left = planned_slots;
        while left > 0 {
            let take = left.min(shard_cap);
            shard_slots.push(take);
            left -= take;
        }

        // Upload dense matrices and build layer structures.
        let embed_mat = upload_matrix(&device, &queue, &gguf, "token_embd.weight")?;
        let embed_kind = embed_mat.gemv_kind()?;
        let embed_param = make_uniform(
            &device,
            "mimo2-embed-param",
            bytemuck::bytes_of(&EmbedParams {
                token: 0,
                out_off: act_layout.h,
                hidden: cfg.n_embd as u32,
                _p0: 0,
            }),
        );
        let embed_bg = bind_group(
            &device,
            &layouts.gemv,
            "mimo2-embed-bg",
            &[
                bind_buf(0, &act),
                bind_buf(1, &embed_mat.buffer),
                bind_buf(2, &embed_param),
            ],
        );
        let embed = EmbedOp {
            kind: embed_kind,
            param: embed_param,
            bg: embed_bg,
        };

        // Raw expert ops are created after active buffer exists.
        let active_buf = if raw_layout.is_some() {
            make_storage(
                &device,
                "mimo2-active-experts",
                active_bytes,
                wgpu::BufferUsages::COPY_SRC,
            )?
        } else {
            make_storage(
                &device,
                "mimo2-active-dummy",
                256,
                wgpu::BufferUsages::COPY_SRC,
            )?
        };

        let batch_buffers: Option<BatchBuffers> = if batch_enabled {
            let layout = BatchActLayout::new(&cfg, prefill_chunk)?;
            let b_act = make_storage(
                &device,
                "mimo2-batch-act",
                layout.total_floats as u64 * 4,
                wgpu::BufferUsages::COPY_SRC,
            )?;
            let batch_scores_elems = prefill_chunk
                .checked_mul(cfg.n_head)
                .and_then(|v| v.checked_mul(capacity))
                .ok_or_else(|| gpu_err("batch attention score scratch overflow"))?;
            let b_scores = make_storage(
                &device,
                "mimo2-batch-scores",
                batch_scores_elems as u64 * 4,
                wgpu::BufferUsages::empty(),
            )?;
            let b_moe_act = make_storage(
                &device,
                "mimo2-batch-moe-act",
                (prefill_chunk * topk * cfg.n_ff_expert) as u64 * 4,
                wgpu::BufferUsages::empty(),
            )?;
            let b_moe_tmp = make_storage(
                &device,
                "mimo2-batch-moe-tmp",
                (prefill_chunk * topk * cfg.n_embd) as u64 * 4,
                wgpu::BufferUsages::empty(),
            )?;
            let b_tokens = make_storage(
                &device,
                "mimo2-batch-tokens",
                prefill_chunk as u64 * 4,
                wgpu::BufferUsages::empty(),
            )?;
            let b_route_ids = make_storage(
                &device,
                "mimo2-batch-route-ids",
                (prefill_chunk * topk) as u64 * 4,
                wgpu::BufferUsages::COPY_SRC,
            )?;
            let b_route_weights = make_storage(
                &device,
                "mimo2-batch-route-weights",
                (prefill_chunk * topk) as u64 * 4,
                wgpu::BufferUsages::empty(),
            )?;
            let b_route_slots = make_storage(
                &device,
                "mimo2-batch-route-slots",
                (prefill_chunk * topk) as u64 * 4,
                wgpu::BufferUsages::empty(),
            )?;
            let mut max_k_row = 0usize;
            let mut max_v_row = 0usize;
            for layer in 0..layers.min(cfg.text_layers) {
                let kvh = cfg.kv_heads(layer);
                max_k_row = max_k_row.max(kvh * cfg.head_dim);
                max_v_row = max_v_row.max(kvh * cfg.v_head_dim);
            }
            let b_bk_tmp = make_storage(
                &device,
                "mimo2-batch-k-tmp",
                (prefill_chunk * max_k_row) as u64 * 2,
                wgpu::BufferUsages::COPY_SRC,
            )?;
            let b_bv_tmp = make_storage(
                &device,
                "mimo2-batch-v-tmp",
                (prefill_chunk * max_v_row) as u64 * 2,
                wgpu::BufferUsages::COPY_SRC,
            )?;
            let b_embed_param = make_uniform(
                &device,
                "mimo2-batch-embed-param",
                bytemuck::bytes_of(&EmbedBatchParams {
                    n_tokens: prefill_chunk as u32,
                    hidden: cfg.n_embd as u32,
                    out_off: layout.h,
                    is_q8: u32::from(embed_kind != GemvKind::F32),
                }),
            );
            let b_embed_bg = bind_group(
                &device,
                &layouts.embed_batch,
                "mimo2-batch-embed-bg",
                &[
                    bind_buf(0, &b_act),
                    bind_buf(1, &embed_mat.buffer),
                    bind_buf(2, &b_tokens),
                    bind_buf(3, &b_embed_param),
                ],
            );
            Some(BatchBuffers {
                layout,
                act: b_act,
                scores: b_scores,
                moe_act: b_moe_act,
                moe_tmp: b_moe_tmp,
                tokens: b_tokens,
                route_ids: b_route_ids,
                route_weights: b_route_weights,
                route_slots: b_route_slots,
                bk_tmp: b_bk_tmp,
                bv_tmp: b_bv_tmp,
                embed_kind,
                embed_param: b_embed_param,
                embed_bg: b_embed_bg,
            })
        } else {
            None
        };

        let mut batch_layer_ops: Vec<BatchLayerOps> = Vec::with_capacity(layers);
        let mut layers_data: Vec<SharedLayer> = Vec::with_capacity(layers);
        let mut host_layers: Vec<Option<ExpertLayer>> = Vec::with_capacity(layers);
        let mut down_kinds: Vec<RawDownKind> = Vec::new();
        let mut any_f32_expert = false;
        let mut any_dense = false;
        for layer in 0..layers {
            let p = format!("blk.{layer}.");
            let is_swa = cfg.is_swa(layer);
            let is_moe = cfg.is_moe(layer);
            let kv_heads = cfg.kv_heads(layer);
            let (q_rows, k_rows, _v_rows) = cfg.qkv_layout(layer);
            let k_row = (cfg.kv_heads(layer) * cfg.head_dim) as u32;
            let v_row = (cfg.kv_heads(layer) * cfg.v_head_dim) as u32;
            let qkv_mat = upload_matrix(&device, &queue, &gguf, &format!("{p}attn_qkv.weight"))?;
            let attn_out_mat =
                upload_matrix(&device, &queue, &gguf, &format!("{p}attn_output.weight"))?;
            let qkv_rows = qkv_mat.rows as u32;
            let qkv_kind = qkv_mat.gemv_kind()?;
            let attn_kind = attn_out_mat.gemv_kind()?;

            let norm1_param = make_uniform(
                &device,
                "mimo2-norm1-param",
                bytemuck::bytes_of(&RmsNormParams {
                    n: cfg.n_embd as u32,
                    in_off: act_layout.h,
                    out_off: act_layout.normed,
                    weight_off: aux_layout.attn_norm[layer],
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                }),
            );
            let norm1_bg = bind_group(
                &device,
                &layouts.gemv,
                "mimo2-norm1-bg",
                &[
                    bind_buf(0, &act),
                    bind_buf(1, &aux),
                    bind_buf(2, &norm1_param),
                ],
            );
            let norm2_param = make_uniform(
                &device,
                "mimo2-norm2-param",
                bytemuck::bytes_of(&RmsNormParams {
                    n: cfg.n_embd as u32,
                    in_off: act_layout.h,
                    out_off: act_layout.normed,
                    weight_off: aux_layout.ffn_norm[layer],
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                }),
            );
            let norm2_bg = bind_group(
                &device,
                &layouts.gemv,
                "mimo2-norm2-bg",
                &[
                    bind_buf(0, &act),
                    bind_buf(1, &aux),
                    bind_buf(2, &norm2_param),
                ],
            );

            let qkv_param = make_uniform(
                &device,
                "mimo2-qkv-param",
                bytemuck::bytes_of(&GemvParams {
                    rows: qkv_rows,
                    cols: cfg.n_embd as u32,
                    in_off: act_layout.normed,
                    out_off: act_layout.qkv,
                    res_off: u32::MAX,
                    row_start: 0,
                    _p0: 0,
                    _p1: 0,
                }),
            );
            let qkv_bg = bind_group(
                &device,
                &layouts.gemv,
                "mimo2-qkv-bg",
                &[
                    bind_buf(0, &act),
                    bind_buf(1, &qkv_mat.buffer),
                    bind_buf(2, &qkv_param),
                ],
            );
            let attn_out_rows = attn_out_mat.rows as u32;
            let attn_out_param = make_uniform(
                &device,
                "mimo2-attn-out-param",
                bytemuck::bytes_of(&GemvParams {
                    rows: attn_out_rows,
                    cols: (cfg.n_head * cfg.v_head_dim) as u32,
                    in_off: act_layout.attn_out,
                    out_off: act_layout.h,
                    res_off: act_layout.h,
                    row_start: 0,
                    _p0: 0,
                    _p1: 0,
                }),
            );
            let attn_out_bg = bind_group(
                &device,
                &layouts.gemv,
                "mimo2-attn-out-bg",
                &[
                    bind_buf(0, &act),
                    bind_buf(1, &attn_out_mat.buffer),
                    bind_buf(2, &attn_out_param),
                ],
            );

            let mut dense_ops = None;
            let mut dense_mats = None;
            let mut router_op = None;
            let mut router_mat = None;
            let mut route_op = None;
            let mut expert_meta = None;
            let mut expert_backend = None;

            if is_moe {
                let router =
                    upload_matrix(&device, &queue, &gguf, &format!("{p}ffn_gate_inp.weight"))?;
                let router_kind = router.gemv_kind()?;
                let router_param = make_uniform(
                    &device,
                    "mimo2-router-param",
                    bytemuck::bytes_of(&GemvParams {
                        rows: cfg.n_expert as u32,
                        cols: cfg.n_embd as u32,
                        in_off: act_layout.normed,
                        out_off: act_layout.router,
                        res_off: u32::MAX,
                        row_start: 0,
                        _p0: 0,
                        _p1: 0,
                    }),
                );
                let router_bg = bind_group(
                    &device,
                    &layouts.gemv,
                    "mimo2-router-bg",
                    &[
                        bind_buf(0, &act),
                        bind_buf(1, &router.buffer),
                        bind_buf(2, &router_param),
                    ],
                );
                router_op = Some(GemvOp {
                    kind: router_kind,
                    param: router_param,
                    bg: router_bg,
                    rows: cfg.n_expert as u32,
                });
                router_mat = Some(router);
                let layer_bias_off = aux_layout.bias_off[layer].ok_or_else(|| {
                    gpu_err(format!("missing router bias offset for layer {layer}"))
                })?;
                let route_param = make_uniform(
                    &device,
                    "mimo2-route-param",
                    bytemuck::bytes_of(&RouteParams {
                        n_expert: cfg.n_expert as u32,
                        top_k: topk as u32,
                        bias_off: layer_bias_off,
                        router_off: act_layout.router,
                        n_tokens: 1,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    }),
                );
                let route_bg = bind_group(
                    &device,
                    &layouts.route,
                    "mimo2-route-bg",
                    &[
                        bind_buf(0, &act),
                        bind_buf(1, &aux),
                        bind_buf(2, &route_ids),
                        bind_buf(3, &expert_w),
                        bind_buf(4, &route_param),
                    ],
                );
                route_op = Some(RouteOp {
                    param: route_param,
                    bg: route_bg,
                });

                let gate_name = format!("{p}ffn_gate_exps.weight");
                let up_name = format!("{p}ffn_up_exps.weight");
                let down_name = format!("{p}ffn_down_exps.weight");
                let gate_info = gguf.tensor(&gate_name).unwrap();
                let up_info = gguf.tensor(&up_name).unwrap();
                let down_info = gguf.tensor(&down_name).unwrap();
                let gate_ty = gate_info.ty;
                let down_ty = down_info.ty;
                let gate_row_bytes = cfg.n_embd / gate_ty.block_size() * gate_ty.type_size();
                let down_row_bytes = cfg.n_ff_expert / down_ty.block_size() * down_ty.type_size();
                let is_f32_experts = gate_ty == GgmlType::F32
                    && up_info.ty == GgmlType::F32
                    && down_ty == GgmlType::F32;
                if is_f32_experts {
                    let gate_mat = upload_matrix(&device, &queue, &gguf, &gate_name)?;
                    let up_mat = upload_matrix(&device, &queue, &gguf, &up_name)?;
                    let down_mat = upload_matrix(&device, &queue, &gguf, &down_name)?;
                    any_f32_expert = true;
                    let make_f32_ops = |mat: &GpuMatrix,
                                        in_off: u32,
                                        out_off: u32,
                                        rows: usize,
                                        cols: usize,
                                        label: &str|
                     -> Result<Vec<GemvOp>, EngineError> {
                        let mut ops = Vec::with_capacity(topk);
                        for rank in 0..topk {
                            let param = make_uniform(
                                &device,
                                label,
                                bytemuck::bytes_of(&GemvParams {
                                    rows: rows as u32,
                                    cols: cols as u32,
                                    in_off,
                                    out_off,
                                    res_off: u32::MAX,
                                    row_start: 0,
                                    _p0: rank as u32,
                                    _p1: 0,
                                }),
                            );
                            let bg = bind_group(
                                &device,
                                &layouts.gemv,
                                label,
                                &[
                                    bind_buf(0, &act),
                                    bind_buf(1, &mat.buffer),
                                    bind_buf(2, &param),
                                ],
                            );
                            ops.push(GemvOp {
                                kind: GemvKind::F32,
                                param,
                                bg,
                                rows: rows as u32,
                            });
                        }
                        Ok(ops)
                    };
                    let gate_ops = make_f32_ops(
                        &gate_mat,
                        act_layout.normed,
                        act_layout.gate,
                        cfg.n_ff_expert,
                        cfg.n_embd,
                        "mimo2-f32-gate-bg",
                    )?;
                    let up_ops = make_f32_ops(
                        &up_mat,
                        act_layout.normed,
                        act_layout.up,
                        cfg.n_ff_expert,
                        cfg.n_embd,
                        "mimo2-f32-up-bg",
                    )?;
                    let down_ops = make_f32_ops(
                        &down_mat,
                        act_layout.act,
                        act_layout.tmp_down,
                        cfg.n_embd,
                        cfg.n_ff_expert,
                        "mimo2-f32-down-bg",
                    )?;
                    expert_backend = Some(ExpertBackend::F32(F32ExpertGpu {
                        gate_ops,
                        up_ops,
                        down_ops,
                        _weights: vec![gate_mat.buffer, up_mat.buffer, down_mat.buffer],
                    }));
                } else {
                    let down_kind = RawDownKind::from_ggml(down_ty).ok_or_else(|| {
                        gpu_err(format!(
                            "blk.{layer}: expert down type {:?} is not supported (Q3_K/Q4_K/Q5_K or F32 experts)",
                            down_ty
                        ))
                    })?;
                    if !down_kinds.contains(&down_kind) {
                        down_kinds.push(down_kind);
                    }
                    expert_backend = Some(ExpertBackend::Raw { down_kind });
                }
                let gate_row_words = ((gate_row_bytes + 3) / 4) as u32;
                let down_row_words = ((down_row_bytes + 3) / 4) as u32;
                expert_meta = Some(ExpertLayerMeta {
                    gate_name,
                    up_name,
                    down_name,
                    gate_ty,
                    down_ty,
                    gate_rows: cfg.n_ff_expert,
                    down_rows: cfg.n_embd,
                    gate_row_bytes,
                    down_row_bytes,
                    gate_row_words,
                    down_row_words,
                    gate_mat_words: (cfg.n_ff_expert as u32).saturating_mul(gate_row_words),
                    gate_per_expert_bytes: gate_info.byte_len / cfg.n_expert as u64,
                    up_per_expert_bytes: up_info.byte_len / cfg.n_expert as u64,
                    down_per_expert_bytes: down_info.byte_len / cfg.n_expert as u64,
                });
            } else {
                any_dense = true;
                let gate_mat =
                    upload_matrix(&device, &queue, &gguf, &format!("{p}ffn_gate.weight"))?;
                let up_mat = upload_matrix(&device, &queue, &gguf, &format!("{p}ffn_up.weight"))?;
                let down_mat =
                    upload_matrix(&device, &queue, &gguf, &format!("{p}ffn_down.weight"))?;
                let gate_kind = gate_mat.gemv_kind()?;
                let up_kind = up_mat.gemv_kind()?;
                let down_kind = down_mat.gemv_kind()?;
                let ff = cfg.n_ff_dense as u32;
                let gate_param = make_uniform(
                    &device,
                    "mimo2-dense-gate-param",
                    bytemuck::bytes_of(&GemvParams {
                        rows: ff,
                        cols: cfg.n_embd as u32,
                        in_off: act_layout.normed,
                        out_off: act_layout.gate,
                        res_off: u32::MAX,
                        row_start: 0,
                        _p0: 0,
                        _p1: 0,
                    }),
                );
                let gate_bg = bind_group(
                    &device,
                    &layouts.gemv,
                    "mimo2-dense-gate-bg",
                    &[
                        bind_buf(0, &act),
                        bind_buf(1, &gate_mat.buffer),
                        bind_buf(2, &gate_param),
                    ],
                );
                let up_param = make_uniform(
                    &device,
                    "mimo2-dense-up-param",
                    bytemuck::bytes_of(&GemvParams {
                        rows: ff,
                        cols: cfg.n_embd as u32,
                        in_off: act_layout.normed,
                        out_off: act_layout.up,
                        res_off: u32::MAX,
                        row_start: 0,
                        _p0: 0,
                        _p1: 0,
                    }),
                );
                let up_bg = bind_group(
                    &device,
                    &layouts.gemv,
                    "mimo2-dense-up-bg",
                    &[
                        bind_buf(0, &act),
                        bind_buf(1, &up_mat.buffer),
                        bind_buf(2, &up_param),
                    ],
                );
                let silu_param = make_uniform(
                    &device,
                    "mimo2-dense-silu-param",
                    bytemuck::bytes_of(&SiluParams {
                        n: ff,
                        a_off: act_layout.gate,
                        b_off: act_layout.up,
                        out_off: act_layout.act,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                    }),
                );
                let silu_bg = bind_group(
                    &device,
                    &layouts.silu,
                    "mimo2-dense-silu-bg",
                    &[bind_buf(0, &act), bind_buf(2, &silu_param)],
                );
                let down_param = make_uniform(
                    &device,
                    "mimo2-dense-down-param",
                    bytemuck::bytes_of(&GemvParams {
                        rows: cfg.n_embd as u32,
                        cols: ff,
                        in_off: act_layout.act,
                        out_off: act_layout.h,
                        res_off: act_layout.h,
                        row_start: 0,
                        _p0: 0,
                        _p1: 0,
                    }),
                );
                let down_bg = bind_group(
                    &device,
                    &layouts.gemv,
                    "mimo2-dense-down-bg",
                    &[
                        bind_buf(0, &act),
                        bind_buf(1, &down_mat.buffer),
                        bind_buf(2, &down_param),
                    ],
                );
                dense_ops = Some(DenseOps {
                    gate: GemvOp {
                        kind: gate_kind,
                        param: gate_param,
                        bg: gate_bg,
                        rows: ff,
                    },
                    up: GemvOp {
                        kind: up_kind,
                        param: up_param,
                        bg: up_bg,
                        rows: ff,
                    },
                    silu: SiluOp {
                        param: silu_param,
                        bg: silu_bg,
                        n: ff,
                    },
                    down: GemvOp {
                        kind: down_kind,
                        param: down_param,
                        bg: down_bg,
                        rows: cfg.n_embd as u32,
                    },
                });
                dense_mats = Some([gate_mat, up_mat, down_mat]);
            }

            let inv_off = if is_swa {
                aux_layout.inv_swa
            } else {
                aux_layout.inv_full
            };
            if let Some(bb) = batch_buffers.as_ref() {
                let hidden = cfg.n_embd as u32;
                let bmax = prefill_chunk as u32;
                let make_bgemv = |label: &str,
                                  kind: GemvKind,
                                  weight: &wgpu::Buffer,
                                  rows: u32,
                                  cols: u32,
                                  in_off: u32,
                                  out_off: u32,
                                  res_off: u32|
                 -> GemvOp {
                    let param = make_uniform(
                        &device,
                        label,
                        bytemuck::bytes_of(&GemvBatchParams {
                            rows,
                            cols,
                            in_off,
                            out_off,
                            res_off,
                            row_start: 0,
                            n_tokens: bmax,
                            out_step: rows,
                        }),
                    );
                    let bg = bind_group(
                        &device,
                        &layouts.gemv,
                        label,
                        &[
                            bind_buf(0, &bb.act),
                            bind_buf(1, weight),
                            bind_buf(2, &param),
                        ],
                    );
                    GemvOp {
                        kind,
                        param,
                        bg,
                        rows,
                    }
                };
                let make_bnorm = |label: &str, weight_off: u32| -> NormOp {
                    let param = make_uniform(
                        &device,
                        label,
                        bytemuck::bytes_of(&RmsNormParams {
                            n: hidden,
                            in_off: bb.layout.h,
                            out_off: bb.layout.normed,
                            weight_off,
                            eps: cfg.rms_eps,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        }),
                    );
                    let bg = bind_group(
                        &device,
                        &layouts.gemv,
                        label,
                        &[bind_buf(0, &bb.act), bind_buf(1, &aux), bind_buf(2, &param)],
                    );
                    NormOp { param, bg }
                };
                let b_norm1 = make_bnorm("mimo2-batch-norm1", aux_layout.attn_norm[layer]);
                let b_norm2 = make_bnorm("mimo2-batch-norm2", aux_layout.ffn_norm[layer]);
                let b_qkv = make_bgemv(
                    "mimo2-batch-qkv",
                    qkv_kind,
                    &qkv_mat.buffer,
                    qkv_rows,
                    hidden,
                    bb.layout.normed,
                    bb.layout.qkv,
                    u32::MAX,
                );
                let b_attn_out = make_bgemv(
                    "mimo2-batch-attn-out",
                    attn_kind,
                    &attn_out_mat.buffer,
                    attn_out_rows,
                    (cfg.n_head * cfg.v_head_dim) as u32,
                    bb.layout.attn_out,
                    bb.layout.h,
                    bb.layout.h,
                );
                let b_dense = if let Some(ops) = dense_ops.as_ref() {
                    let mats = dense_mats
                        .as_ref()
                        .ok_or_else(|| gpu_err("missing dense matrices for batch ops"))?;
                    let ff = cfg.n_ff_dense as u32;
                    let gate = make_bgemv(
                        "mimo2-batch-dense-gate",
                        ops.gate.kind,
                        &mats[0].buffer,
                        ff,
                        hidden,
                        bb.layout.normed,
                        bb.layout.gate,
                        u32::MAX,
                    );
                    let up = make_bgemv(
                        "mimo2-batch-dense-up",
                        ops.up.kind,
                        &mats[1].buffer,
                        ff,
                        hidden,
                        bb.layout.normed,
                        bb.layout.up,
                        u32::MAX,
                    );
                    let silu_param = make_uniform(
                        &device,
                        "mimo2-batch-dense-silu-param",
                        bytemuck::bytes_of(&SiluBatchParams {
                            n_tokens: bmax,
                            n: ff,
                            a_off: bb.layout.gate,
                            b_off: bb.layout.up,
                            out_off: bb.layout.act,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        }),
                    );
                    let silu_bg = bind_group(
                        &device,
                        &layouts.silu,
                        "mimo2-batch-dense-silu-bg",
                        &[bind_buf(0, &bb.act), bind_buf(2, &silu_param)],
                    );
                    Some(DenseOps {
                        gate,
                        up,
                        silu: SiluOp {
                            param: silu_param,
                            bg: silu_bg,
                            n: ff,
                        },
                        down: make_bgemv(
                            "mimo2-batch-dense-down",
                            ops.down.kind,
                            &mats[2].buffer,
                            hidden,
                            ff,
                            bb.layout.act,
                            bb.layout.h,
                            bb.layout.h,
                        ),
                    })
                } else {
                    None
                };
                let b_router = if let Some(rop) = router_op.as_ref() {
                    let rmat = router_mat
                        .as_ref()
                        .ok_or_else(|| gpu_err("missing router matrix for batch ops"))?;
                    Some(make_bgemv(
                        "mimo2-batch-router",
                        rop.kind,
                        &rmat.buffer,
                        cfg.n_expert as u32,
                        hidden,
                        bb.layout.normed,
                        bb.layout.router,
                        u32::MAX,
                    ))
                } else {
                    None
                };
                let b_route = if let Some(layer_bias_off) = aux_layout.bias_off[layer] {
                    let param = make_uniform(
                        &device,
                        "mimo2-batch-route-param",
                        bytemuck::bytes_of(&RouteParams {
                            n_expert: cfg.n_expert as u32,
                            top_k: topk as u32,
                            bias_off: layer_bias_off,
                            router_off: bb.layout.router,
                            n_tokens: bmax,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        }),
                    );
                    let bg = bind_group(
                        &device,
                        &layouts.route,
                        "mimo2-batch-route-bg",
                        &[
                            bind_buf(0, &bb.act),
                            bind_buf(1, &aux),
                            bind_buf(2, &bb.route_ids),
                            bind_buf(3, &bb.route_weights),
                            bind_buf(4, &param),
                        ],
                    );
                    Some(RouteOp { param, bg })
                } else {
                    None
                };
                batch_layer_ops.push(BatchLayerOps {
                    norm1: b_norm1,
                    norm2: b_norm2,
                    qkv: b_qkv,
                    attn_out: b_attn_out,
                    dense: b_dense,
                    router: b_router,
                    route: b_route,
                });
            }
            host_layers.push(match expert_backend {
                Some(ExpertBackend::Raw { .. }) => Some(ExpertLayer::split_tensors(
                    &gguf,
                    layer,
                    cfg.n_embd,
                    cfg.n_ff_expert,
                    ExpertActivation::Silu,
                )?),
                _ => None,
            });
            layers_data.push(SharedLayer {
                is_swa,
                is_moe,
                kv_heads,
                q_rows,
                k_rows,
                inv_off,
                sink_off: aux_layout.sinks[layer],
                k_row,
                kv_row: k_row + v_row,
                kv_span: cfg.swa_span as u32,
                _qkv_mat: qkv_mat,
                _attn_out_mat: attn_out_mat,
                _dense_mats: dense_mats,
                _router_mat: router_mat,
                expert_meta,
                expert_backend,
                norm1: NormOp {
                    param: norm1_param,
                    bg: norm1_bg,
                },
                norm2: NormOp {
                    param: norm2_param,
                    bg: norm2_bg,
                },
                qkv: GemvOp {
                    kind: qkv_kind,
                    param: qkv_param,
                    bg: qkv_bg,
                    rows: qkv_rows,
                },
                attn_out: GemvOp {
                    kind: attn_kind,
                    param: attn_out_param,
                    bg: attn_out_bg,
                    rows: attn_out_rows,
                },
                dense: dense_ops,
                router: router_op,
                route: route_op,
            });
        }
        let _ = (any_dense, any_f32_expert);

        // Output norm + untied head (full GPU only).
        let (output_norm, head) = if layers == cfg.text_layers {
            let norm_param = make_uniform(
                &device,
                "mimo2-out-norm-param",
                bytemuck::bytes_of(&RmsNormParams {
                    n: cfg.n_embd as u32,
                    in_off: act_layout.h,
                    out_off: act_layout.normed,
                    weight_off: aux_layout.output_norm,
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                }),
            );
            let norm_bg = bind_group(
                &device,
                &layouts.gemv,
                "mimo2-out-norm-bg",
                &[
                    bind_buf(0, &act),
                    bind_buf(1, &aux),
                    bind_buf(2, &norm_param),
                ],
            );
            let head_mat = upload_matrix(&device, &queue, &gguf, "output.weight")?;
            let head_kind = head_mat.gemv_kind()?;
            let head_param = make_uniform(
                &device,
                "mimo2-head-param",
                bytemuck::bytes_of(&GemvParams {
                    rows: cfg.n_vocab as u32,
                    cols: cfg.n_embd as u32,
                    in_off: act_layout.normed,
                    out_off: act_layout.logits,
                    res_off: u32::MAX,
                    row_start: 0,
                    _p0: 0,
                    _p1: 0,
                }),
            );
            let head_bg = bind_group(
                &device,
                &layouts.gemv,
                "mimo2-head-bg",
                &[
                    bind_buf(0, &act),
                    bind_buf(1, &head_mat.buffer),
                    bind_buf(2, &head_param),
                ],
            );
            (
                Some(NormOp {
                    param: norm_param,
                    bg: norm_bg,
                }),
                Some(GemvOp {
                    kind: head_kind,
                    param: head_param,
                    bg: head_bg,
                    rows: cfg.n_vocab as u32,
                }),
            )
        } else {
            (None, None)
        };

        // Raw expert ops (gate_up uses Q3_K; down pipelines for types present).
        let raw_ops = if raw_layout.is_some() {
            let layout = raw_layout.as_ref().unwrap();
            let topk_u = cfg.n_expert_used as u32;
            let gate_params = ExpertParams {
                rows: cfg.n_ff_expert as u32,
                cols: cfg.n_embd as u32,
                in_off: act_layout.normed,
                slots_off: 0,
                outputs_off: 0,
                slot_words: layout.slot_words,
                mat_off_words: 0,
                row_words: layout.gate_row_words,
                topk: topk_u,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let expert_binds = |label: &str, route, weights, gate_up| {
                ExpertBinds::new(
                    &device,
                    &layouts,
                    label,
                    ExpertBuffers {
                        act: &act,
                        route,
                        weights,
                        moe_act: &moe_act,
                        moe_tmp: &moe_tmp,
                    },
                    gate_up,
                    &cfg,
                    &down_kinds,
                )
            };
            let experts = expert_binds("mimo2-raw-experts", &route, &active_buf, gate_params);
            let combine_param = make_uniform(
                &device,
                "mimo2-combine-param",
                bytemuck::bytes_of(&CombineParams {
                    n: cfg.n_embd as u32,
                    res_off: act_layout.h,
                    tmp_stride: cfg.n_embd as u32,
                    topk: topk_u,
                }),
            );
            let combine_bg = bind_group(
                &device,
                &layouts.combine,
                "mimo2-combine-bg",
                &[
                    bind_buf(0, &act),
                    bind_buf(1, &moe_tmp),
                    bind_buf(2, &expert_w),
                    bind_buf(3, &combine_param),
                ],
            );
            let mut shards = Vec::with_capacity(shard_slots.len());
            for (i, &count) in shard_slots.iter().enumerate() {
                let size = count as u64 * layout.slot_bytes;
                let buf = make_storage(
                    &device,
                    &format!("mimo2-expert-shard-{i}"),
                    size,
                    wgpu::BufferUsages::COPY_SRC,
                )?;
                shards.push(buf);
            }
            let shard_routes = make_storage(
                &device,
                "mimo2-expert-shard-routes",
                shards.len().max(1) as u64 * topk_u as u64 * 8,
                wgpu::BufferUsages::empty(),
            )?;
            let shard_experts = shards
                .iter()
                .enumerate()
                .map(|(i, shard)| {
                    let slots_off = 2 * topk_u * i as u32;
                    expert_binds(
                        "mimo2-cached-experts",
                        &shard_routes,
                        shard,
                        ExpertParams {
                            slots_off,
                            outputs_off: 1 + slots_off + topk_u,
                            ..gate_params
                        },
                    )
                })
                .collect();
            Some(RawOps {
                experts,
                shard_experts,
                shard_routes,
                combine: RawBindOp {
                    param: combine_param,
                    bg: combine_bg,
                },
                shards,
                shard_slots: shard_slots.clone(),
                active: active_buf,
                slot_bytes: layout.slot_bytes,
                slot_words: layout.slot_words,
                active_slots,
            })
        } else {
            None
        };

        let batch_raw_ops: Option<BatchRawOps> =
            if let (Some(bb), Some(layout)) = (batch_buffers.as_ref(), raw_layout.as_ref()) {
                if let Some(raw) = raw_ops.as_ref() {
                    let topk_u = cfg.n_expert_used as u32;
                    let experts = ExpertBinds::new(
                        &device,
                        &layouts,
                        "mimo2-batch-raw-experts",
                        ExpertBuffers {
                            act: &bb.act,
                            route: &bb.route_slots,
                            weights: &raw.active,
                            moe_act: &bb.moe_act,
                            moe_tmp: &bb.moe_tmp,
                        },
                        ExpertParams {
                            rows: cfg.n_ff_expert as u32,
                            cols: cfg.n_embd as u32,
                            in_off: bb.layout.normed,
                            slots_off: 0,
                            outputs_off: 0,
                            slot_words: layout.slot_words,
                            mat_off_words: 0,
                            row_words: layout.gate_row_words,
                            topk: topk_u,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        },
                        &cfg,
                        &down_kinds,
                    );
                    let combine_param = make_uniform(
                        &device,
                        "mimo2-batch-combine-param",
                        bytemuck::bytes_of(&CombineBatchParams {
                            n: cfg.n_embd as u32,
                            res_off: bb.layout.h,
                            tmp_stride: cfg.n_embd as u32,
                            topk: topk_u,
                            token_start: 0,
                            wave_tokens: 0,
                            _p0: 0,
                            _p1: 0,
                        }),
                    );
                    let combine_bg = bind_group(
                        &device,
                        &layouts.combine,
                        "mimo2-batch-combine-bg",
                        &[
                            bind_buf(0, &bb.act),
                            bind_buf(1, &bb.moe_tmp),
                            bind_buf(2, &bb.route_weights),
                            bind_buf(3, &combine_param),
                        ],
                    );
                    Some(BatchRawOps {
                        experts,
                        combine: RawBindOp {
                            param: combine_param,
                            bg: combine_bg,
                        },
                    })
                } else {
                    None
                }
            } else {
                None
            };
        let batch = match (batch_buffers, batch_raw_ops) {
            (Some(bb), Some(raw)) => {
                let rope_param = make_uniform(
                    &device,
                    "mimo2-batch-rope-param",
                    bytemuck::bytes_of(&BatchRopeParams {
                        pos_start: 0,
                        n_tokens: 0,
                        n_q_head: cfg.n_head as u32,
                        n_kv_head: 0,
                        head_dim: cfg.head_dim as u32,
                        v_head_dim: cfg.v_head_dim as u32,
                        rope_half: (cfg.rope_dim / 2) as u32,
                        q_off: 0,
                        k_off: 0,
                        v_off: 0,
                        qkv_stride: 0,
                        k_cache_off: 0,
                        v_cache_off: 0,
                        k_row_stride: 0,
                        v_row_stride: 0,
                        value_scale: cfg.value_scale,
                        is_ring: 0,
                        span: cfg.swa_span as u32,
                        inv_off: 0,
                        store_temp: 0,
                        k_tmp_stride: 0,
                        v_tmp_stride: 0,
                        _p0: 0,
                        _p1: 0,
                    }),
                );
                let attn_param = make_uniform(
                    &device,
                    "mimo2-batch-attn-param",
                    bytemuck::bytes_of(&AttnBatchParams {
                        pos_start: 0,
                        n_tokens: 0,
                        n_q_head: cfg.n_head as u32,
                        n_kv_head: 0,
                        group: 1,
                        head_dim: cfg.head_dim as u32,
                        v_head_dim: cfg.v_head_dim as u32,
                        q_off: 0,
                        out_off: bb.layout.attn_out,
                        qkv_stride: 0,
                        out_stride: (cfg.n_head * cfg.v_head_dim) as u32,
                        k_cache_off: 0,
                        v_cache_off: 0,
                        k_row_stride: 0,
                        v_row_stride: 0,
                        score_stride: capacity as u32,
                        scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                        sink_off: u32::MAX,
                        is_ring: 0,
                        span: cfg.swa_span as u32,
                        temp_k_stride: 0,
                        temp_v_stride: 0,
                        store_temp: 0,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                    }),
                );
                Some(BatchOps {
                    batch_max: prefill_chunk,
                    layout: bb.layout,
                    act: bb.act,
                    scores: bb.scores,
                    moe_act: bb.moe_act,
                    moe_tmp: bb.moe_tmp,
                    tokens: bb.tokens,
                    route_ids: bb.route_ids,
                    route_weights: bb.route_weights,
                    route_slots: bb.route_slots,
                    bk_tmp: bb.bk_tmp,
                    bv_tmp: bb.bv_tmp,
                    embed_kind: bb.embed_kind,
                    embed_param: bb.embed_param,
                    embed_bg: bb.embed_bg,
                    layers: batch_layer_ops,
                    rope_param,
                    attn_param,
                    raw,
                })
            }
            _ => None,
        };

        // F32 expert path: shared silu op plus per-rank scale-add ops.
        let mut scale_add_ops: Vec<ScaleAddOp> = Vec::new();
        let f32_expert_silu: Option<SiluOp> = if any_f32_expert {
            let silu_param = make_uniform(
                &device,
                "mimo2-expert-silu-param",
                bytemuck::bytes_of(&SiluParams {
                    n: cfg.n_ff_expert as u32,
                    a_off: act_layout.gate,
                    b_off: act_layout.up,
                    out_off: act_layout.act,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                }),
            );
            let silu_bg = bind_group(
                &device,
                &layouts.silu,
                "mimo2-expert-silu-bg",
                &[bind_buf(0, &act), bind_buf(2, &silu_param)],
            );
            for rank in 0..topk {
                let param = make_uniform(
                    &device,
                    "mimo2-scale-add-param",
                    bytemuck::bytes_of(&ScaleAddParams {
                        n: cfg.n_embd as u32,
                        res_off: act_layout.h,
                        src_off: act_layout.tmp_down,
                        rank: rank as u32,
                    }),
                );
                let bg = bind_group(
                    &device,
                    &layouts.scale,
                    "mimo2-scale-add-bg",
                    &[
                        bind_buf(0, &act),
                        bind_buf(1, &expert_w),
                        bind_buf(2, &param),
                    ],
                );
                scale_add_ops.push(ScaleAddOp { param, bg });
            }
            Some(SiluOp {
                param: silu_param,
                bg: silu_bg,
                n: cfg.n_ff_expert as u32,
            })
        } else {
            None
        };
        let raw_shard_slots_for_cache: Vec<u32> = raw_ops
            .as_ref()
            .map(|r| r.shard_slots.clone())
            .unwrap_or_default();
        let cache = ExpertCache::new(raw_shard_slots_for_cache.clone(), slot_bytes);
        let shard_count = raw_shard_slots_for_cache.len() as u32;
        let mut readback_elems = cfg.n_vocab.max(cfg.n_expert).max(cfg.n_embd).max(4);
        if batch_enabled {
            readback_elems = readback_elems.max(prefill_chunk.saturating_mul(cfg.n_embd));
        }
        // One read returns a chunk's router logits and expert inputs.
        readback_elems = readback_elems.max(
            effective_prefill_chunk
                .max(1)
                .saturating_mul(cfg.n_embd + cfg.n_expert),
        );
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mimo2-readback"),
            size: (readback_elems * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = if slot_bytes > 0 && raw_layout.is_some() {
            let len = active_slots as usize * slot_bytes as usize;
            crate::host_cache::try_zeroed_bytes(len, "mimo2 expert staging")
                .map_err(|e| gpu_err(e.to_string()))?
        } else {
            Vec::new()
        };
        let host_slot_bytes = HostExperts::min_budget_bytes(&gguf, &host_layers)?;
        host_cache_slots_for_budget(host_cache_mib, host_slot_bytes, explicit_host_cache)?;
        // The CPU tail and the streaming path keep reading from the mapping.
        let host_budget = host_cache_mib.saturating_mul(MIB);
        let gguf = if host_budget >= host_slot_bytes.max(1) && layers == cfg.text_layers {
            release_mapping(&gguf, |_| false)?
        } else {
            gguf
        };
        let host = HostExperts::new(
            Arc::clone(&gguf),
            host_layers,
            cfg.n_expert,
            host_budget,
            prefetch,
        )?;
        let host_slots = host.as_ref().map_or(0, |host| host.capacity() as u32);
        let host_bytes = host.as_ref().map_or(0, HostExperts::budget_bytes);

        let expert_format = match raw_layout.as_ref() {
            Some(_l) => {
                let mut downs = Vec::new();
                if down_kinds.contains(&RawDownKind::Q3K) {
                    downs.push("Q3_K");
                }
                if down_kinds.contains(&RawDownKind::Q4K) {
                    downs.push("Q4_K");
                }
                if down_kinds.contains(&RawDownKind::Q5K) {
                    downs.push("Q5_K");
                }
                if !downs.is_empty() && (raw_layout.as_ref().unwrap().raw_layer_count > 0) {
                    format!("raw Q3_K gate/up + {} down", downs.join("/"))
                } else {
                    "raw".to_string()
                }
            }
            None => {
                if any_f32_expert {
                    "f32 (resident)".to_string()
                } else {
                    "none".to_string()
                }
            }
        };
        let _ = topk_u;
        let summary_base = Mimo2GpuSummary {
            backend: if layers == cfg.text_layers {
                "gpu".into()
            } else {
                "hybrid".into()
            },
            adapter: adapter_label.clone(),
            gpu_layers: layers,
            cpu_layers: cfg.text_layers - layers,
            slots,
            kv_bytes_gpu,
            kv_bytes_gpu_total,
            kv_bytes_cpu: cpu_kv_bytes,
            dense_weight_bytes: dense_weight_bytes + fixed_f32_expert,
            expert_format,
            expert_cache_slots: cache.total_slots(),
            expert_cache_slot_bytes: slot_bytes,
            expert_cache_bytes: actual_cache_bytes,
            expert_cache_shards: shard_count,
            host_expert_cache_slots: host_slots,
            host_expert_cache_bytes: host_bytes,
            host_expert_cache_slot_bytes: host_slot_bytes,
            prefill_chunk: effective_prefill_chunk,
            vram_budget_mib: budget_mib,
            prefetch,
        };

        let awake = host
            .as_ref()
            .and_then(|_| GpuKeepAwake::new(&device, &queue));
        let shared = Arc::new(Self {
            device,
            queue,
            cfg,
            capacity,
            layers,
            gguf,
            aux,
            aux_layout,
            act,
            act_layout,
            scores,
            moe_act,
            moe_tmp,
            expert_w,
            route,
            route_ids,
            layouts,
            pipelines,
            layers_data,
            embed,
            output_norm,
            head,
            raw: raw_ops,
            scale_add_ops,
            f32_expert_silu,
            exec: std::sync::Mutex::new(GpuExecState {
                cache,
                staging,
                readback,
                readback_elems,
                cpu_experts: Vec::new(),
                cpu_out: Vec::new(),
                eval_scratch: EvalScratch::default(),
                long: OnDemand::default(),
            }),
            awake,
            host,
            prefill_chunk: effective_prefill_chunk,
            batch,
            dense_weight_bytes: dense_weight_bytes + fixed_f32_expert,
            budget_mib,
            prefetch,
            summary_base,
        });
        Ok(shared)
    }

    pub(crate) fn label(&self) -> String {
        let s = &self.summary_base;
        let mut label = if s.cpu_layers == 0 {
            format!(
                "gpu (mimo2, {}, {}/{} layers, kv f16, experts {})",
                s.adapter, s.gpu_layers, self.cfg.text_layers, s.expert_format
            )
        } else {
            format!(
                "hybrid (mimo2, {}, {} GPU layers (first) + {} CPU layers, kv f16, experts {})",
                s.adapter, s.gpu_layers, s.cpu_layers, s.expert_format
            )
        };
        if s.expert_cache_slots > 0 {
            label.push_str(&format!(
                ", expert cache {} slots / {} MiB ({} shards)",
                s.expert_cache_slots,
                s.expert_cache_bytes / MIB,
                s.expert_cache_shards
            ));
        } else if s.expert_cache_slot_bytes > 0 {
            label.push_str(", expert cache disabled (streaming)");
        }
        if s.host_expert_cache_slots > 0 {
            label.push_str(&format!(
                ", host tier {} experts / {} MiB (CPU-evaluated)",
                s.host_expert_cache_slots,
                s.host_expert_cache_bytes / MIB
            ));
        } else if s.expert_cache_slot_bytes > 0 {
            label.push_str(", host tier disabled");
        }
        if s.slots > 1 {
            label.push_str(&format!(", {} engine slots", s.slots));
        }
        label.push_str(&format!(", vram budget {} MiB", s.vram_budget_mib));
        if s.prefetch {
            label.push_str(", prefetch on");
        } else {
            label.push_str(", prefetch off");
        }
        label
    }

    pub(crate) fn summary(&self) -> Mimo2GpuSummary {
        self.summary_base.clone()
    }

    fn create_runner(self: &Arc<Self>) -> Result<Mimo2GpuRunner, EngineError> {
        let kv = (0..self.layers)
            .map(|layer| {
                let bytes = mimo2_gpu_kv_layer_bytes(&self.cfg, layer, self.capacity);
                make_storage(
                    &self.device,
                    "mimo2-kv",
                    bytes,
                    wgpu::BufferUsages::COPY_SRC,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let layer_res = self.layer_resources(&kv, None);
        Ok(Mimo2GpuRunner {
            shared: Arc::clone(self),
            kv,
            checkpoints: Checkpoints::default(),
            mark: None,
            scores: None,
            layer_res,
            pos: 0,
            tokens: Vec::new(),
            capacity: self.capacity,
            layers: self.layers,
            logits: vec![0.0f32; self.cfg.n_vocab],
            images: PromptImages::default(),
        })
    }

    /// Bind groups and parameters of a runner with the given KV layers. Its
    /// attention scores go to `own_scores` if the shared ones are too small.
    fn layer_resources(
        &self,
        kv_layers: &[wgpu::Buffer],
        own_scores: Option<&ScoreBuffers>,
    ) -> Vec<RunnerLayerRes> {
        let mut layer_res = Vec::with_capacity(self.layers);
        for layer in 0..self.layers {
            let sl = &self.layers_data[layer];
            let kv = &kv_layers[layer];
            let kvh = sl.kv_heads as u32;
            let lcfg = &self.cfg;
            let rope_param = make_uniform(
                &self.device,
                "mimo2-rope-param",
                bytemuck::bytes_of(&RopeParams {
                    pos: 0,
                    n_q_head: lcfg.n_head as u32,
                    n_kv_head: kvh,
                    head_dim: lcfg.head_dim as u32,
                    v_head_dim: lcfg.v_head_dim as u32,
                    rope_half: (lcfg.rope_dim / 2) as u32,
                    q_off: self.act_layout.qkv,
                    k_off: self.act_layout.qkv + sl.q_rows as u32,
                    v_off: self.act_layout.qkv + (sl.q_rows + sl.k_rows) as u32,
                    k_cache_off: 0,
                    v_cache_off: sl.k_row,
                    k_row_stride: sl.kv_row,
                    v_row_stride: sl.kv_row,
                    value_scale: lcfg.value_scale,
                    is_ring: if sl.is_swa { 1 } else { 0 },
                    span: sl.kv_span,
                    inv_off: sl.inv_off,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                }),
            );
            let rope_bg = bind_group(
                &self.device,
                &self.layouts.rope,
                "mimo2-rope-bg",
                &[
                    bind_buf(0, &self.act),
                    bind_buf(1, kv),
                    bind_buf(2, &self.aux),
                    bind_buf(3, &rope_param),
                ],
            );
            let attn_param = make_uniform(
                &self.device,
                "mimo2-attn-param",
                bytemuck::bytes_of(&AttnParams {
                    pos: 0,
                    start: 0,
                    n_q_head: lcfg.n_head as u32,
                    n_kv_head: kvh,
                    group: (lcfg.n_head / sl.kv_heads) as u32,
                    head_dim: lcfg.head_dim as u32,
                    v_head_dim: lcfg.v_head_dim as u32,
                    q_off: self.act_layout.qkv,
                    out_off: self.act_layout.attn_out,
                    scores_off: 0,
                    k_cache_off: 0,
                    v_cache_off: sl.k_row,
                    k_row_stride: sl.kv_row,
                    v_row_stride: sl.kv_row,
                    score_stride: self.capacity as u32,
                    scale: 1.0 / (lcfg.head_dim as f32).sqrt(),
                    sink_off: sl.sink_off.unwrap_or(u32::MAX),
                    is_ring: if sl.is_swa { 1 } else { 0 },
                    span: sl.kv_span,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                    _p4: 0,
                }),
            );
            let attn_bg = bind_group(
                &self.device,
                &self.layouts.attn,
                "mimo2-attn-bg",
                &[
                    bind_buf(0, &self.act),
                    bind_buf(1, kv),
                    bind_buf(2, &self.aux),
                    bind_buf(3, own_scores.map_or(&self.scores, |own| &own.token)),
                    bind_buf(4, &attn_param),
                ],
            );
            let (batch_rope_bg, batch_attn_bg) = if let Some(batch) = self.batch.as_ref() {
                let rope_bg = bind_group(
                    &self.device,
                    &self.layouts.rope_batch,
                    "mimo2-batch-rope-bg",
                    &[
                        bind_buf(0, &batch.act),
                        bind_buf(1, kv),
                        bind_buf(2, &batch.bk_tmp),
                        bind_buf(3, &batch.bv_tmp),
                        bind_buf(4, &self.aux),
                        bind_buf(5, &batch.rope_param),
                    ],
                );
                let attn_bg = bind_group(
                    &self.device,
                    &self.layouts.attn_batch,
                    "mimo2-batch-attn-bg",
                    &[
                        bind_buf(0, &batch.act),
                        bind_buf(1, kv),
                        bind_buf(2, &batch.bk_tmp),
                        bind_buf(3, &batch.bv_tmp),
                        bind_buf(4, &self.aux),
                        bind_buf(5, own_scores.map_or(&batch.scores, |own| &own.batch)),
                        bind_buf(6, &batch.attn_param),
                    ],
                );
                (Some(rope_bg), Some(attn_bg))
            } else {
                (None, None)
            };
            layer_res.push(RunnerLayerRes {
                rope_param,
                rope_bg,
                attn_param,
                attn_bg,
                batch_rope_bg,
                batch_attn_bg,
            });
        }
        layer_res
    }
}

/// Attention scores of a runner whose context outgrew the shared buffers.
struct ScoreBuffers {
    token: wgpu::Buffer,
    batch: wgpu::Buffer,
    /// Prompt tokens per batch that `batch` has room for.
    batch_tokens: usize,
}

/// VRAM for the scores of a batch with a long context. Longer contexts take
/// smaller batches.
const LONG_BATCH_SCORE_BYTES: u64 = 256 * MIB;

struct RunnerLayerRes {
    rope_param: wgpu::Buffer,
    rope_bg: wgpu::BindGroup,
    attn_param: wgpu::Buffer,
    attn_bg: wgpu::BindGroup,
    batch_rope_bg: Option<wgpu::BindGroup>,
    batch_attn_bg: Option<wgpu::BindGroup>,
}

enum PrefillChunkOut {
    Full(Option<Vec<f32>>),
    Hybrid(Vec<Vec<f32>>),
}

// The shared struct carries the expert SiLU op; add it as a field via a small
// wrapper to avoid exposing another mode.

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------

pub struct Mimo2GpuRunner {
    shared: Arc<Mimo2GpuShared>,
    /// Rows of a key and a value of each GPU layer.
    kv: Vec<wgpu::Buffer>,
    /// Of the sliding layers.
    checkpoints: Checkpoints,
    /// Where the next prompt leaves a checkpoint.
    mark: Option<usize>,
    scores: Option<ScoreBuffers>,
    layer_res: Vec<RunnerLayerRes>,
    pos: usize,
    tokens: Vec<u32>,
    capacity: usize,
    layers: usize,
    logits: Vec<f32>,
    /// Image rows of the current prompt.
    images: PromptImages,
}

impl InVram for Mimo2GpuRunner {
    fn gpu(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.shared.device, &self.shared.queue)
    }

    fn rows(&self) -> Vec<Rows<'_>> {
        let cfg = &self.shared.cfg;
        let layers = self.kv.iter().enumerate();
        layers
            .filter(|(layer, _)| !cfg.is_swa(*layer))
            .map(|(layer, kv)| Rows::new(kv, mimo2_kv_row_bytes(cfg, layer)))
            .collect()
    }

    /// Before a window has wrapped around, only its first rows count.
    fn state(&self, pos: usize, _marks: Marks) -> Vec<(&wgpu::Buffer, u64)> {
        let cfg = &self.shared.cfg;
        let layers = self.kv.iter().enumerate();
        layers
            .filter(|(layer, _)| cfg.is_swa(*layer))
            .map(|(layer, kv)| {
                let rows = mimo2_kv_rows(cfg, layer, self.capacity).min(pos);
                (kv, rows as u64 * mimo2_kv_row_bytes(cfg, layer))
            })
            .collect()
    }

    fn checkpoints(&self) -> Option<&Checkpoints> {
        Some(&self.checkpoints)
    }

    fn at(&self) -> usize {
        self.pos
    }

    fn go_on(&mut self, tokens: &[u32], known: usize, _marks: Marks) {
        self.checkpoints.forget_after(known);
        self.images = PromptImages::default();
        self.pos = tokens.len();
        self.tokens = tokens.to_vec();
    }
}

impl Mimo2GpuRunner {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: Mimo2Config,
        capacity: usize,
        gpu_layers: usize,
        vram_budget_mib: Option<u64>,
        expert_cache_mib: Option<u64>,
    ) -> Result<Self, EngineError> {
        Self::new_with_options(
            gguf,
            cfg,
            capacity,
            gpu_layers,
            Mimo2GpuOptions {
                vram_budget_mib,
                expert_cache_mib,
                ..Mimo2GpuOptions::default()
            },
        )
    }

    pub fn new_with_options(
        gguf: Arc<GgufFile>,
        cfg: Mimo2Config,
        capacity: usize,
        gpu_layers: usize,
        options: Mimo2GpuOptions,
    ) -> Result<Self, EngineError> {
        if gpu_layers == 0 || gpu_layers > cfg.text_layers {
            return Err(gpu_err(format!(
                "GPU layer count {gpu_layers} is outside 1..={}",
                cfg.text_layers
            )));
        }
        let budget_mib = options.vram_budget_mib.unwrap_or_else(|| {
            crate::gpu_memory::default_vram_budget_mib(DEFAULT_VRAM_BUDGET_MIB, options.low_memory)
        });
        let prefetch = options.fast_path != MoeFastPath::Off;
        let prefill_chunk = options.prefill_chunk.unwrap_or(if options.low_memory {
            crate::mimo2::LOW_MEMORY_PREFILL_CHUNK
        } else {
            DEFAULT_MIMO2_PREFILL_CHUNK
        });
        let shared = Mimo2GpuShared::new(
            gguf,
            cfg,
            capacity,
            1,
            gpu_layers,
            budget_mib,
            options.expert_cache_mib,
            prefetch,
            0,
            options.max_cache_slots,
            options.shard_slot_limit,
            options.host_expert_cache_mib,
            prefill_chunk,
            options.low_memory,
        )?;
        shared.create_runner()
    }

    pub fn reset(&mut self) {
        self.checkpoints.forget_after(0);
        self.pos = 0;
        self.tokens.clear();
        self.images = PromptImages::default();
    }

    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Inference(format!(
                "mimo2 gpu rewind position {pos} exceeds current position {}",
                self.pos
            )));
        }
        if pos == self.pos {
            return Ok(());
        }
        if pos == 0 {
            self.reset();
            return Ok(());
        }
        let prefix: Vec<u32> = self
            .tokens
            .get(..pos)
            .ok_or_else(|| {
                gpu_err(format!(
                    "mimo2 gpu rewind prefix of {pos} tokens is unavailable"
                ))
            })?
            .to_vec();
        let mut images = self.images.clone();
        images.truncate(pos);
        let start = self.wind_back(pos);
        self.images = images;
        for (i, &token) in prefix.iter().enumerate().skip(start) {
            if let Err(error) = self.forward_gpu_inner(token, i, false) {
                self.reset();
                return Err(error);
            }
        }
        Ok(())
    }

    /// The layers that overwrite old positions.
    fn sliding_layers(&self) -> Vec<&wgpu::Buffer> {
        let cfg = &self.shared.cfg;
        let layers = self.kv.iter().enumerate();
        layers
            .filter(|(layer, _)| cfg.is_swa(*layer))
            .map(|(_, kv)| kv)
            .collect()
    }

    /// Keep a copy of the state at this position, so that [`Self::wind_back`] can
    /// return to it.
    pub fn checkpoint(&mut self) {
        let shared = Arc::clone(&self.shared);
        let _exec = shared.exec.lock().unwrap_or_else(|p| p.into_inner());
        let mut checkpoints = std::mem::take(&mut self.checkpoints);
        let state = self.sliding_layers();
        checkpoints.save(
            &shared.device,
            &shared.queue,
            self.pos,
            &state,
            Marks::default(),
        );
        self.checkpoints = checkpoints;
    }

    /// Go back to `pos` or, if its state is gone, to the last checkpoint before
    /// it, or to the start. Returns the position reached.
    pub fn wind_back(&mut self, pos: usize) -> usize {
        if pos >= self.pos {
            return self.pos;
        }
        let shared = Arc::clone(&self.shared);
        let mut checkpoints = std::mem::take(&mut self.checkpoints);
        let state = self.sliding_layers();
        let restored = checkpoints.restore(&shared.device, &shared.queue, pos, &state);
        self.checkpoints = checkpoints;
        let Some((reached, _)) = restored else {
            self.reset();
            return 0;
        };
        self.pos = reached;
        self.tokens.truncate(reached);
        self.images.truncate(pos);
        reached
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn config(&self) -> &Mimo2Config {
        &self.shared.cfg
    }

    /// Make room for `capacity` positions, keeping the current sequence. More
    /// positions than reserved at load time live in host memory.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity == self.capacity || capacity < self.pos {
            return Ok(());
        }
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let old = self.capacity;
        let _exec = shared.exec.lock().unwrap_or_else(|p| p.into_inner());
        let resize = Resize::begin(&shared.device, &shared.queue);
        let (placement, scores) = if capacity <= shared.capacity {
            (Placement::Vram, None)
        } else {
            let token_bytes = score_bytes(cfg, capacity);
            let batch_tokens = usize::try_from(LONG_BATCH_SCORE_BYTES / token_bytes)
                .unwrap_or(1)
                .clamp(1, shared.prefill_chunk.max(1));
            let vram = Placement::Vram;
            let scores = ScoreBuffers {
                token: resize.allocate("mimo2-scores", token_bytes, vram)?,
                batch: resize.allocate(
                    "mimo2-batch-scores",
                    token_bytes * batch_tokens as u64,
                    vram,
                )?,
                batch_tokens,
            };
            (Placement::Host, Some(scores))
        };
        // While shrinking, some layers may already be small.
        self.capacity = old.min(capacity);
        for (layer, kv) in self.kv.iter_mut().enumerate() {
            if mimo2_kv_rows(cfg, layer, capacity) == mimo2_kv_rows(cfg, layer, old) {
                continue;
            }
            // A sliding ring of another length has not wrapped around yet.
            let placement = if cfg.is_swa(layer) {
                Placement::Vram
            } else {
                placement
            };
            let bytes = mimo2_gpu_kv_layer_bytes(cfg, layer, capacity);
            let keep = self.pos as u64 * mimo2_kv_row_bytes(cfg, layer);
            let result = resize.replace(kv, "mimo2-kv", bytes, keep, placement);
            if result.is_err() {
                self.layer_res = shared.layer_resources(&self.kv, self.scores.as_ref());
                return result;
            }
            // The bind groups keep the replaced buffer alive.
            self.layer_res.clear();
            resize.release_replaced();
        }
        self.capacity = capacity;
        self.scores = scores;
        self.layer_res = shared.layer_resources(&self.kv, self.scores.as_ref());
        Ok(())
    }

    /// Prompt tokens to process at once.
    fn batch_tokens(&self) -> usize {
        let shared = self.shared.prefill_chunk.max(1);
        self.scores.as_ref().map_or(shared, |own| own.batch_tokens)
    }

    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F16
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f16"
    }

    pub fn kv_bytes(&self) -> usize {
        self.kv_bytes_at(self.capacity)
    }

    /// Exact per-slot GPU KV bytes at `capacity` positions.
    pub fn kv_bytes_at(&self, capacity: usize) -> usize {
        let bytes = mimo2_gpu_kv_layers_bytes(&self.shared.cfg, capacity, 0, self.shared.layers);
        usize::try_from(bytes).unwrap_or(usize::MAX)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Static GPU layout summary for `ModelInfo.mimo2_gpu`.
    pub fn summary(&self) -> Mimo2GpuSummary {
        self.shared.summary()
    }

    pub fn expert_cache_stats(&self) -> Mimo2ExpertCacheStats {
        let exec = self.shared.exec.lock().unwrap_or_else(|p| p.into_inner());
        let mut st = exec.cache.stats();
        if let Some(host) = self.shared.host.as_ref() {
            let hs = host.stats();
            st.host_slots = hs.slots;
            st.host_resident = hs.resident;
            st.host_allocated_bytes = hs.bytes;
            st.host_hits = hs.hits;
            st.host_misses = hs.misses;
            st.host_evictions = hs.evictions;
            st.host_prefetches = hs.warmed;
        }
        st
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if self.layers != self.shared.cfg.text_layers {
            return Err(gpu_err(
                "partial mimo2 GPU runner returns a hidden state; wrap it in Mimo2HybridRunner",
            ));
        }
        if pos != self.pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        self.forward_gpu_inner(token, pos, true)?;
        Ok(&self.logits)
    }

    /// Start a prompt whose image tokens take `embeds` for their embeddings.
    pub fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
        embeds: &[(usize, &[f32])],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != 0 || self.pos != 0 {
            return Err(EngineError::Inference(
                "mimo2 images need a prompt that starts at position 0".into(),
            ));
        }
        self.images = PromptImages::new(embeds, &[], self.shared.cfg.n_embd)?;
        self.prefill_batch(tokens, start_pos, need_last_logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if self.layers != self.shared.cfg.text_layers {
            return Err(gpu_err(
                "partial mimo2 GPU runner returns hidden states; use Mimo2HybridRunner",
            ));
        }
        if start_pos != self.pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(gpu_err("prefill of zero tokens cannot produce logits"));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| gpu_err("position overflow"))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        if self.shared.batch.is_some() && tokens.len() > 1 {
            let long = self
                .long_chunk_tokens()
                .and_then(|_| self.long_chunk_fits());
            let chunk_size = long.unwrap_or_else(|| self.batch_tokens());
            let mut offset = 0usize;
            let mut last_logits = None;
            while offset < tokens.len() {
                let chunk_end = (offset + chunk_size).min(tokens.len());
                let chunk = &tokens[offset..chunk_end];
                for &token in chunk {
                    if token as usize >= self.shared.cfg.n_vocab {
                        self.reset();
                        return Err(EngineError::InvalidToken(token));
                    }
                }
                let want = need_last_logits && chunk_end == tokens.len();
                let result = if long.is_some() {
                    self.execute_long_chunk(chunk, start_pos + offset, want)
                        .map(PrefillChunkOut::Full)
                } else {
                    self.execute_prefill_chunk(chunk, start_pos + offset, want)
                };
                match result {
                    Ok(PrefillChunkOut::Full(logits)) => {
                        if want {
                            last_logits = logits;
                        }
                    }
                    Ok(PrefillChunkOut::Hybrid(_)) => {
                        self.reset();
                        return Err(gpu_err("full GPU prefill produced hybrid hidden state"));
                    }
                    Err(error) => {
                        self.reset();
                        return Err(error);
                    }
                }
                offset = chunk_end;
                if self.pos < start_pos + offset {
                    // Cancelled.
                    return Ok(None);
                }
            }
            return Ok(last_logits);
        }
        for (i, &token) in tokens.iter().enumerate() {
            let want = need_last_logits && i + 1 == tokens.len();
            self.forward_gpu_inner(token, start_pos + i, want)?;
        }
        Ok(if need_last_logits {
            Some(self.logits.clone())
        } else {
            None
        })
    }

    /// Batched GPU-prefix prompt processing for the hybrid runner: returns the
    /// residual-stream hidden state after layer `layers - 1` for every token in
    /// one chunk (tokens.len() <= `prefill_chunk`).
    pub(crate) fn prefill_hidden_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        if self.layers == self.shared.cfg.text_layers {
            return Err(gpu_err(
                "full mimo2 GPU runner produces logits; use prefill_batch",
            ));
        }
        if start_pos != self.pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| gpu_err("position overflow"))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        for &token in tokens {
            if token as usize >= self.shared.cfg.n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        if self.shared.batch.is_some() && tokens.len() > 1 {
            match self.execute_prefill_chunk(tokens, start_pos, false)? {
                PrefillChunkOut::Hybrid(hidden) => Ok(hidden),
                PrefillChunkOut::Full(_) => Err(gpu_err("hybrid prefill returned logits")),
            }
        } else {
            let mut hidden = Vec::with_capacity(tokens.len());
            for (i, &token) in tokens.iter().enumerate() {
                hidden.push(
                    self.forward_gpu_inner(token, start_pos + i, false)?
                        .ok_or_else(|| {
                            gpu_err("partial GPU runner did not return a hidden state")
                        })?,
                );
            }
            Ok(hidden)
        }
    }

    /// Encode the attention, the router and the dense part of `layer` for the
    /// `len` tokens from `start_pos` on, whose residuals are in the batch buffer.
    /// With `many`, tokens share the weights that the GPU loads, and results
    /// differ from those of single tokens by rounding.
    fn encode_batch_layer(
        &self,
        shared: &Mimo2GpuShared,
        batch: &BatchOps,
        encoder: &mut wgpu::CommandEncoder,
        layer: usize,
        start_pos: usize,
        len: usize,
        many: bool,
    ) -> Result<(), EngineError> {
        let cfg = &shared.cfg;
        let queue = &shared.queue;
        let sl = &shared.layers_data[layer];
        let bops = &batch.layers[layer];
        let lr = &self.layer_res[layer];
        let (q_rows, k_rows, v_rows) = cfg.qkv_layout(layer);
        let qkv_stride = (q_rows + k_rows + v_rows) as u32;
        let kv_heads = sl.kv_heads;
        let k_tmp_stride = (kv_heads * cfg.head_dim) as u32;
        let v_tmp_stride = (kv_heads * cfg.v_head_dim) as u32;
        let store_temp = if sl.is_swa { 1u32 } else { 0u32 };
        let rope_params = BatchRopeParams {
            pos_start: start_pos as u32,
            n_tokens: len as u32,
            n_q_head: cfg.n_head as u32,
            n_kv_head: kv_heads as u32,
            head_dim: cfg.head_dim as u32,
            v_head_dim: cfg.v_head_dim as u32,
            rope_half: (cfg.rope_dim / 2) as u32,
            q_off: batch.layout.qkv,
            k_off: batch.layout.qkv + q_rows as u32,
            v_off: batch.layout.qkv + (q_rows + k_rows) as u32,
            qkv_stride,
            k_cache_off: 0,
            v_cache_off: sl.k_row,
            k_row_stride: sl.kv_row,
            v_row_stride: sl.kv_row,
            value_scale: cfg.value_scale,
            is_ring: if sl.is_swa { 1 } else { 0 },
            span: sl.kv_span,
            inv_off: sl.inv_off,
            store_temp,
            k_tmp_stride,
            v_tmp_stride,
            _p0: 0,
            _p1: 0,
        };
        write_param(queue, &batch.rope_param, &rope_params);
        let attn_params = AttnBatchParams {
            pos_start: start_pos as u32,
            n_tokens: len as u32,
            n_q_head: cfg.n_head as u32,
            n_kv_head: kv_heads as u32,
            group: (cfg.n_head / kv_heads) as u32,
            head_dim: cfg.head_dim as u32,
            v_head_dim: cfg.v_head_dim as u32,
            q_off: batch.layout.qkv,
            out_off: batch.layout.attn_out,
            qkv_stride,
            out_stride: (cfg.n_head * cfg.v_head_dim) as u32,
            k_cache_off: 0,
            v_cache_off: sl.k_row,
            k_row_stride: sl.kv_row,
            v_row_stride: sl.kv_row,
            score_stride: self.capacity as u32,
            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            sink_off: sl.sink_off.unwrap_or(u32::MAX),
            is_ring: if sl.is_swa { 1 } else { 0 },
            span: sl.kv_span,
            temp_k_stride: k_tmp_stride,
            temp_v_stride: v_tmp_stride,
            store_temp,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            _p3: 0,
        };
        write_param(queue, &batch.attn_param, &attn_params);
        let batch_rope_bg = lr
            .batch_rope_bg
            .as_ref()
            .ok_or_else(|| gpu_err("missing batch rope bind group"))?;
        let batch_attn_bg = lr
            .batch_attn_bg
            .as_ref()
            .ok_or_else(|| gpu_err("missing batch attention bind group"))?;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mimo2-batch-layer-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shared.pipelines.rmsnorm);
            pass.set_bind_group(0, &bops.norm1.bg, &[]);
            pass.dispatch_workgroups(len as u32, 1, 1);
            encode_gemv_batch(&mut pass, shared, &bops.qkv, len, many);
            let total_items = (cfg.n_head * (cfg.rope_dim / 2))
                + (sl.kv_heads * (cfg.head_dim + cfg.v_head_dim) / 2);
            pass.set_pipeline(&shared.pipelines.rope_batch);
            pass.set_bind_group(0, batch_rope_bg, &[]);
            pass.dispatch_workgroups((total_items as u32).div_ceil(128), len as u32, 1);
            pass.set_pipeline(&shared.pipelines.attn_batch);
            pass.set_bind_group(0, batch_attn_bg, &[]);
            pass.dispatch_workgroups(cfg.n_head as u32, len as u32, 1);
            encode_gemv_batch(&mut pass, shared, &bops.attn_out, len, many);
            pass.set_pipeline(&shared.pipelines.rmsnorm);
            pass.set_bind_group(0, &bops.norm2.bg, &[]);
            pass.dispatch_workgroups(len as u32, 1, 1);
            if let Some(dense) = bops.dense.as_ref() {
                encode_gemv_batch(&mut pass, shared, &dense.gate, len, many);
                encode_gemv_batch(&mut pass, shared, &dense.up, len, many);
                pass.set_pipeline(&shared.pipelines.silu_batch);
                pass.set_bind_group(0, &dense.silu.bg, &[]);
                pass.dispatch_workgroups((cfg.n_ff_dense as u32).div_ceil(256), len as u32, 1);
                encode_gemv_batch(&mut pass, shared, &dense.down, len, many);
            }
            if let Some(router) = bops.router.as_ref() {
                encode_gemv_batch(&mut pass, shared, router, len, many);
                if let (Some(route), None) = (bops.route.as_ref(), shared.host.as_ref()) {
                    pass.set_pipeline(&shared.pipelines.route_select);
                    pass.set_bind_group(0, &route.bg, &[]);
                    pass.dispatch_workgroups(len as u32, 1, 1);
                }
            }
        }
        if sl.is_swa {
            let span = cfg.swa_span;
            let k_bytes = sl.k_row as u64 * 2;
            let v_bytes = (sl.kv_row - sl.k_row) as u64 * 2;
            for t in 0..len {
                let pos = start_pos + t;
                let slot = (pos % span) as u64;
                let src_k = t as u64 * k_bytes;
                let src_v = t as u64 * v_bytes;
                let dst_k = slot * sl.kv_row as u64 * 2;
                let dst_v = dst_k + k_bytes;
                let kv = &self.kv[layer];
                encoder.copy_buffer_to_buffer(&batch.bk_tmp, src_k, kv, dst_k, k_bytes);
                encoder.copy_buffer_to_buffer(&batch.bv_tmp, src_v, kv, dst_v, v_bytes);
            }
        }
        Ok(())
    }

    /// Put the embeddings of `tokens` into the residuals of the batch buffer.
    fn embed_batch(
        &self,
        shared: &Mimo2GpuShared,
        batch: &BatchOps,
        tokens: &[u32],
        start_pos: usize,
    ) {
        let (cfg, device, queue) = (&shared.cfg, &shared.device, &shared.queue);
        let len = tokens.len();
        write_bytes(queue, &batch.tokens, 0, bytemuck::cast_slice(tokens));
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mimo2-batch-embed"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("mimo2-batch-embed-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shared.pipelines.embed_batch);
                pass.set_bind_group(0, &batch.embed_bg, &[]);
                pass.dispatch_workgroups((cfg.n_embd as u32).div_ceil(256), len as u32, 1);
            }
            queue.submit(Some(encoder.finish()));
        }
        // These writes take effect after the embedding pass.
        for i in 0..len {
            if let Some(row) = self.images.row(start_pos + i) {
                let at = batch.layout.h as usize + i * cfg.n_embd;
                queue.write_buffer(&batch.act, at as u64 * 4, bytemuck::cast_slice(row));
            }
        }
    }

    /// Logits of the token whose residual is at byte `offset` of `residuals`.
    fn batch_logits(
        &mut self,
        shared: &Arc<Mimo2GpuShared>,
        exec: &mut GpuExecState,
        residuals: &wgpu::Buffer,
        offset: u64,
    ) -> Result<Vec<f32>, EngineError> {
        let (cfg, device, queue) = (&shared.cfg, &shared.device, &shared.queue);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mimo2-batch-head"),
        });
        encoder.copy_buffer_to_buffer(
            residuals,
            offset,
            &shared.act,
            shared.act_layout.h as u64 * 4,
            cfg.n_embd as u64 * 4,
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mimo2-batch-head-pass"),
                timestamp_writes: None,
            });
            if let Some(norm) = shared.output_norm.as_ref() {
                pass.set_pipeline(&shared.pipelines.rmsnorm);
                pass.set_bind_group(0, &norm.bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            if let Some(head) = shared.head.as_ref() {
                encode_gemv(&mut pass, shared, head);
            }
        }
        queue.submit(Some(encoder.finish()));
        let values = read_act_f32(shared, exec, shared.act_layout.logits, cfg.n_vocab)?;
        self.logits.copy_from_slice(&values);
        Ok(values)
    }

    fn execute_prefill_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        want_last_logits: bool,
    ) -> Result<PrefillChunkOut, EngineError> {
        let len = tokens.len();
        let shared = Arc::clone(&self.shared);
        if shared.batch.is_none() || len == 0 || len > self.batch_tokens() {
            return Err(gpu_err("invalid batched prefill chunk"));
        }
        if start_pos != self.pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        let cfg = &shared.cfg;
        let device = &shared.device;
        let queue = &shared.queue;
        let batch = shared.batch.as_ref().unwrap();
        let raw = shared
            .raw
            .as_ref()
            .ok_or_else(|| gpu_err("batched prefill requires raw expert support"))?;
        let mut exec = shared.exec.lock().unwrap_or_else(|p| p.into_inner());

        if let Some(host) = shared.host.as_ref() {
            host.begin_pass();
        }
        let _awake = shared.awake.as_ref().map(GpuKeepAwake::hold);
        exec.cpu_experts.clear();

        self.embed_batch(&shared, batch, tokens, start_pos);

        for layer in 0..self.layers {
            let sl = &shared.layers_data[layer];
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mimo2-batch-layer"),
            });
            self.encode_batch_layer(&shared, batch, &mut encoder, layer, start_pos, len, false)?;
            if let (true, Some(host)) = (sl.is_moe, shared.host.as_ref()) {
                let inputs = read_routed_inputs(
                    &shared,
                    &mut exec,
                    encoder,
                    RoutedSource {
                        act: &batch.act,
                        router: batch.layout.router,
                        normed: batch.layout.normed,
                    },
                    layer,
                    len,
                )?;
                host_batch_experts(&shared, &mut exec, host, layer, batch, &inputs, len)?;
                continue;
            }
            queue.submit(Some(encoder.finish()));
            if sl.is_moe {
                let ids = read_buffer_u32(
                    &shared,
                    &mut exec,
                    &batch.route_ids,
                    0,
                    len * cfg.n_expert_used,
                )?;
                self.execute_batch_moe_waves(
                    &shared,
                    &mut exec,
                    layer,
                    &raw.active,
                    &batch,
                    &ids,
                    len,
                )?;
            }
        }

        if self.layers == shared.cfg.text_layers {
            let logits = if want_last_logits {
                let last_off = (batch.layout.h as u64 + (len - 1) as u64 * cfg.n_embd as u64) * 4;
                Some(self.batch_logits(&shared, &mut exec, &batch.act, last_off)?)
            } else {
                None
            };
            self.pos = start_pos + len;
            self.tokens.extend_from_slice(tokens);
            Ok(PrefillChunkOut::Full(logits))
        } else {
            let flat = read_buffer_f32(
                &shared,
                &mut exec,
                &batch.act,
                batch.layout.h as u64 * 4,
                len * cfg.n_embd,
            )?;
            let mut hidden = Vec::with_capacity(len);
            for chunk in flat.chunks(cfg.n_embd) {
                hidden.push(chunk.to_vec());
            }
            self.pos = start_pos + len;
            self.tokens.extend_from_slice(tokens);
            Ok(PrefillChunkOut::Hybrid(hidden))
        }
    }

    /// Prompt tokens per [`Self::execute_long_chunk`], if the model allows it.
    fn long_chunk_tokens(&self) -> Option<usize> {
        let shared = &self.shared;
        let host = shared.host.as_ref()?;
        let whole = shared.batch.is_some() && self.layers == shared.cfg.text_layers;
        whole.then(|| host.prompt_chunk_tokens())
    }

    /// Tokens per [`Self::execute_long_chunk`] that there is memory for.
    fn long_chunk_fits(&self) -> Option<usize> {
        let shared = &self.shared;
        let host = shared.host.as_ref()?;
        let mut exec = shared.exec.lock().unwrap_or_else(|p| p.into_inner());
        let new = |tokens| LongChunk::new(shared, host, tokens);
        let long = exec
            .long
            .get(FEWEST_LONG_TOKENS, host.prompt_chunk_tokens(), new)?;
        Some(long.tokens)
    }

    /// Keep a copy of the state at `pos` when the next prompt passes it, as
    /// [`Self::checkpoint`] does at the current position. Returns whether the
    /// runner is able to.
    pub fn checkpoint_at(&mut self, pos: usize) -> bool {
        let able = self.long_chunk_tokens().is_some();
        self.mark = able.then_some(pos);
        able
    }

    /// Process a chunk of the prompt layer by layer. The GPU takes its part of a
    /// layer in small batches; the experts of the layer then run once for the
    /// whole chunk, so that their weights are read from disk and memory and
    /// decoded once for all tokens that need them.
    ///
    /// When the request is cancelled midway, the position stays behind the end of
    /// the chunk and there are no logits.
    fn execute_long_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        want_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let (device, queue) = (&shared.device, &shared.queue);
        let (Some(batch), Some(host)) = (shared.batch.as_ref(), shared.host.as_ref()) else {
            return Err(gpu_err("long prefill chunks need the host expert tier"));
        };
        let mut exec = shared.exec.lock().unwrap_or_else(|p| p.into_inner());
        let OnDemand::Ready(mut long) = std::mem::take(&mut exec.long) else {
            return Err(gpu_err("no buffers for long prefill chunks"));
        };
        let _awake = shared.awake.as_ref().map(GpuKeepAwake::hold);
        host.begin_scan();
        exec.cpu_experts.clear();

        let row = cfg.n_embd as u64 * 4;
        let router_row = cfg.n_expert as u64 * 4;
        let step = self.batch_tokens();
        // A checkpoint within the chunk needs a batch that ends there.
        let mark = self.mark.and_then(|mark| mark.checked_sub(start_pos));
        let mark = mark.filter(|mark| (1..tokens.len()).contains(mark));
        if mark.is_some() {
            self.mark = None;
        }
        let mut parts: Vec<(usize, usize)> = Vec::new();
        for (from, to) in [(0, mark.unwrap_or(0)), (mark.unwrap_or(0), tokens.len())] {
            let starts = (from..to).step_by(step);
            parts.extend(starts.map(|at| (at, step.min(to - at))));
        }
        let mut checkpoints = std::mem::take(&mut self.checkpoints);
        checkpoints.forget_after(start_pos);
        let copies = mark.and_then(|mark| {
            let state = self.sliding_layers();
            checkpoints.begin(device, queue, start_pos + mark, &state, Marks::default())
        });
        let mut copies = copies.unwrap_or_default().iter();
        let new_encoder = || {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mimo2-long-chunk"),
            })
        };
        let residuals = batch.layout.h as u64 * 4;
        write_bytes(
            queue,
            &batch.route_weights,
            0,
            bytemuck::cast_slice(&vec![1.0f32; step]),
        );
        for &(at, len) in &parts {
            self.embed_batch(&shared, batch, &tokens[at..at + len], start_pos + at);
            let mut encoder = new_encoder();
            let to = at as u64 * row;
            encoder.copy_buffer_to_buffer(
                &batch.act,
                residuals,
                &long.hidden,
                to,
                len as u64 * row,
            );
            queue.submit(Some(encoder.finish()));
        }
        // Add the expert sums of the previous layer to the residuals.
        let load = |encoder: &mut wgpu::CommandEncoder,
                    long: &LongChunk,
                    at: usize,
                    len: usize,
                    sums: bool| {
            let (from, bytes) = (at as u64 * row, len as u64 * row);
            encoder.copy_buffer_to_buffer(&long.hidden, from, &batch.act, residuals, bytes);
            if !sums {
                return;
            }
            encoder.copy_buffer_to_buffer(long.stream.sums(), from, &batch.moe_tmp, 0, bytes);
            write_param(
                queue,
                &batch.raw.combine.param,
                &CombineBatchParams {
                    n: cfg.n_embd as u32,
                    res_off: batch.layout.h,
                    tmp_stride: cfg.n_embd as u32,
                    topk: 1,
                    token_start: 0,
                    wave_tokens: len as u32,
                    _p0: 0,
                    _p1: 0,
                },
            );
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mimo2-long-experts"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shared.pipelines.combine_batch);
            pass.set_bind_group(0, &batch.raw.combine.bg, &[]);
            pass.dispatch_workgroups((cfg.n_embd as u32).div_ceil(256), len as u32, 1);
        };
        let mut sums = false;
        // Experts that the previous layer needed.
        let mut needed = 0;
        for layer in 0..self.layers {
            if crate::cancel::requested() {
                // Sliding windows have lost what the chunk has overwritten.
                checkpoints.forget_after(start_pos);
                self.checkpoints = checkpoints;
                exec.long = OnDemand::Ready(long);
                drop(exec);
                self.pos = start_pos + tokens.len();
                self.tokens.extend_from_slice(tokens);
                self.wind_back(start_pos);
                return Ok(None);
            }
            let moe = shared.layers_data[layer].is_moe;
            if moe {
                // The disk works while the GPU does.
                host.prefetch_scan(layer, needed);
            }
            let copy = shared.cfg.is_swa(layer).then(|| copies.next()).flatten();
            for &(at, len) in &parts {
                let mut encoder = new_encoder();
                load(&mut encoder, &long, at, len, sums);
                let pos = start_pos + at;
                self.encode_batch_layer(&shared, batch, &mut encoder, layer, pos, len, true)?;
                let (first, count) = (at as u64, len as u64);
                let act = &batch.act;
                encoder.copy_buffer_to_buffer(
                    act,
                    residuals,
                    &long.hidden,
                    first * row,
                    count * row,
                );
                if moe {
                    let router = batch.layout.router as u64 * 4;
                    let to = first * router_row;
                    let bytes = count * router_row;
                    encoder.copy_buffer_to_buffer(act, router, &long.readback, to, bytes);
                    let normed = batch.layout.normed as u64 * 4;
                    let to = tokens.len() as u64 * router_row + first * row;
                    encoder.copy_buffer_to_buffer(act, normed, &long.readback, to, count * row);
                    let inputs = long.stream.inputs();
                    encoder.copy_buffer_to_buffer(act, normed, inputs, first * row, count * row);
                }
                if let (Some(copy), true) = (copy, mark == Some(at + len)) {
                    let window = &self.kv[layer];
                    encoder.copy_buffer_to_buffer(window, 0, copy, 0, window.size());
                }
                queue.submit(Some(encoder.finish()));
            }
            sums = moe;
            if moe {
                let inputs = map_routed_inputs(&shared, &long.readback, layer, tokens.len())?;
                let routes = inputs.routes(cfg.n_expert_used);
                needed = long.stream.evaluate(host, layer, &inputs.x, &routes)?;
            }
        }
        let logits = if want_last_logits {
            // Only the last token matters now.
            let last = tokens.len() - 1;
            let mut encoder = new_encoder();
            load(&mut encoder, &long, last, 1, sums);
            queue.submit(Some(encoder.finish()));
            Some(self.batch_logits(&shared, &mut exec, &batch.act, residuals)?)
        } else {
            None
        };
        long.stream.shrink();
        exec.long = OnDemand::Ready(long);
        self.checkpoints = checkpoints;
        self.pos = start_pos + tokens.len();
        self.tokens.extend_from_slice(tokens);
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_batch_moe_waves(
        &self,
        shared: &Arc<Mimo2GpuShared>,
        exec: &mut GpuExecState,
        layer: usize,
        active: &wgpu::Buffer,
        batch: &BatchOps,
        route_ids: &[u32],
        len: usize,
    ) -> Result<(), EngineError> {
        let sl = &shared.layers_data[layer];
        let meta = sl
            .expert_meta
            .as_ref()
            .ok_or_else(|| gpu_err(format!("missing expert metadata for layer {layer}")))?;
        let down_kind = match sl.expert_backend.as_ref() {
            Some(ExpertBackend::Raw { down_kind }) => *down_kind,
            Some(ExpertBackend::F32(_)) => {
                return Err(gpu_err("batched prefill requires raw experts"))
            }
            None => {
                return Err(gpu_err(format!(
                    "layer {layer} is MoE without expert backend"
                )))
            }
        };
        let raw = shared
            .raw
            .as_ref()
            .ok_or_else(|| gpu_err("raw expert ops missing"))?;
        let cfg = &shared.cfg;
        let queue = &shared.queue;
        let device = &shared.device;
        let topk = cfg.n_expert_used;
        let n_expert = cfg.n_expert as u32;
        let active_slots = raw.active_slots as usize;
        let cache_slots = exec.cache.total_slots() as usize;
        let wave_cap = if cache_slots > 0 {
            active_slots.min(cache_slots).max(topk)
        } else {
            active_slots
        };
        let slot_bytes = raw.slot_bytes;
        let stride = slot_bytes as usize;
        let plans = plan_batch_moe_waves(route_ids, len, topk, wave_cap)?;

        for plan in &plans {
            let wlen = plan.t1 - plan.t0;
            let uniq = plan.experts.len();
            let keys: Vec<u32> = plan
                .experts
                .iter()
                .map(|&e| layer as u32 * n_expert + e)
                .collect();
            let initial_hits: Vec<Option<u32>> =
                keys.iter().map(|&key| exec.cache.lookup_hit(key)).collect();
            let top_idx: Vec<usize> = plan.experts.iter().map(|&e| e as usize).collect();
            stage_missing_experts(
                &shared.gguf,
                meta,
                &keys,
                &top_idx,
                &initial_hits,
                &mut exec.staging,
                slot_bytes,
                shared.prefetch,
            )?;
            let mut hit_now = vec![false; uniq];
            let mut slots_for_union = vec![0u32; uniq];
            let mut hit_count = 0u64;
            for i in 0..uniq {
                if initial_hits[i].is_some() {
                    let slot = exec
                        .cache
                        .touch_key(keys[i])
                        .ok_or_else(|| gpu_err("expert cache entry disappeared"))?;
                    slots_for_union[i] = slot;
                    hit_now[i] = true;
                    hit_count += 1;
                }
            }
            let mut miss_count = 0u64;
            for i in 0..uniq {
                if !hit_now[i] {
                    miss_count += 1;
                    if let Some(slot) = exec.cache.commit_miss(keys[i]) {
                        slots_for_union[i] = slot;
                    }
                }
            }
            exec.cache.hits += hit_count;
            exec.cache.misses += miss_count;
            let cache_enabled = exec.cache.total_slots() > 0;
            if miss_count > 0 {
                exec.cache.uploads += miss_count;
                exec.cache.uploaded_bytes += miss_count * slot_bytes;
            }
            let mut slot_bytes_host = Vec::with_capacity(plan.slots.len() * 4);
            for &slot in &plan.slots {
                slot_bytes_host.extend_from_slice(&slot.to_le_bytes());
            }
            write_bytes(queue, &batch.route_slots, 0, &slot_bytes_host);

            let t0u = plan.t0 as u32;
            let gate_params = ExpertParams {
                rows: cfg.n_ff_expert as u32,
                cols: cfg.n_embd as u32,
                in_off: batch.layout.normed + t0u * cfg.n_embd as u32,
                slots_off: 0,
                outputs_off: 0,
                slot_words: raw.slot_words,
                mat_off_words: 0,
                row_words: meta.gate_row_words,
                topk: topk as u32,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            write_param(queue, &batch.raw.experts.gate_up.param, &gate_params);
            let combine_params = CombineBatchParams {
                n: cfg.n_embd as u32,
                res_off: batch.layout.h,
                tmp_stride: cfg.n_embd as u32,
                topk: topk as u32,
                token_start: t0u,
                wave_tokens: wlen as u32,
                _p0: 0,
                _p1: 0,
            };
            write_param(queue, &batch.raw.combine.param, &combine_params);

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mimo2-batch-moe-wave"),
            });
            for i in 0..uniq {
                if hit_now[i] {
                    let (shard, local) = exec.cache.location(slots_for_union[i]);
                    encoder.copy_buffer_to_buffer(
                        &raw.shards[shard as usize],
                        local as u64 * slot_bytes,
                        active,
                        i as u64 * slot_bytes,
                        slot_bytes,
                    );
                } else {
                    let chunk = &exec.staging[i * stride..(i + 1) * stride];
                    queue.write_buffer(active, i as u64 * slot_bytes, chunk);
                    if cache_enabled {
                        let (shard, local) = exec.cache.location(slots_for_union[i]);
                        encoder.copy_buffer_to_buffer(
                            active,
                            i as u64 * slot_bytes,
                            &raw.shards[shard as usize],
                            local as u64 * slot_bytes,
                            slot_bytes,
                        );
                    }
                }
            }
            {
                let pairs = (wlen * topk) as u32;
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("mimo2-batch-raw-experts"),
                    timestamp_writes: None,
                });
                batch
                    .raw
                    .experts
                    .encode(&mut pass, &shared.pipelines, cfg, down_kind, pairs)?;
                pass.set_pipeline(&shared.pipelines.combine_batch);
                pass.set_bind_group(0, &batch.raw.combine.bg, &[]);
                pass.dispatch_workgroups((cfg.n_embd as u32).div_ceil(256), wlen as u32, 1);
            }
            queue.submit(Some(encoder.finish()));
        }
        let _ = batch.batch_max;
        Ok(())
    }

    /// Run the GPU layers on `token` and return the residual-stream hidden
    /// state after layer `layers - 1` (used for the hybrid CPU tail and for
    /// partial GPU runners).
    pub fn forward_hidden(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
        if self.layers == self.shared.cfg.text_layers {
            return Err(gpu_err(
                "full mimo2 GPU runner produces logits; use forward_token or Mimo2HybridRunner for hidden states",
            ));
        }
        if pos != self.pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        let hidden = self.forward_gpu_inner(token, pos, false)?;
        hidden.ok_or_else(|| gpu_err("partial mimo2 GPU runner did not return a hidden state"))
    }

    fn forward_gpu_inner(
        &mut self,
        token: u32,
        pos: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if token as usize >= self.shared.cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        let out = self.execute_gpu_layers(token, pos, want_logits)?;
        self.pos = pos + 1;
        self.tokens.push(token);
        Ok(out)
    }

    fn execute_gpu_layers(
        &mut self,
        token: u32,
        pos: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let mut exec = shared.exec.lock().unwrap_or_else(|p| p.into_inner());
        let device = &shared.device;
        let queue = &shared.queue;
        let cfg = &shared.cfg;
        let act_layout = shared.act_layout;

        if let Some(host) = shared.host.as_ref() {
            host.begin_pass();
        }
        let _awake = shared.awake.as_ref().map(GpuKeepAwake::hold);
        exec.cpu_experts.clear();

        // Embedding, or the row of an image token.
        let image_row = self.images.row(pos);
        match image_row {
            Some(row) => queue.write_buffer(
                &shared.act,
                u64::from(act_layout.h) * 4,
                bytemuck::cast_slice(row),
            ),
            None => write_param(
                queue,
                &shared.embed.param,
                &EmbedParams {
                    token,
                    out_off: act_layout.h,
                    hidden: cfg.n_embd as u32,
                    _p0: 0,
                },
            ),
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mimo2-gpu-token"),
        });
        if image_row.is_none() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mimo2-embed-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(match shared.embed.kind {
                GemvKind::F32 => &shared.pipelines.embed_f32,
                GemvKind::Q8 | GemvKind::Q8Rows4 => &shared.pipelines.embed_q8,
            });
            pass.set_bind_group(0, &shared.embed.bg, &[]);
            pass.dispatch_workgroups((cfg.n_embd as u32).div_ceil(256), 1, 1);
        }

        for layer in 0..self.layers {
            let sl = &shared.layers_data[layer];
            let lr = &self.layer_res[layer];
            let pos_u = pos as u32;
            let start_u = if sl.is_swa {
                pos.saturating_sub(cfg.swa_prev) as u32
            } else {
                0
            };
            let rope_params = RopeParams {
                pos: pos_u,
                n_q_head: cfg.n_head as u32,
                n_kv_head: sl.kv_heads as u32,
                head_dim: cfg.head_dim as u32,
                v_head_dim: cfg.v_head_dim as u32,
                rope_half: (cfg.rope_dim / 2) as u32,
                q_off: act_layout.qkv,
                k_off: act_layout.qkv + sl.q_rows as u32,
                v_off: act_layout.qkv + (sl.q_rows + sl.k_rows) as u32,
                k_cache_off: 0,
                v_cache_off: sl.k_row,
                k_row_stride: sl.kv_row,
                v_row_stride: sl.kv_row,
                value_scale: cfg.value_scale,
                is_ring: if sl.is_swa { 1 } else { 0 },
                span: sl.kv_span,
                inv_off: sl.inv_off,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            write_param(queue, &lr.rope_param, &rope_params);
            let attn_params = AttnParams {
                pos: pos_u,
                start: start_u,
                n_q_head: cfg.n_head as u32,
                n_kv_head: sl.kv_heads as u32,
                group: (cfg.n_head / sl.kv_heads) as u32,
                head_dim: cfg.head_dim as u32,
                v_head_dim: cfg.v_head_dim as u32,
                q_off: act_layout.qkv,
                out_off: act_layout.attn_out,
                scores_off: 0,
                k_cache_off: 0,
                v_cache_off: sl.k_row,
                k_row_stride: sl.kv_row,
                v_row_stride: sl.kv_row,
                score_stride: self.capacity as u32,
                scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                sink_off: sl.sink_off.unwrap_or(u32::MAX),
                is_ring: if sl.is_swa { 1 } else { 0 },
                span: sl.kv_span,
                _p0: 0,
                _p1: 0,
                _p2: 0,
                _p3: 0,
                _p4: 0,
            };
            write_param(queue, &lr.attn_param, &attn_params);

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("mimo2-layer-attn"),
                    timestamp_writes: None,
                });
                // norm1
                pass.set_pipeline(&shared.pipelines.rmsnorm);
                pass.set_bind_group(0, &sl.norm1.bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                // qkv
                encode_gemv(&mut pass, &shared, &sl.qkv);
                // fused RoPE (Q/K) + V scale + KV store
                let total_items = (cfg.n_head * (cfg.rope_dim / 2))
                    + (sl.kv_heads * (cfg.head_dim + cfg.v_head_dim) / 2);
                pass.set_pipeline(&shared.pipelines.rope_fused);
                pass.set_bind_group(0, &lr.rope_bg, &[]);
                pass.dispatch_workgroups((total_items as u32).div_ceil(128), 1, 1);
                // attention
                pass.set_pipeline(&shared.pipelines.attn);
                pass.set_bind_group(0, &lr.attn_bg, &[]);
                pass.dispatch_workgroups(cfg.n_head as u32, 1, 1);
                // attn output projection + residual
                encode_gemv(&mut pass, &shared, &sl.attn_out);
                // ffn norm
                pass.set_pipeline(&shared.pipelines.rmsnorm);
                pass.set_bind_group(0, &sl.norm2.bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                if let Some(dense) = sl.dense.as_ref() {
                    encode_gemv(&mut pass, &shared, &dense.gate);
                    encode_gemv(&mut pass, &shared, &dense.up);
                    pass.set_pipeline(&shared.pipelines.silu_mul);
                    pass.set_bind_group(0, &dense.silu.bg, &[]);
                    pass.dispatch_workgroups(dense.silu.n.div_ceil(256), 1, 1);
                    encode_gemv(&mut pass, &shared, &dense.down);
                }
                if let Some(router) = sl.router.as_ref() {
                    encode_gemv(&mut pass, &shared, router);
                    // The host tier routes on the CPU.
                    if let (Some(route), None) = (sl.route.as_ref(), shared.host.as_ref()) {
                        pass.set_pipeline(&shared.pipelines.route_select);
                        pass.set_bind_group(0, &route.bg, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                }
            }

            let raw_down = match sl.expert_backend.as_ref() {
                Some(ExpertBackend::Raw { down_kind }) => Some(*down_kind),
                _ => None,
            };
            if let (Some(host), Some(down_kind)) = (shared.host.as_ref(), raw_down) {
                let inputs = read_routed_inputs(
                    &shared,
                    &mut exec,
                    encoder,
                    RoutedSource {
                        act: &shared.act,
                        router: act_layout.router,
                        normed: act_layout.normed,
                    },
                    layer,
                    1,
                )?;
                encoder =
                    self.hybrid_experts(&shared, &mut exec, host, layer, down_kind, &inputs)?;
            } else if sl.is_moe {
                // Router ids are read back to address the host-mmap / VRAM
                // cache tiers; selection, tie-break and unbiased normalization
                // already ran on the GPU (weights stay in `expert_w`).
                queue.submit(Some(encoder.finish()));
                let route_ids =
                    read_buffer_u32(&shared, &mut exec, &shared.route_ids, 0, cfg.n_expert_used)?;
                let top_idx: Vec<usize> = route_ids.iter().map(|&v| v as usize).collect();
                encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mimo2-expert-layer"),
                });
                match sl.expert_backend.as_ref() {
                    Some(ExpertBackend::Raw { down_kind }) => {
                        self.encode_raw_experts(
                            &shared,
                            &mut exec,
                            &mut encoder,
                            layer,
                            &top_idx,
                            *down_kind,
                        )?;
                    }
                    Some(ExpertBackend::F32(ops)) => {
                        let sl_silu = shared
                            .expert_silu_op()
                            .ok_or_else(|| gpu_err("missing F32 expert silu op"))?;
                        {
                            let mut pass =
                                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("mimo2-f32-experts"),
                                    timestamp_writes: None,
                                });
                            for (rank, &expert) in top_idx.iter().enumerate() {
                                let gate_op = &ops.gate_ops[rank];
                                let up_op = &ops.up_ops[rank];
                                let down_op = &ops.down_ops[rank];
                                let gate_param = GemvParams {
                                    rows: cfg.n_ff_expert as u32,
                                    cols: cfg.n_embd as u32,
                                    in_off: act_layout.normed,
                                    out_off: act_layout.gate,
                                    res_off: u32::MAX,
                                    row_start: (expert * cfg.n_ff_expert) as u32,
                                    _p0: rank as u32,
                                    _p1: 0,
                                };
                                write_param(queue, &gate_op.param, &gate_param);
                                let up_param = GemvParams {
                                    rows: cfg.n_ff_expert as u32,
                                    cols: cfg.n_embd as u32,
                                    in_off: act_layout.normed,
                                    out_off: act_layout.up,
                                    res_off: u32::MAX,
                                    row_start: (expert * cfg.n_ff_expert) as u32,
                                    _p0: rank as u32,
                                    _p1: 0,
                                };
                                write_param(queue, &up_op.param, &up_param);
                                let down_param = GemvParams {
                                    rows: cfg.n_embd as u32,
                                    cols: cfg.n_ff_expert as u32,
                                    in_off: act_layout.act,
                                    out_off: act_layout.tmp_down,
                                    res_off: u32::MAX,
                                    row_start: (expert * cfg.n_embd) as u32,
                                    _p0: rank as u32,
                                    _p1: 0,
                                };
                                write_param(queue, &down_op.param, &down_param);
                                encode_gemv(&mut pass, &shared, gate_op);
                                encode_gemv(&mut pass, &shared, up_op);
                                pass.set_pipeline(&shared.pipelines.silu_mul);
                                pass.set_bind_group(0, &sl_silu.bg, &[]);
                                pass.dispatch_workgroups(sl_silu.n.div_ceil(256), 1, 1);
                                encode_gemv(&mut pass, &shared, down_op);
                                pass.set_pipeline(&shared.pipelines.scale_add);
                                pass.set_bind_group(0, &shared.scale_add_ops[rank].bg, &[]);
                                pass.dispatch_workgroups((cfg.n_embd as u32).div_ceil(256), 1, 1);
                            }
                        }
                    }
                    None => {
                        return Err(gpu_err(format!(
                            "layer {layer} is MoE without expert metadata"
                        )))
                    }
                }
            }
        }

        if self.layers == shared.cfg.text_layers {
            let want = want_logits;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mimo2-output"),
                timestamp_writes: None,
            });
            if want {
                if let Some(norm) = shared.output_norm.as_ref() {
                    pass.set_pipeline(&shared.pipelines.rmsnorm);
                    pass.set_bind_group(0, &norm.bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                if let Some(head) = shared.head.as_ref() {
                    encode_gemv(&mut pass, &shared, head);
                }
            }
            drop(pass);
            queue.submit(Some(encoder.finish()));
            if want {
                let logits = read_act_f32(&shared, &mut exec, act_layout.logits, cfg.n_vocab)?;
                self.logits.copy_from_slice(&logits);
                promote_experts(&shared, &mut exec)?;
                Ok(None)
            } else {
                // Queue operations are ordered: later `write_buffer` calls and
                // submissions cannot run before this submission completes, so
                // no blocking synchronization is needed when logits are not
                // requested (e.g. sequential prefill fallback).
                Ok(None)
            }
        } else {
            // Partial GPU prefix: finish layers and return the hidden state.
            queue.submit(Some(encoder.finish()));
            let hidden = read_act_f32(&shared, &mut exec, act_layout.h, cfg.n_embd)?;
            Ok(Some(hidden))
        }
    }

    /// Add the routed experts of one decode token to the residual stream:
    /// VRAM-cached experts run on the GPU while the CPU evaluates the others
    /// from the host tier. Returns the encoder for the following work.
    fn hybrid_experts(
        &self,
        shared: &Arc<Mimo2GpuShared>,
        exec: &mut GpuExecState,
        host: &HostExperts,
        layer: usize,
        down_kind: RawDownKind,
        inputs: &RoutedInputs,
    ) -> Result<wgpu::CommandEncoder, EngineError> {
        let cfg = &shared.cfg;
        let queue = &shared.queue;
        let raw = shared
            .raw
            .as_ref()
            .ok_or_else(|| gpu_err("raw expert ops missing"))?;
        host.touch(layer, &inputs.ids);
        let mut weights: Vec<f32> = Vec::with_capacity(inputs.ids.len());
        let mut routes: Vec<RoutedExpert> = Vec::with_capacity(inputs.ids.len());
        let new_encoder = |label| {
            shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        let topk = cfg.n_expert_used;
        // Slots and output indices of the cached experts of each shard.
        let mut cached = vec![(0usize, vec![0u32; 2 * topk]); raw.shards.len()];
        for (&expert, &weight) in inputs.ids.iter().zip(&inputs.weights) {
            let key = expert_key(cfg, layer, expert);
            let Some(slot) = exec.cache.touch_key(key) else {
                exec.cache.misses += 1;
                exec.cpu_experts.push((layer, expert));
                routes.push(RoutedExpert {
                    token: 0,
                    expert,
                    weight,
                });
                continue;
            };
            exec.cache.hits += 1;
            let (shard, local) = exec.cache.location(slot);
            let (count, table) = &mut cached[shard as usize];
            table[*count] = local;
            table[topk + *count] = weights.len() as u32;
            *count += 1;
            weights.push(weight);
        }
        if !weights.is_empty() {
            let table: Vec<u32> = cached
                .iter()
                .flat_map(|(_, table)| table.iter().copied())
                .collect();
            write_bytes(queue, &raw.shard_routes, 0, bytemuck::cast_slice(&table));
            let mut encoder = new_encoder("mimo2-cached-experts");
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("mimo2-cached-experts"),
                    timestamp_writes: None,
                });
                for ((count, _), experts) in cached.iter().zip(&raw.shard_experts) {
                    if *count > 0 {
                        experts.encode(
                            &mut pass,
                            &shared.pipelines,
                            cfg,
                            down_kind,
                            *count as u32,
                        )?;
                    }
                }
            }
            queue.submit(Some(encoder.finish()));
        }
        if !routes.is_empty() {
            exec.cpu_out.resize(cfg.n_embd, 0.0);
            host.evaluate(
                layer,
                &inputs.x,
                &routes,
                &mut exec.cpu_out,
                &mut exec.eval_scratch,
            )?;
            // The CPU sum joins the combine as one more unit-weight expert.
            write_bytes(
                queue,
                &shared.moe_tmp,
                (weights.len() * cfg.n_embd * 4) as u64,
                bytemuck::cast_slice(&exec.cpu_out),
            );
            weights.push(1.0);
        }
        let mut encoder = new_encoder("mimo2-expert-combine");
        write_bytes(queue, &shared.expert_w, 0, bytemuck::cast_slice(&weights));
        write_param(
            queue,
            &raw.combine.param,
            &CombineParams {
                n: cfg.n_embd as u32,
                res_off: shared.act_layout.h,
                tmp_stride: cfg.n_embd as u32,
                topk: weights.len() as u32,
            },
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mimo2-expert-combine"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shared.pipelines.combine);
            pass.set_bind_group(0, &raw.combine.bg, &[]);
            pass.dispatch_workgroups((cfg.n_embd as u32).div_ceil(256), 1, 1);
        }
        Ok(encoder)
    }

    fn encode_raw_experts(
        &self,
        shared: &Arc<Mimo2GpuShared>,
        exec: &mut GpuExecState,
        encoder: &mut wgpu::CommandEncoder,
        layer: usize,
        top_idx: &[usize],
        down_kind: RawDownKind,
    ) -> Result<(), EngineError> {
        let sl = &shared.layers_data[layer];
        let meta = sl
            .expert_meta
            .as_ref()
            .ok_or_else(|| gpu_err(format!("missing expert metadata for layer {layer}")))?;
        let raw = shared
            .raw
            .as_ref()
            .ok_or_else(|| gpu_err("raw expert ops missing"))?;
        let cfg = &shared.cfg;
        let queue = &shared.queue;
        let slot_bytes = raw.slot_bytes;
        let topk = top_idx.len();
        let n_expert = cfg.n_expert as u32;

        let mut keys: Vec<u32> = Vec::with_capacity(topk);
        for &expert in top_idx {
            let key = (layer as u32)
                .checked_mul(n_expert)
                .and_then(|v| v.checked_add(expert as u32))
                .ok_or_else(|| gpu_err("expert cache key overflow"))?;
            keys.push(key);
        }
        // Read-only cache lookup; misses are not published until host staging
        // succeeds (a staging error leaves the LRU/cache untouched).
        let initial_hits: Vec<Option<u32>> =
            keys.iter().map(|&key| exec.cache.lookup_hit(key)).collect();

        stage_missing_experts(
            &shared.gguf,
            meta,
            &keys,
            top_idx,
            &initial_hits,
            &mut exec.staging,
            slot_bytes,
            shared.prefetch,
        )?;

        // Staging succeeded: touch hits first (protecting them from this
        // layer's own miss insertions) and then publish misses/evictions.
        let mut hit_now = vec![false; topk];
        let mut slots_for_rank = vec![0u32; topk];
        let mut hit_count = 0u64;
        for rank in 0..topk {
            if initial_hits[rank].is_some() {
                let slot = exec
                    .cache
                    .touch_key(keys[rank])
                    .ok_or_else(|| gpu_err("expert cache entry disappeared"))?;
                slots_for_rank[rank] = slot;
                hit_now[rank] = true;
                hit_count += 1;
            }
        }
        let mut miss_count = 0u64;
        for rank in 0..topk {
            if !hit_now[rank] {
                miss_count += 1;
                if let Some(slot) = exec.cache.commit_miss(keys[rank]) {
                    slots_for_rank[rank] = slot;
                }
            }
        }
        exec.cache.hits += hit_count;
        exec.cache.misses += miss_count;

        // Upload misses, encode cache <-> active copies.
        let cache_enabled = exec.cache.total_slots() > 0;
        for rank in 0..topk {
            if hit_now[rank] {
                let (shard, local) = exec.cache.location(slots_for_rank[rank]);
                encoder.copy_buffer_to_buffer(
                    &raw.shards[shard as usize],
                    local as u64 * slot_bytes,
                    &raw.active,
                    rank as u64 * slot_bytes,
                    slot_bytes,
                );
            } else {
                let chunk =
                    &exec.staging[rank * slot_bytes as usize..(rank + 1) * slot_bytes as usize];
                queue.write_buffer(&raw.active, rank as u64 * slot_bytes, chunk);
                if cache_enabled {
                    let (shard, local) = exec.cache.location(slots_for_rank[rank]);
                    encoder.copy_buffer_to_buffer(
                        &raw.active,
                        rank as u64 * slot_bytes,
                        &raw.shards[shard as usize],
                        local as u64 * slot_bytes,
                        slot_bytes,
                    );
                }
            }
        }
        if miss_count > 0 {
            exec.cache.uploads += miss_count;
            exec.cache.uploaded_bytes += miss_count * slot_bytes;
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mimo2-raw-experts"),
                timestamp_writes: None,
            });
            raw.experts
                .encode(&mut pass, &shared.pipelines, cfg, down_kind, topk as u32)?;
            // weighted combine + residual
            pass.set_pipeline(&shared.pipelines.combine);
            pass.set_bind_group(0, &raw.combine.bg, &[]);
            pass.dispatch_workgroups((cfg.n_embd as u32).div_ceil(256), 1, 1);
        }
        Ok(())
    }
}

impl Mimo2GpuShared {
    fn expert_silu_op(&self) -> Option<&SiluOp> {
        self.f32_expert_silu.as_ref()
    }
}

fn read_buffer_f32(
    shared: &Arc<Mimo2GpuShared>,
    exec: &mut GpuExecState,
    source: &wgpu::Buffer,
    offset_bytes: u64,
    count: usize,
) -> Result<Vec<f32>, EngineError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if count > exec.readback_elems {
        return Err(gpu_err(format!(
            "readback of {count} floats exceeds staged buffer {}",
            exec.readback_elems
        )));
    }
    let bytes = (count * 4) as u64;
    let mut encoder = shared
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mimo2-readback"),
        });
    encoder.copy_buffer_to_buffer(source, offset_bytes, &exec.readback, 0, bytes);
    shared.queue.submit(Some(encoder.finish()));
    let slice = exec.readback.slice(0..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = shared.device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| gpu_err("readback map callback dropped"))?
        .map_err(|e| gpu_err(format!("readback map failed: {e}")))?;
    let result = {
        let data = slice.get_mapped_range();
        bytemuck::cast_slice::<u8, f32>(&data).to_vec()
    };
    exec.readback.unmap();
    Ok(result)
}

fn encode_gemv_batch<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    shared: &'a Mimo2GpuShared,
    op: &'a GemvOp,
    n_tokens: usize,
    many: bool,
) {
    if many && op.kind == GemvKind::Q8Rows4 && op.rows >= GEMM_MIN_ROWS {
        let rows = op.rows as usize;
        let groups = Groups::of(rows, n_tokens);
        pass.set_pipeline(&shared.pipelines.gemm_q8[groups as usize]);
        pass.set_bind_group(0, &op.bg, &[]);
        let (x, y, z) = groups.grid(n_tokens, rows, 1);
        pass.dispatch_workgroups(x, y, z);
        return;
    }
    let pipeline = match op.kind {
        GemvKind::F32 => &shared.pipelines.gemv_batch_f32,
        GemvKind::Q8 => &shared.pipelines.gemv_batch_q8,
        // Iterates over the tokens itself.
        GemvKind::Q8Rows4 => return encode_gemv(pass, shared, op),
    };
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &op.bg, &[]);
    let gx = op.rows.min(65535).max(1);
    let gy = op.rows.div_ceil(65535).max(1);
    let gz = (n_tokens as u32).div_ceil(4).max(1);
    pass.dispatch_workgroups(gx, gy, gz);
}

fn encode_gemv<'a>(pass: &mut wgpu::ComputePass<'a>, shared: &'a Mimo2GpuShared, op: &'a GemvOp) {
    let pipeline = match op.kind {
        GemvKind::F32 => &shared.pipelines.gemv_f32,
        GemvKind::Q8 => &shared.pipelines.gemv_q8,
        GemvKind::Q8Rows4 => &shared.pipelines.gemv4_q8[gemv4_width(op.rows)],
    };
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &op.bg, &[]);
    let groups = match op.kind {
        GemvKind::Q8Rows4 => op.rows / 4,
        _ => op.rows,
    };
    let gx = groups.min(65535).max(1);
    let gy = groups.div_ceil(65535).max(1);
    pass.dispatch_workgroups(gx, gy, 1);
}

fn read_buffer_u32(
    shared: &Arc<Mimo2GpuShared>,
    exec: &mut GpuExecState,
    source: &wgpu::Buffer,
    offset_bytes: u64,
    count: usize,
) -> Result<Vec<u32>, EngineError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if count > exec.readback_elems {
        return Err(gpu_err(format!(
            "readback of {count} elements exceeds staged buffer {}",
            exec.readback_elems
        )));
    }
    let bytes = (count * 4) as u64;
    let mut encoder = shared
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mimo2-readback"),
        });
    encoder.copy_buffer_to_buffer(source, offset_bytes, &exec.readback, 0, bytes);
    shared.queue.submit(Some(encoder.finish()));
    let slice = exec.readback.slice(0..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = shared.device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| gpu_err("readback map callback dropped"))?
        .map_err(|e| gpu_err(format!("readback map failed: {e}")))?;
    let result = {
        let data = slice.get_mapped_range();
        bytemuck::cast_slice::<u8, u32>(&data).to_vec()
    };
    exec.readback.unmap();
    Ok(result)
}

fn expert_key(cfg: &Mimo2Config, layer: usize, expert: u32) -> u32 {
    (layer * cfg.n_expert) as u32 + expert
}

/// Router logits and expert inputs of a chunk within an activation buffer.
struct RoutedSource<'a> {
    act: &'a wgpu::Buffer,
    router: u32,
    normed: u32,
}

/// Submit `encoder`, read router logits and expert inputs of `tokens` tokens
/// with a single map, and select the experts on the CPU.
fn read_routed_inputs(
    shared: &Mimo2GpuShared,
    exec: &mut GpuExecState,
    mut encoder: wgpu::CommandEncoder,
    from: RoutedSource<'_>,
    layer: usize,
    tokens: usize,
) -> Result<RoutedInputs, EngineError> {
    let cfg = &shared.cfg;
    let logits = tokens * cfg.n_expert;
    let values = tokens * cfg.n_embd;
    let total = logits + values;
    if total > exec.readback_elems {
        return Err(gpu_err(format!(
            "readback of {total} elements exceeds staged buffer {}",
            exec.readback_elems
        )));
    }
    let bytes = |count: usize| (count * 4) as u64;
    let target = &exec.readback;
    encoder.copy_buffer_to_buffer(from.act, from.router as u64 * 4, target, 0, bytes(logits));
    encoder.copy_buffer_to_buffer(
        from.act,
        from.normed as u64 * 4,
        target,
        bytes(logits),
        bytes(values),
    );
    shared.queue.submit(Some(encoder.finish()));
    map_routed_inputs(shared, target, layer, tokens)
}

/// Read the router logits and expert inputs of `tokens` tokens from `target` and
/// select their experts.
fn map_routed_inputs(
    shared: &Mimo2GpuShared,
    target: &wgpu::Buffer,
    layer: usize,
    tokens: usize,
) -> Result<RoutedInputs, EngineError> {
    let cfg = &shared.cfg;
    let bias = shared.aux_layout.bias_off[layer]
        .and_then(|at| {
            let at = at as usize;
            shared.aux_layout.values.get(at..at + cfg.n_expert)
        })
        .ok_or_else(|| gpu_err(format!("missing router bias for layer {layer}")))?;
    let logits = tokens * cfg.n_expert;
    let bytes = ((logits + tokens * cfg.n_embd) * 4) as u64;
    let slice = target.slice(0..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = shared.device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| gpu_err("readback map callback dropped"))?
        .map_err(|e| gpu_err(format!("readback map failed: {e}")))?;
    let inputs = {
        let data = slice.get_mapped_range();
        let floats: &[f32] = bytemuck::cast_slice(&data);
        let topk = cfg.n_expert_used;
        let mut picked = vec![0usize; topk];
        let mut weights = vec![0.0f32; tokens * topk];
        let mut ids = Vec::with_capacity(tokens * topk);
        for (logits, weights) in floats[..logits]
            .chunks_exact(cfg.n_expert)
            .zip(weights.chunks_exact_mut(topk))
        {
            moe_route(logits, bias, topk, &mut picked, weights);
            ids.extend(picked.iter().map(|&expert| expert as u32));
        }
        RoutedInputs {
            ids,
            weights,
            x: floats[logits..].to_vec(),
        }
    };
    target.unmap();
    Ok(inputs)
}

/// Leave the weighted sums of the experts of `len` tokens in `exec.cpu_out`.
fn evaluate_batch(
    shared: &Mimo2GpuShared,
    exec: &mut GpuExecState,
    host: &HostExperts,
    layer: usize,
    inputs: &RoutedInputs,
    len: usize,
) -> Result<(), EngineError> {
    let cfg = &shared.cfg;
    let routes = inputs.routes(cfg.n_expert_used);
    host.touch(layer, &inputs.ids);
    exec.cpu_out.resize(len * cfg.n_embd, 0.0);
    host.evaluate(
        layer,
        &inputs.x,
        &routes,
        &mut exec.cpu_out,
        &mut exec.eval_scratch,
    )
}

/// Evaluate every routed expert of a prefill chunk on the CPU (each expert's
/// rows are read once for all its tokens) and add the sums to the residuals.
fn host_batch_experts(
    shared: &Mimo2GpuShared,
    exec: &mut GpuExecState,
    host: &HostExperts,
    layer: usize,
    batch: &BatchOps,
    inputs: &RoutedInputs,
    len: usize,
) -> Result<(), EngineError> {
    let cfg = &shared.cfg;
    let queue = &shared.queue;
    evaluate_batch(shared, exec, host, layer, inputs, len)?;
    let ones = vec![1.0f32; len];
    write_bytes(queue, &batch.route_weights, 0, bytemuck::cast_slice(&ones));
    write_bytes(
        queue,
        &batch.moe_tmp,
        0,
        bytemuck::cast_slice(&exec.cpu_out),
    );
    write_param(
        queue,
        &batch.raw.combine.param,
        &CombineBatchParams {
            n: cfg.n_embd as u32,
            res_off: batch.layout.h,
            tmp_stride: cfg.n_embd as u32,
            topk: 1,
            token_start: 0,
            wave_tokens: len as u32,
            _p0: 0,
            _p1: 0,
        },
    );
    let mut encoder = shared
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mimo2-batch-host-experts"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mimo2-batch-host-experts"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&shared.pipelines.combine_batch);
        pass.set_bind_group(0, &batch.raw.combine.bg, &[]);
        pass.dispatch_workgroups((cfg.n_embd as u32).div_ceil(256), len as u32, 1);
    }
    queue.submit(Some(encoder.finish()));
    Ok(())
}

/// The VRAM expert cache as the target of host-tier promotions.
struct CachedExperts<'a> {
    shared: &'a Mimo2GpuShared,
    raw: &'a RawOps,
    cache: &'a mut ExpertCache,
}

impl VramExperts for CachedExperts<'_> {
    fn slot_bytes(&self) -> u64 {
        self.raw.slot_bytes
    }

    fn free_slots(&self) -> usize {
        self.cache.free_slots()
    }

    fn cached_keys(&self) -> Vec<u32> {
        self.cache.key_map.keys().copied().collect()
    }

    fn evict(&mut self, key: u32) {
        self.cache.evict(key);
    }

    fn upload(&mut self, key: u32, layer: usize, view: ExpertView<'_>) -> Result<(), EngineError> {
        let meta = self.shared.layers_data[layer]
            .expert_meta
            .as_ref()
            .ok_or_else(|| gpu_err(format!("missing expert metadata for layer {layer}")))?;
        let slot = self
            .cache
            .commit_miss(key)
            .ok_or_else(|| gpu_err("no VRAM slot for a promoted expert"))?;
        let (shard, local) = self.cache.location(slot);
        let packed = std::num::NonZeroU64::new(self.raw.slot_bytes)
            .and_then(|size| {
                self.shared.queue.write_buffer_with(
                    &self.raw.shards[shard as usize],
                    local as u64 * self.raw.slot_bytes,
                    size,
                )
            })
            .ok_or_else(|| gpu_err("cannot stage an expert upload"))
            .and_then(|mut target| {
                pack_expert_slot(&mut target, meta, 0, view.gate, view.up, view.down)
            });
        if packed.is_err() {
            self.cache.evict(key);
            return packed;
        }
        self.cache.uploads += 1;
        self.cache.uploaded_bytes += self.raw.slot_bytes;
        Ok(())
    }
}

/// Move the most used experts this pass computed on the CPU into VRAM.
fn promote_experts(shared: &Mimo2GpuShared, exec: &mut GpuExecState) -> Result<(), EngineError> {
    let (Some(host), Some(raw)) = (shared.host.as_ref(), shared.raw.as_ref()) else {
        return Ok(());
    };
    let computed: Vec<u32> = exec
        .cpu_experts
        .iter()
        .map(|&(layer, expert)| expert_key(&shared.cfg, layer, expert))
        .collect();
    host.promote(
        &computed,
        &mut CachedExperts {
            shared,
            raw,
            cache: &mut exec.cache,
        },
    )
}

fn read_act_f32(
    shared: &Arc<Mimo2GpuShared>,
    exec: &mut GpuExecState,
    offset: u32,
    count: usize,
) -> Result<Vec<f32>, EngineError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if count > exec.readback_elems {
        return Err(gpu_err(format!(
            "readback of {count} floats exceeds staged buffer {}",
            exec.readback_elems
        )));
    }
    let bytes = (count * 4) as u64;
    let mut encoder = shared
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mimo2-readback"),
        });
    encoder.copy_buffer_to_buffer(&shared.act, offset as u64 * 4, &exec.readback, 0, bytes);
    shared.queue.submit(Some(encoder.finish()));
    let slice = exec.readback.slice(0..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = shared.device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| gpu_err("readback map callback dropped"))?
        .map_err(|e| gpu_err(format!("readback map failed: {e}")))?;
    let result = {
        let data = slice.get_mapped_range();
        bytemuck::cast_slice::<u8, f32>(&data).to_vec()
    };
    exec.readback.unmap();
    Ok(result)
}

/// Host-materialize the missed experts of one routed wave into `staging`
/// (streaming mode, i.e. without a host tier). Pure with respect to the expert
/// cache: callers publish/evict cache entries only after this returns `Ok`.
#[allow(clippy::too_many_arguments)]
fn stage_missing_experts(
    gguf: &GgufFile,
    meta: &ExpertLayerMeta,
    keys: &[u32],
    top_idx: &[usize],
    initial_hits: &[Option<u32>],
    staging: &mut [u8],
    slot_bytes: u64,
    prefetch: bool,
) -> Result<(), EngineError> {
    let topk = top_idx.len();
    if keys.len() < topk || initial_hits.len() < topk {
        return Err(gpu_err("expert staging key/hit arrays are truncated"));
    }
    if staging.is_empty() {
        if initial_hits.iter().any(|hit| hit.is_none()) {
            return Err(gpu_err("expert staging buffer is missing for a cache miss"));
        }
        return Ok(());
    }
    let stride = slot_bytes as usize;
    if staging.len() < topk.saturating_mul(stride) {
        return Err(gpu_err(format!(
            "expert staging slab has {} bytes, needs {} for {topk} slots",
            staging.len(),
            topk.saturating_mul(stride)
        )));
    }
    let mut to_pack = vec![false; topk];
    for rank in 0..topk {
        to_pack[rank] = initial_hits[rank].is_none();
    }
    if prefetch {
        use rayon::prelude::*;
        let trio = (
            meta.gate_name.as_str(),
            meta.up_name.as_str(),
            meta.down_name.as_str(),
        );
        let results: Result<Vec<()>, EngineError> = staging
            .par_chunks_mut(stride)
            .take(topk)
            .enumerate()
            .map(|(rank, chunk)| {
                if !to_pack[rank] {
                    return Ok(());
                }
                let expert = top_idx[rank];
                let gate_bytes = gguf.tensor_bytes(trio.0)?;
                let up_bytes = gguf.tensor_bytes(trio.1)?;
                let down_bytes = gguf.tensor_bytes(trio.2)?;
                pack_expert_slot(chunk, meta, expert, gate_bytes, up_bytes, down_bytes)
            })
            .collect();
        results?;
    } else {
        let gate_bytes = gguf.tensor_bytes(&meta.gate_name)?;
        let up_bytes = gguf.tensor_bytes(&meta.up_name)?;
        let down_bytes = gguf.tensor_bytes(&meta.down_name)?;
        for (rank, chunk) in staging.chunks_mut(stride).take(topk).enumerate() {
            if to_pack[rank] {
                pack_expert_slot(chunk, meta, top_idx[rank], gate_bytes, up_bytes, down_bytes)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn pack_expert_slot(
    dst: &mut [u8],
    meta: &ExpertLayerMeta,
    expert: usize,
    gate_bytes: &[u8],
    up_bytes: &[u8],
    down_bytes: &[u8],
) -> Result<(), EngineError> {
    let gate_row_w = meta.gate_row_words as usize;
    let gate_region = meta.gate_rows * gate_row_w * 4;
    let down_row_w = meta.down_row_words as usize;
    let down_region_start = gate_region * 2;
    let down_region = meta.down_rows * down_row_w * 4;
    if dst.len() < down_region_start + down_region {
        return Err(gpu_err("expert staging slot too small"));
    }
    dst[..down_region_start + down_region].fill(0);
    let copy_matrix = |dst: &mut [u8],
                       src: &[u8],
                       expert: usize,
                       per_expert: u64,
                       rows: usize,
                       row_bytes: usize,
                       row_words: u32|
     -> Result<(), EngineError> {
        let start = expert as u64 * per_expert;
        let end = start + per_expert;
        if end > src.len() as u64 {
            return Err(gpu_err(format!(
                "expert {expert} slice {start}..{end} exceeds tensor bytes {}",
                src.len()
            )));
        }
        let src = &src[start as usize..end as usize];
        let row_stride = row_words as usize * 4;
        if row_stride == row_bytes {
            if dst.len() < src.len() {
                return Err(gpu_err("expert staging slot truncated"));
            }
            dst[..src.len()].copy_from_slice(src);
        } else {
            for r in 0..rows {
                let s0 = r * row_bytes;
                let d0 = r * row_stride;
                dst[d0..d0 + row_bytes].copy_from_slice(&src[s0..s0 + row_bytes]);
            }
        }
        Ok(())
    };
    copy_matrix(
        &mut dst[..gate_region],
        gate_bytes,
        expert,
        meta.gate_per_expert_bytes,
        meta.gate_rows,
        meta.gate_row_bytes,
        meta.gate_row_words,
    )?;
    copy_matrix(
        &mut dst[gate_region..down_region_start],
        up_bytes,
        expert,
        meta.up_per_expert_bytes,
        meta.gate_rows,
        meta.gate_row_bytes,
        meta.gate_row_words,
    )?;
    copy_matrix(
        &mut dst[down_region_start..down_region_start + down_region],
        down_bytes,
        expert,
        meta.down_per_expert_bytes,
        meta.down_rows,
        meta.down_row_bytes,
        meta.down_row_words,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Planning helper (used by Engine for --gpu-layers auto)
// ---------------------------------------------------------------------------

pub(crate) fn plan_mimo2_gpu_prefix_layers(
    gguf: &GgufFile,
    cfg: &Mimo2Config,
    capacity: usize,
    slots: usize,
    budget_mib: u64,
    explicit_cache_bytes: Option<u64>,
    kv_buffer_limit: u64,
) -> Result<usize, EngineError> {
    let slots = slots.max(1);
    let budget_bytes = budget_bytes_from_mib(budget_mib)?;
    let allowed = budget_bytes
        .saturating_mul(100)
        .checked_div(100 + VRAM_HEADROOM_PERCENT)
        .unwrap_or(0);
    for layers in (1..=cfg.text_layers).rev() {
        if mimo2_gpu_kv_layer_bytes(cfg, layers - 1, capacity) > kv_buffer_limit {
            continue;
        }
        let bytes = estimate_fixed_bytes(gguf, cfg, capacity, slots, layers)?;
        let total = bytes.saturating_add(explicit_cache_bytes.unwrap_or(0));
        if total <= allowed {
            return Ok(layers);
        }
    }
    if let Some(cache_bytes) = explicit_cache_bytes {
        return Err(gpu_err(format!(
            "mimo2 auto GPU planner: no 1..={} layer prefix fits the {} MiB VRAM budget (after {}% headroom, {} slot(s), KV binding limit {} MiB) with the requested expert cache ({} MiB); lower --ctx-size/--moe-expert-cache-mib, use --gpu-layers 0, or raise --vram-budget-mib",
            cfg.text_layers,
            budget_mib,
            VRAM_HEADROOM_PERCENT,
            slots,
            kv_buffer_limit / MIB,
            cache_bytes / MIB
        )));
    }
    Ok(0)
}

fn estimate_fixed_bytes(
    gguf: &GgufFile,
    cfg: &Mimo2Config,
    capacity: usize,
    slots: usize,
    layers: usize,
) -> Result<u64, EngineError> {
    let slots = slots.max(1) as u64;
    let mut dense = 0u64;
    dense += tensor_bytes_for(gguf, "token_embd.weight")?;
    if layers == cfg.text_layers {
        dense += tensor_bytes_for(gguf, "output.weight")?;
    }
    let mut f32_expert = 0u64;
    for layer in 0..layers {
        let p = format!("blk.{layer}.");
        dense += tensor_bytes_for(gguf, &format!("{p}attn_qkv.weight"))?;
        dense += tensor_bytes_for(gguf, &format!("{p}attn_output.weight"))?;
        if cfg.is_moe(layer) {
            dense += tensor_bytes_for(gguf, &format!("{p}ffn_gate_inp.weight"))?;
            let gate = gguf.tensor(&format!("{p}ffn_gate_exps.weight")).unwrap();
            let up = gguf.tensor(&format!("{p}ffn_up_exps.weight")).unwrap();
            let down = gguf.tensor(&format!("{p}ffn_down_exps.weight")).unwrap();
            if gate.ty == GgmlType::F32 && up.ty == GgmlType::F32 && down.ty == GgmlType::F32 {
                f32_expert += gate.byte_len + up.byte_len + down.byte_len;
            }
        } else {
            dense += tensor_bytes_for(gguf, &format!("{p}ffn_gate.weight"))?;
            dense += tensor_bytes_for(gguf, &format!("{p}ffn_up.weight"))?;
            dense += tensor_bytes_for(gguf, &format!("{p}ffn_down.weight"))?;
        }
    }
    let act_layout = ActLayout::new(cfg)?;
    let act_bytes = act_layout.total_floats as u64 * 4;
    let scores_bytes = (cfg.n_head as u64) * (capacity as u64) * 4;
    let topk = cfg.n_expert_used.max(1);
    let moe_act_bytes = (topk * cfg.n_ff_expert) as u64 * 4;
    let moe_tmp_bytes = (topk * cfg.n_embd) as u64 * 4;
    let aux_bytes = aux_float_count(cfg, layers)?
        .checked_mul(4)
        .ok_or_else(|| gpu_err("aux byte estimate overflow"))?;
    let kv_bytes = mimo2_gpu_kv_layers_bytes(cfg, capacity, 0, layers).saturating_mul(slots);
    let raw_layout = raw_slot_layout(gguf, cfg, layers)?;
    let all_moe_raw = raw_layout
        .as_ref()
        .map(|l| l.raw_layer_count == l.moe_layer_count)
        .unwrap_or(false);
    let batch_enabled = all_moe_raw && DEFAULT_MIMO2_PREFILL_CHUNK > 1;
    let active_slots = if batch_enabled {
        topk.saturating_mul(2).max(topk)
    } else {
        topk
    };
    let active_bytes = raw_layout
        .as_ref()
        .map(|l| l.slot_bytes * active_slots as u64)
        .unwrap_or(0);
    let batch_extra_bytes = if batch_enabled {
        batch_buffer_bytes(cfg, capacity, layers, DEFAULT_MIMO2_PREFILL_CHUNK, topk)?
    } else {
        0
    };
    Ok(dense
        + f32_expert
        + kv_bytes
        + align_up_u64(act_bytes, 256)
        + align_up_u64(scores_bytes, 256)
        + align_up_u64(moe_act_bytes, 256)
        + align_up_u64(moe_tmp_bytes, 256)
        + align_up_u64(aux_bytes, 256)
        + align_up_u64(active_bytes, 256)
        + batch_extra_bytes
        + 2 * MIB)
}

// ---------------------------------------------------------------------------
// Hybrid runner: GPU prefix + CPU tail
// ---------------------------------------------------------------------------

pub struct Mimo2HybridRunner {
    gpu: Mimo2GpuRunner,
    cpu: Mimo2Runner,
    split: usize,
    capacity: usize,
}

impl Mimo2HybridRunner {
    /// Copies of the conversation.
    pub(crate) fn keeps<R>(&mut self, then: impl FnOnce(&mut dyn Keeps) -> R) -> R {
        then(&mut Both(
            &mut Vram(&mut self.gpu),
            &mut Memory(&mut self.cpu),
        ))
    }

    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: Mimo2Config,
        capacity: usize,
        gpu_layers: usize,
        vram_budget_mib: Option<u64>,
        expert_cache_mib: Option<u64>,
    ) -> Result<Self, EngineError> {
        Self::new_with_options(
            gguf,
            cfg,
            capacity,
            gpu_layers,
            Mimo2GpuOptions {
                vram_budget_mib,
                expert_cache_mib,
                ..Mimo2GpuOptions::default()
            },
        )
    }

    pub fn new_with_options(
        gguf: Arc<GgufFile>,
        cfg: Mimo2Config,
        capacity: usize,
        gpu_layers: usize,
        options: Mimo2GpuOptions,
    ) -> Result<Self, EngineError> {
        let split = gpu_layers;
        if split == 0 || split >= cfg.text_layers {
            return Err(gpu_err(format!(
                "hybrid GPU layer count {split} must be in 1..{}",
                cfg.text_layers
            )));
        }
        let budget_mib = options.vram_budget_mib.unwrap_or_else(|| {
            crate::gpu_memory::default_vram_budget_mib(DEFAULT_VRAM_BUDGET_MIB, options.low_memory)
        });
        let prefetch = options.fast_path != MoeFastPath::Off;
        let cpu = Mimo2Runner::new(Arc::clone(&gguf), cfg.clone(), capacity)?;
        let cpu_kv_bytes = cpu.state_bytes_from_layer(capacity, split);
        let prefill_chunk = options.prefill_chunk.unwrap_or(if options.low_memory {
            crate::mimo2::LOW_MEMORY_PREFILL_CHUNK
        } else {
            DEFAULT_MIMO2_PREFILL_CHUNK
        });
        let shared = Mimo2GpuShared::new(
            gguf,
            cfg.clone(),
            capacity,
            1,
            split,
            budget_mib,
            options.expert_cache_mib,
            prefetch,
            cpu_kv_bytes,
            options.max_cache_slots,
            options.shard_slot_limit,
            options.host_expert_cache_mib,
            prefill_chunk,
            options.low_memory,
        )?;
        let gpu = shared.create_runner()?;
        Ok(Self {
            gpu,
            cpu,
            split,
            capacity,
        })
    }

    pub(crate) fn from_parts(
        gpu: Mimo2GpuRunner,
        cpu: Mimo2Runner,
        split: usize,
        capacity: usize,
    ) -> Self {
        Self {
            gpu,
            cpu,
            split,
            capacity,
        }
    }

    pub fn reset(&mut self) {
        self.gpu.reset();
        self.cpu.reset();
    }

    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.position() {
            return Err(gpu_err(format!(
                "hybrid rewind position {pos} exceeds current position {}",
                self.position()
            )));
        }
        if pos == self.position() {
            return Ok(());
        }
        let tokens: Vec<u32> = self
            .cpu
            .tokens_snapshot()
            .get(..pos)
            .ok_or_else(|| {
                gpu_err(format!(
                    "hybrid rewind prefix of {pos} tokens is unavailable"
                ))
            })?
            .to_vec();
        let mut images = std::mem::take(&mut self.gpu.images);
        images.truncate(pos);
        self.reset();
        self.gpu.images = images;
        for (i, &token) in tokens.iter().enumerate() {
            if let Err(error) = self.forward_inner(token, i, false) {
                self.reset();
                return Err(error);
            }
        }
        Ok(())
    }

    pub fn position(&self) -> usize {
        self.gpu.position()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn config(&self) -> &Mimo2Config {
        self.gpu.config()
    }

    /// Make room for `capacity` positions, keeping the current sequence.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity == self.capacity || capacity < self.position() {
            return Ok(());
        }
        self.capacity = self.capacity.min(capacity);
        self.cpu.resize(capacity)?;
        self.gpu.resize(capacity)?;
        self.capacity = capacity;
        Ok(())
    }

    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F32
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f16 on the GPU, f32 on the CPU"
    }

    pub fn kv_bytes(&self) -> usize {
        self.kv_bytes_at(self.capacity)
    }

    /// Exact per-slot hybrid KV bytes at `capacity`: GPU prefix KV + CPU-tail
    /// KV (`min(capacity, swa_span)` sliding rings on both tiers).
    pub fn kv_bytes_at(&self, capacity: usize) -> usize {
        self.gpu_kv_bytes_at(capacity)
            .saturating_add(self.cpu_kv_bytes_at(capacity))
    }

    pub fn gpu_kv_bytes_at(&self, capacity: usize) -> usize {
        self.gpu.kv_bytes_at(capacity)
    }

    pub fn cpu_kv_bytes_at(&self, capacity: usize) -> usize {
        self.cpu.state_bytes_from_layer(capacity, self.split)
    }

    pub fn logits(&self) -> &[f32] {
        self.cpu.logits()
    }

    /// Static GPU/hybrid layout summary for `ModelInfo.mimo2_gpu`.
    pub fn summary(&self) -> Mimo2GpuSummary {
        self.gpu.summary()
    }

    pub fn expert_cache_stats(&self) -> Mimo2ExpertCacheStats {
        self.gpu.expert_cache_stats()
    }

    fn forward_inner(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        if self.gpu.position() != pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {pos}, runner is at {}",
                self.gpu.position()
            )));
        }
        if self.cpu.position() != pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {pos}, cpu runner is at {}",
                self.cpu.position()
            )));
        }
        if token as usize >= self.gpu.config().n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        let hidden = match self.gpu.forward_hidden(token, pos) {
            Ok(hidden) => hidden,
            Err(error) => {
                self.reset();
                return Err(error);
            }
        };
        if let Err(error) =
            self.cpu
                .forward_tail_from_hidden(hidden, token, pos, self.split, need_logits)
        {
            // Both tiers must stay in lockstep on a CPU-tail failure.
            self.reset();
            return Err(error);
        }
        Ok(())
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if pos != self.gpu.position() {
            return Err(gpu_err(format!(
                "position mismatch: expected {pos}, runner is at {}",
                self.gpu.position()
            )));
        }
        self.forward_inner(token, pos, true)?;
        Ok(self.cpu.logits())
    }

    /// Start a prompt whose image tokens take `embeds` for their embeddings.
    pub fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
        embeds: &[(usize, &[f32])],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != 0 || self.position() != 0 {
            return Err(EngineError::Inference(
                "mimo2 images need a prompt that starts at position 0".into(),
            ));
        }
        self.gpu.images = PromptImages::new(embeds, &[], self.gpu.config().n_embd)?;
        self.prefill_batch(tokens, start_pos, need_last_logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != self.gpu.position() {
            return Err(gpu_err(format!(
                "position mismatch: expected {start_pos}, runner is at {}",
                self.gpu.position()
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(gpu_err("prefill of zero tokens cannot produce logits"));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| gpu_err("position overflow"))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        if self.gpu.shared.batch.is_some() && tokens.len() > 1 {
            let chunk_size = self.gpu.batch_tokens();
            let mut offset = 0usize;
            while offset < tokens.len() {
                let chunk_end = (offset + chunk_size).min(tokens.len());
                let chunk = &tokens[offset..chunk_end];
                for &token in chunk {
                    if token as usize >= self.gpu.config().n_vocab {
                        self.reset();
                        return Err(EngineError::InvalidToken(token));
                    }
                }
                let hidden = match self.gpu.prefill_hidden_chunk(chunk, start_pos + offset) {
                    Ok(hidden) => hidden,
                    Err(error) => {
                        self.reset();
                        return Err(error);
                    }
                };
                for (i, (&tok, h)) in chunk.iter().zip(hidden.into_iter()).enumerate() {
                    let pos = start_pos + offset + i;
                    let want = need_last_logits && offset + i + 1 == tokens.len();
                    if let Err(error) = self
                        .cpu
                        .forward_tail_from_hidden(h, tok, pos, self.split, want)
                    {
                        self.reset();
                        return Err(error);
                    }
                }
                offset = chunk_end;
            }
            return Ok(if need_last_logits {
                Some(self.cpu.logits().to_vec())
            } else {
                None
            });
        }
        for (i, &token) in tokens.iter().enumerate() {
            let want = need_last_logits && i + 1 == tokens.len();
            self.forward_inner(token, start_pos + i, want)?;
        }
        Ok(if need_last_logits {
            Some(self.cpu.logits().to_vec())
        } else {
            None
        })
    }
}

// Re-export helpers used by engine integration.
pub(crate) fn mimo2_gpu_storage_limit() -> Result<u64, EngineError> {
    #[cfg(test)]
    {
        let (_, device, _) = crate::gpu::test_shared_device().map_err(gpu_err)?;
        let limits = device.limits();
        return Ok(limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size as u64));
    }
    #[cfg(not(test))]
    {
        crate::gpu::adapter_storage_limit().map_err(gpu_err)
    }
}

pub(crate) fn mimo2_gpu_plan_layers(
    gguf: &GgufFile,
    cfg: &Mimo2Config,
    capacity: usize,
    slots: usize,
    budget_mib: u64,
    explicit_cache_bytes: Option<u64>,
    kv_buffer_limit: u64,
) -> Result<usize, EngineError> {
    plan_mimo2_gpu_prefix_layers(
        gguf,
        cfg,
        capacity,
        slots,
        budget_mib,
        explicit_cache_bytes,
        kv_buffer_limit,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn mimo2_gpu_create_shared(
    gguf: Arc<GgufFile>,
    cfg: Mimo2Config,
    capacity: usize,
    slots: usize,
    layers: usize,
    budget_mib: u64,
    expert_cache_mib: Option<u64>,
    fast_path: MoeFastPath,
    cpu_kv_bytes: usize,
    host_expert_cache_mib: Option<u64>,
    prefill_chunk: usize,
    low_memory: bool,
) -> Result<Arc<Mimo2GpuShared>, EngineError> {
    let prefetch = fast_path != MoeFastPath::Off;
    Mimo2GpuShared::new(
        gguf,
        cfg,
        capacity,
        slots,
        layers,
        budget_mib,
        expert_cache_mib,
        prefetch,
        cpu_kv_bytes,
        None,
        None,
        host_expert_cache_mib,
        prefill_chunk,
        low_memory,
    )
}

pub(crate) fn mimo2_gpu_shared_create_runner(
    shared: &Arc<Mimo2GpuShared>,
) -> Result<Mimo2GpuRunner, EngineError> {
    shared.create_runner()
}

pub(crate) fn mimo2_gpu_shared_label(shared: &Arc<Mimo2GpuShared>) -> String {
    shared.label()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mimo2::config::LayerKind;
    use crate::mimo2::runner::Mimo2Runner;
    use loki_gguf::{GgmlType, GgufBuilder};

    fn dense_cfg(text_layers: usize) -> Mimo2Config {
        let layer_kinds = (0..text_layers)
            .map(|l| {
                if l == 0 {
                    LayerKind::Full
                } else {
                    LayerKind::Sliding
                }
            })
            .collect();
        Mimo2Config {
            name: "tiny-dense-gpu".into(),
            n_vocab: 32,
            n_embd: 16,
            text_layers,
            block_count: text_layers,
            nextn_layers: 0,
            n_head: 2,
            head_dim: 16,
            v_head_dim: 8,
            kv_full: 1,
            kv_swa: 2,
            n_ff_dense: 24,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_expert: 0,
            context_length: 64,
            rms_eps: 1e-6,
            rope_theta: 1.0e7,
            rope_theta_swa: 1.0e4,
            rope_dim: 8,
            swa_prev: 4,
            swa_span: 5,
            value_scale: 0.707,
            gating_func: 2,
            layer_kinds,
            moe_layers: vec![false; text_layers],
            eos_token_id: 31,
            pad_token_id: 30,
            file_type: None,
            quantization_version: None,
        }
    }

    fn synth(n: usize, seed: u64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = seed
                    .wrapping_add(i as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((x >> 33) & 0x7fff) as f32 / 16384.0 - 1.0) * 0.05
            })
            .collect()
    }

    fn add_f32(b: &mut GgufBuilder, name: &str, dims: &[u64], values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        b.add_tensor(name, dims, GgmlType::F32, bytes);
    }

    fn tiny_dense_gguf(cfg: &Mimo2Config) -> GgufFile {
        let mut b = GgufBuilder::new();
        let hidden = cfg.n_embd as u64;
        let vocab = cfg.n_vocab as u64;
        add_f32(
            &mut b,
            "token_embd.weight",
            &[hidden, vocab],
            &synth(cfg.n_embd * cfg.n_vocab, 1),
        );
        add_f32(
            &mut b,
            "output.weight",
            &[hidden, vocab],
            &synth(cfg.n_embd * cfg.n_vocab, 2),
        );
        add_f32(
            &mut b,
            "output_norm.weight",
            &[hidden],
            &synth(cfg.n_embd, 3),
        );
        for layer in 0..cfg.text_layers {
            let p = format!("blk.{layer}.");
            add_f32(
                &mut b,
                &format!("{p}attn_norm.weight"),
                &[hidden],
                &synth(cfg.n_embd, 10 + layer as u64),
            );
            add_f32(
                &mut b,
                &format!("{p}ffn_norm.weight"),
                &[hidden],
                &synth(cfg.n_embd, 20 + layer as u64),
            );
            let qkv_rows = cfg.qkv_rows(layer) as u64;
            add_f32(
                &mut b,
                &format!("{p}attn_qkv.weight"),
                &[hidden, qkv_rows],
                &synth(cfg.n_embd * qkv_rows as usize, 30 + layer as u64),
            );
            let attn_out_rows = (cfg.n_head * cfg.v_head_dim) as u64;
            add_f32(
                &mut b,
                &format!("{p}attn_output.weight"),
                &[attn_out_rows, hidden],
                &synth(attn_out_rows as usize * cfg.n_embd, 40 + layer as u64),
            );
            if cfg.is_swa(layer) {
                add_f32(
                    &mut b,
                    &format!("{p}attn_sinks.weight"),
                    &[cfg.n_head as u64],
                    &synth(cfg.n_head, 50 + layer as u64),
                );
            }
            let ff = cfg.n_ff_dense as u64;
            add_f32(
                &mut b,
                &format!("{p}ffn_gate.weight"),
                &[hidden, ff],
                &synth(cfg.n_embd * cfg.n_ff_dense, 60 + layer as u64),
            );
            add_f32(
                &mut b,
                &format!("{p}ffn_up.weight"),
                &[hidden, ff],
                &synth(cfg.n_embd * cfg.n_ff_dense, 70 + layer as u64),
            );
            add_f32(
                &mut b,
                &format!("{p}ffn_down.weight"),
                &[ff, hidden],
                &synth(cfg.n_ff_dense * cfg.n_embd, 80 + layer as u64),
            );
        }
        GgufFile::from_bytes(b.build().unwrap()).unwrap()
    }

    #[test]
    fn gpu_route_selection_matches_cpu_reference_and_ties() {
        if !crate::gpu::gpu_test_available() {
            eprintln!(
                "skipping gpu_route_selection_matches_cpu_reference_and_ties: no GPU adapter"
            );
            return;
        }
        let (_, device, queue) = crate::gpu::test_shared_device().unwrap();
        let layouts = Mimo2Layouts::new(&device);
        let pipelines = build_pipelines(&device, &layouts);
        fn read_vec<T: Pod>(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            source: &wgpu::Buffer,
            count: usize,
        ) -> Vec<T> {
            let bytes = (count * 4) as u64;
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("route-test-readback"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("route-test-copy"),
            });
            enc.copy_buffer_to_buffer(source, 0, &readback, 0, bytes);
            queue.submit(Some(enc.finish()));
            let slice = readback.slice(0..bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            let out = {
                let data = slice.get_mapped_range();
                bytemuck::cast_slice::<u8, T>(&data).to_vec()
            };
            readback.unmap();
            out
        }
        let mut cases: Vec<(Vec<f32>, Vec<f32>, usize)> = Vec::new();
        let logits256: Vec<f32> = (0..256).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
        let bias256: Vec<f32> = (0..256).map(|i| (i as f32 * 0.11).cos() * 0.2).collect();
        cases.push((logits256, bias256, 8));
        cases.push((vec![0.0; 16], vec![0.0; 16], 4)); // all ties
        cases.push((
            vec![0.2, 1.0, -0.5, 0.8, 0.7, -1.5],
            vec![0.9, -5.0, 1.2, -5.0, -5.0, 2.0],
            3,
        ));
        let mut logits_tie = vec![0.4; 8];
        let mut bias_tie = vec![0.0; 8];
        bias_tie[5] = 1.0;
        bias_tie[2] = 1.0;
        logits_tie[7] = 2.0;
        cases.push((logits_tie, bias_tie, 4));
        cases.push((vec![-200.0; 256], vec![0.0; 256], 8));
        // Non-finite NaN inputs are outside the finite-logit parity contract
        // for host libm vs WGSL NaN sign/payload, but the GPU kernel must stay
        // deterministic and return sorted distinct valid expert ids.
        let mut nan_logits = vec![0.5; 8];
        nan_logits[1] = f32::NAN;
        nan_logits[4] = f32::INFINITY;
        nan_logits[6] = f32::NEG_INFINITY;
        let mut nan_bias = vec![0.0; 8];
        nan_bias[2] = f32::NAN;
        nan_bias[5] = -0.0;
        nan_logits[5] = 0.5; // score + -0.0 equals score; exercise -0/+0 order
        cases.push((nan_logits, nan_bias, 4));
        cases.push((
            vec![
                f32::INFINITY,
                f32::NEG_INFINITY,
                0.5,
                0.5,
                0.0,
                0.25,
                -0.25,
                0.1,
            ],
            vec![0.0; 8],
            4,
        ));
        cases.push((
            vec![0.25; 8],
            vec![
                f32::NEG_INFINITY,
                0.0,
                f32::INFINITY,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            3,
        ));
        for (case_idx, (logits, bias, topk)) in cases.iter().enumerate() {
            let n = logits.len();
            let act = make_storage(
                &device,
                "route-test-act",
                n as u64 * 4,
                wgpu::BufferUsages::empty(),
            )
            .unwrap();
            write_bytes(&queue, &act, 0, bytemuck::cast_slice(logits));
            let aux = make_storage(
                &device,
                "route-test-aux",
                n as u64 * 4,
                wgpu::BufferUsages::empty(),
            )
            .unwrap();
            write_bytes(&queue, &aux, 0, bytemuck::cast_slice(bias));
            let ids = make_storage(
                &device,
                "route-test-ids",
                *topk as u64 * 4,
                wgpu::BufferUsages::COPY_SRC,
            )
            .unwrap();
            let weights = make_storage(
                &device,
                "route-test-weights",
                *topk as u64 * 4,
                wgpu::BufferUsages::COPY_SRC,
            )
            .unwrap();
            let param = make_uniform(
                &device,
                "route-test-param",
                bytemuck::bytes_of(&RouteParams {
                    n_expert: n as u32,
                    top_k: *topk as u32,
                    bias_off: 0,
                    router_off: 0,
                    n_tokens: 1,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                }),
            );
            let bg = bind_group(
                &device,
                &layouts.route,
                "route-test-bg",
                &[
                    bind_buf(0, &act),
                    bind_buf(1, &aux),
                    bind_buf(2, &ids),
                    bind_buf(3, &weights),
                    bind_buf(4, &param),
                ],
            );
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("route-test"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("route-test-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipelines.route_select);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            queue.submit(Some(enc.finish()));
            let gpu_ids: Vec<u32> = read_vec(&device, &queue, &ids, *topk);
            let gpu_w: Vec<f32> = read_vec(&device, &queue, &weights, *topk);
            let has_nan = logits.iter().any(|v| v.is_nan()) || bias.iter().any(|v| v.is_nan());
            if has_nan {
                // NaN payload/sign canonicalization differs between host libm
                // and WGSL `exp`; assert the kernel's own deterministic
                // well-formed output instead of cross-engine NaN bit parity.
                let mut sorted = gpu_ids.clone();
                sorted.sort_unstable();
                sorted.dedup();
                assert_eq!(sorted.len(), *topk, "case {case_idx} distinct ids");
                assert_eq!(sorted, gpu_ids, "case {case_idx} ascending ids");
                assert!(gpu_ids.iter().all(|&i| (i as usize) < n));
                continue;
            }
            let mut cpu_ids = vec![0usize; *topk];
            let mut cpu_w = vec![0.0f32; *topk];
            moe_route(logits, bias, *topk, &mut cpu_ids, &mut cpu_w);
            let got_ids: Vec<usize> = gpu_ids.iter().map(|&v| v as usize).collect();
            assert_eq!(got_ids, cpu_ids, "case {case_idx} ids");
            for (slot, (g, c)) in gpu_w.iter().zip(cpu_w.iter()).enumerate() {
                assert!(
                    (g - c).abs() < 1e-5 || (g.is_nan() && c.is_nan()),
                    "case {case_idx} slot {slot}: {g} vs {c}"
                );
            }
        }
    }

    #[test]
    fn storage_limit_and_aux_count_helpers_are_exact() {
        assert!(check_storage_size("x", 100, 100, 100).is_ok());
        assert!(check_storage_size("x", 101, 100, 1000).is_err());
        assert!(check_storage_size("x", 101, 1000, 100).is_err());
        assert!(check_storage_size("x", 100, u64::MAX, 100).is_ok());

        // Two layers, the second both SWA (n_head sinks) and MoE (n_expert bias).
        let mut cfg = dense_cfg(2);
        let base = aux_float_count(&cfg, 2).unwrap();
        // 2 layers x 2 hidden norms = 64, one SWA sink = 2, output_norm = 16,
        // inv_freq_full + inv_freq_swa = rope_dim = 8.
        assert_eq!(base, 2 * 2 * 16 + 2 + 16 + 8);
        cfg.moe_layers[1] = true;
        cfg.n_expert = 4;
        cfg.n_expert_used = 2;
        cfg.n_ff_expert = 12;
        assert_eq!(aux_float_count(&cfg, 2).unwrap(), base + 4);
        assert_eq!(aux_float_count(&cfg, 1).unwrap(), 2 * 16 + 16 + 8);
    }

    #[test]
    fn planner_scales_kv_with_slots_and_checks_kv_binding_and_cache_budget() {
        let mut cfg = dense_cfg(2);
        cfg.text_layers = 1;
        cfg.block_count = 1;
        cfg.layer_kinds = vec![LayerKind::Full];
        cfg.moe_layers = vec![false];
        cfg.kv_full = 2;
        let gguf = tiny_dense_gguf(&cfg);
        let capacity = 8192usize;
        let kv_slot = mimo2_gpu_kv_layers_bytes(&cfg, capacity, 0, 1);
        assert_eq!(kv_slot, 8192 * 2 * 24 * 2);
        let fixed1 = estimate_fixed_bytes(&gguf, &cfg, capacity, 1, 1).unwrap();
        let fixed8 = estimate_fixed_bytes(&gguf, &cfg, capacity, 8, 1).unwrap();
        assert_eq!(fixed8 - fixed1, kv_slot * 7);

        let limit = 1u64 << 30;
        // 6 MiB budget fits one slot (~2.9 MiB) but not eight (~8.4 MiB).
        assert_eq!(
            plan_mimo2_gpu_prefix_layers(&gguf, &cfg, capacity, 1, 6, None, limit).unwrap(),
            1
        );
        assert_eq!(
            plan_mimo2_gpu_prefix_layers(&gguf, &cfg, capacity, 8, 6, None, limit).unwrap(),
            0
        );
        // KV binding limit smaller than one slot's KV prevents any GPU prefix.
        assert_eq!(
            plan_mimo2_gpu_prefix_layers(&gguf, &cfg, capacity, 1, 128, None, kv_slot - 1).unwrap(),
            0
        );
        // Explicit cache budget is included in the planner; no fit is an error.
        let err = plan_mimo2_gpu_prefix_layers(&gguf, &cfg, capacity, 1, 6, Some(4 << 20), limit)
            .unwrap_err();
        assert!(err.to_string().contains("expert cache"), "{err}");
        assert_eq!(
            plan_mimo2_gpu_prefix_layers(&gguf, &cfg, capacity, 1, 6, Some(0), limit).unwrap(),
            1
        );
    }

    #[test]
    fn shared_multi_slot_accounts_kv_in_budget() {
        if !crate::gpu::gpu_test_available() {
            eprintln!("skipping shared_multi_slot_accounts_kv_in_budget: no GPU adapter");
            return;
        }
        let mut cfg = dense_cfg(2);
        cfg.text_layers = 1;
        cfg.block_count = 1;
        cfg.layer_kinds = vec![LayerKind::Full];
        cfg.moe_layers = vec![false];
        cfg.kv_full = 2;
        let gguf = Arc::new(tiny_dense_gguf(&cfg));
        let capacity = 16384usize;
        let kv_slot = mimo2_gpu_kv_layers_bytes(&cfg, capacity, 0, 1); // ~1.5 MiB
                                                                       // 5 MiB budget (allowed ~4.55 MiB) fits 1 slot (~3.6 MiB) not 2.
        let one = Mimo2GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            1,
            1,
            5,
            None,
            true,
            0,
            None,
            None,
            Some(0),
            DEFAULT_MIMO2_PREFILL_CHUNK,
            false,
        );
        match one {
            Ok(shared) => drop(shared),
            Err(error) => panic!("one-slot load should fit: {error}"),
        }
        let two = Mimo2GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            2,
            1,
            5,
            None,
            true,
            0,
            None,
            None,
            Some(0),
            DEFAULT_MIMO2_PREFILL_CHUNK,
            false,
        );
        match two {
            Err(EngineError::Inference(msg)) => {
                assert!(msg.contains("VRAM budget"), "{msg}");
            }
            Err(other) => panic!("expected budget error, got {other:?}"),
            Ok(_) => panic!("two-slot load must account for both KV buffers"),
        }
        // 7 MiB budget fits both slots; each runner owns its own KV buffer and
        // the summary reports per-slot and total KV honestly.
        let shared = Mimo2GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            2,
            1,
            7,
            None,
            true,
            0,
            None,
            None,
            Some(0),
            DEFAULT_MIMO2_PREFILL_CHUNK,
            false,
        )
        .expect("two-slot load fits 7 MiB");
        let r0 = shared.create_runner().unwrap();
        let r1 = shared.create_runner().unwrap();
        assert_eq!(r0.kv_bytes(), kv_slot as usize);
        assert_eq!(r1.kv_bytes(), kv_slot as usize);
        let summary = shared.summary();
        assert_eq!(summary.slots, 2);
        assert_eq!(summary.kv_bytes_gpu, kv_slot as usize);
        assert_eq!(summary.kv_bytes_gpu_total, 2 * kv_slot as usize);
    }

    #[test]
    fn staging_failure_leaves_cache_untouched_and_retry_stages_fresh() {
        let mut b = GgufBuilder::new();
        add_f32(&mut b, "g", &[2], &[1.0, 2.0]);
        add_f32(&mut b, "u", &[2], &[3.0, 4.0]);
        add_f32(&mut b, "d", &[2], &[5.0, 6.0]);
        let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
        let good = ExpertLayerMeta {
            gate_name: "g".into(),
            up_name: "u".into(),
            down_name: "d".into(),
            gate_ty: GgmlType::F32,
            down_ty: GgmlType::F32,
            gate_rows: 1,
            down_rows: 1,
            gate_row_bytes: 4,
            down_row_bytes: 4,
            gate_row_words: 1,
            down_row_words: 1,
            gate_mat_words: 1,
            gate_per_expert_bytes: 4,
            up_per_expert_bytes: 4,
            down_per_expert_bytes: 4,
        };
        let bad = ExpertLayerMeta {
            gate_per_expert_bytes: 8,
            ..good.clone()
        };
        let slot_bytes = align_up_u64((2 + 1) * 4, 256);
        let mut cache = ExpertCache::new(vec![2], slot_bytes);
        let mut staging = vec![0u8; 2 * slot_bytes as usize];
        let keys = [0u32, 1u32];
        assert!(stage_missing_experts(
            &gguf,
            &bad,
            &keys,
            &[0, 1],
            &[None, None],
            &mut staging,
            slot_bytes,
            false,
        )
        .is_err());
        // The failed staging attempt must not publish keys or LRU state.
        assert_eq!(cache.lookup_hit(0), None);
        assert_eq!(cache.lookup_hit(1), None);
        let st = cache.stats();
        assert_eq!(st.slots, 2);
        assert_eq!(st.resident, 0);
        assert_eq!(st.hits, 0);
        assert_eq!(st.misses, 0);
        assert_eq!(st.evictions, 0);
        assert_eq!(st.uploads, 0);
        // Retry with valid metadata succeeds and only then commits entries.
        stage_missing_experts(
            &gguf,
            &good,
            &keys,
            &[0, 1],
            &[None, None],
            &mut staging,
            slot_bytes,
            true,
        )
        .unwrap();
        assert_eq!(cache.lookup_hit(0), None);
        assert_eq!(cache.commit_miss(0), Some(0));
        assert_eq!(cache.commit_miss(1), Some(1));
        assert_eq!(cache.lookup_hit(0), Some(0));
        assert_eq!(cache.lookup_hit(1), Some(1));
    }

    #[test]
    fn hybrid_tail_error_resets_both_tiers_and_full_forward_hidden_errors() {
        if !crate::gpu::gpu_test_available() {
            eprintln!("skipping hybrid_tail_error_resets_both_tiers_and_full_forward_hidden_errors: no GPU adapter");
            return;
        }
        let cfg = dense_cfg(2);
        let gguf = Arc::new(tiny_dense_gguf(&cfg));
        let gpu = Mimo2GpuRunner::new(Arc::clone(&gguf), cfg.clone(), 16, 1, None, None).unwrap();
        let cpu = Mimo2Runner::new(Arc::clone(&gguf), cfg.clone(), 4).unwrap();
        let mut hybrid = Mimo2HybridRunner::from_parts(gpu, cpu, 1, 16);
        for pos in 0..4 {
            hybrid.forward_token(3 + pos as u32, pos).unwrap();
        }
        // GPU prefix still has capacity (16) but the CPU tail capacity is 4:
        // the CPU-tail error must reset both tiers rather than leave the GPU
        // position ahead of the CPU position.
        let err = hybrid.forward_token(9, 4).unwrap_err();
        assert!(
            matches!(err, EngineError::ContextLengthExceeded { .. }),
            "{err}"
        );
        assert_eq!(hybrid.position(), 0);
        hybrid
            .forward_token(3, 0)
            .expect("post-error token at pos 0");
        assert_eq!(hybrid.position(), 1);

        let mut full =
            Mimo2GpuRunner::new(Arc::clone(&gguf), cfg.clone(), 16, 2, None, None).unwrap();
        let err = full.forward_hidden(3, 0).unwrap_err();
        assert!(err.to_string().contains("produces logits"), "{err}");
    }

    #[test]
    fn batch_scratch_host_cache_and_wave_helpers_validate_edges() {
        let cfg = dense_cfg(2);
        let max_buf = batch_buffer_max_bytes(&cfg, 64, 2, 16, 1).unwrap();
        assert!(max_buf > 0);
        assert!(batch_scratch_fits_device(&cfg, 64, 2, 16, 1, max_buf, max_buf).unwrap());
        assert!(!batch_scratch_fits_device(&cfg, 64, 2, 16, 1, max_buf - 1, u64::MAX).unwrap());
        assert!(!batch_scratch_fits_device(&cfg, 64, 2, 16, 1, u64::MAX, max_buf - 1).unwrap());

        assert_eq!(host_cache_slots_for_budget(0, 1024, true).unwrap(), 0);
        assert_eq!(host_cache_slots_for_budget(1, MIB, true).unwrap(), 1);
        let small = host_cache_slots_for_budget(1, 2 * MIB, true).unwrap_err();
        assert!(
            small
                .to_string()
                .contains("smaller than one packed expert slot"),
            "{small}"
        );
        assert_eq!(host_cache_slots_for_budget(1, 2 * MIB, false).unwrap(), 0);
        let no_experts = host_cache_slots_for_budget(1, 0, true).unwrap_err();
        assert!(
            no_experts.to_string().contains("no raw-cached MoE experts"),
            "{no_experts}"
        );

        let route_ids = [0u32, 1, 2, 3, 0, 1, 3, 2];
        let plans = plan_batch_moe_waves(&route_ids, 4, 2, 2).unwrap();
        assert!(plans.len() >= 2, "expected wave split: {plans:?}");
        assert_eq!(plans.iter().map(|p| p.t1 - p.t0).sum::<usize>(), 4);
        for plan in &plans {
            assert!(plan.experts.len() <= 2);
            assert_eq!(plan.slots.len(), (plan.t1 - plan.t0) * 2);
            for (idx, &slot) in plan.slots.iter().enumerate() {
                let token = plan.t0 + idx / 2;
                let expert = route_ids[token * 2 + idx % 2];
                assert_eq!(plan.experts[slot as usize], expert);
            }
        }
        let merged = plan_batch_moe_waves(&route_ids, 4, 2, 4).unwrap();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].experts.len(), 4);
        assert!(plan_batch_moe_waves(&route_ids, 4, 2, 1).is_err());
        assert!(plan_batch_moe_waves(&route_ids, 5, 2, 4).is_err());
    }

    #[test]
    fn explicit_host_cache_rejects_dense_only_model_and_bad_chunk() {
        if !crate::gpu::gpu_test_available() {
            eprintln!(
                "skipping explicit_host_cache_rejects_dense_only_model_and_bad_chunk: no GPU adapter"
            );
            return;
        }
        let cfg = dense_cfg(2);
        let gguf = Arc::new(tiny_dense_gguf(&cfg));
        let err = Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            cfg.text_layers,
            Mimo2GpuOptions {
                host_expert_cache_mib: Some(1),
                ..Mimo2GpuOptions::default()
            },
        )
        .err()
        .expect("dense model must reject an explicit host expert cache");
        assert!(
            err.to_string().contains("no raw-cached MoE experts"),
            "{err}"
        );
        for bad in [0usize, MAX_MIMO2_PREFILL_CHUNK + 1] {
            let err = Mimo2GpuRunner::new_with_options(
                Arc::clone(&gguf),
                cfg.clone(),
                16,
                cfg.text_layers,
                Mimo2GpuOptions {
                    prefill_chunk: Some(bad),
                    ..Mimo2GpuOptions::default()
                },
            )
            .err()
            .expect("invalid prefill chunk must be rejected");
            assert!(err.to_string().contains("prefill chunk"), "{err}");
        }
    }
}
