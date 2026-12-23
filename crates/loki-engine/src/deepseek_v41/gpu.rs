//! GPU/hybrid forward pass for DeepSeek-V4.1-Flash (`deepseek_v41`).
//!
//! The full 40-layer text stack executes as WGSL compute kernels on a wgpu
//! device: dense raw-quant/F32 GEMVs, mHC mixing/Sinkhorn/post, RMSNorm, RoPE,
//! FP8/FP4 quant-dequant emulation, compressors, indexer scoring, sparse
//! attention with sinks, routed and shared MoE, Engram projection/gate and the
//! output head. Routed expert weights stay in the host mmap / host-RAM LRU
//! cache and are staged per layer into a VRAM active buffer for the raw GGML
//! IQ1_M/IQ2_XXS/IQ2_XS (or F32) expert kernels; the Engram table is gathered
//! on the host from the companion mmap + hot-row cache; indexer candidate/topk
//! selection and router top-k selection run on the host from compact GPU
//! score/logit readbacks.

use std::collections::HashMap;
use std::fs::File;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use bytemuck::{Pod, Zeroable};
use loki_gguf::quant::dequantize_row;
use loki_gguf::{GgmlType, GgufFile};
use wgpu::util::DeviceExt;

use super::{DeepSeekV41GpuSummary, MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB};
use crate::config::KvCacheType;
use crate::deepseek_v41::config::DeepSeekV41Config;
use crate::deepseek_v41::engram::EngramTable;
use crate::deepseek_v41::ops::{
    engram_hash_rows, rope_inv_freq, route_weights, select_candidate_mask, select_experts,
    sqrt_softplus_scores, topk_sorted_indices, YarnParams,
};
use crate::forward::mat_view;
use crate::mimo2::host_cache::HostSlotCache;
use crate::planner::MIB;
use crate::EngineError;

use super::vram_cache::{VramCacheStats, VramSlotLru};

pub const DEFAULT_DEEPSEEK_V41_VRAM_BUDGET_MIB: u64 = 12_288;
/// Upper cap for the automatic host-RAM routed-expert LRU cache.
pub const DEFAULT_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB: u64 = 57_344;
/// Automatic host-cache default when physical host RAM cannot be queried
/// (conservative so an unknown 12 GiB machine stays safe).
pub const FALLBACK_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB: u64 = 2_048;
/// Default cap for the automatic VRAM routed-expert LRU cache (slots beyond
/// the active top-k wave) when no explicit `vram_expert_cache_mib` is given.
/// The actual pool is additionally bounded by the VRAM budget headroom and
/// by the adapter's storage-buffer binding limit.
pub const DEFAULT_DEEPSEEK_V41_VRAM_EXPERT_CACHE_MIB: u64 = 5_120;

/// Automatic DeepSeek-V4.1 host-cache budget: on low-memory hosts
/// (<= 16 GiB physical RAM) at most one quarter of RAM, otherwise at most
/// half of physical RAM, capped at [`DEFAULT_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB`],
/// never below one packed expert slot, with a conservative fallback when RAM
/// is unknown. Explicit `--host-expert-cache-mib`/`--expert-cache-mib` values
/// remain an opt-in override (up to the 1 TiB validation maximum).
pub(crate) fn default_deepseek_v41_host_expert_cache_mib_for_ram(
    physical_ram_bytes: Option<u64>,
    slot_bytes: u64,
) -> u64 {
    let one_slot_mib = slot_bytes.max(1).div_ceil(MIB).max(1);
    let cap = DEFAULT_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB.max(one_slot_mib);
    match physical_ram_bytes {
        Some(bytes) if bytes > 0 => {
            let low_memory = bytes <= 16 * 1024 * 1024 * 1024;
            let fraction = if low_memory { bytes / 4 } else { bytes / 2 };
            (fraction / MIB).clamp(one_slot_mib, cap)
        }
        _ => FALLBACK_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB
            .max(one_slot_mib)
            .min(cap),
    }
}

pub(crate) fn default_deepseek_v41_host_expert_cache_mib(slot_bytes: u64) -> u64 {
    default_deepseek_v41_host_expert_cache_mib_for_ram(
        crate::mimo2::host_cache::physical_memory_bytes(),
        slot_bytes,
    )
}

const PARAM_WORDS: usize = 64;
const BATCH_SLOTS: usize = 256;
const UNIFORM_ARENA_BYTES: u64 = 32 * 1024 * 1024;
const MAX_ATTN_REFS: usize = 1024;
const MAX_HEAD_DIM: usize = 1024;
const MAX_HC: usize = 4;
const MAX_TOPK: usize = 16;
const MAX_INDEX_HEADS: usize = 32;
/// Maximum prompt tokens processed in one layer-major GPU prefill step.
pub const MAX_PREFILL_BATCH: usize = 8;
const REFS_WORD_OFF: u32 = 0;
/// Each batched prompt token gets its own refs slice inside the ids buffer.
const REFS_TOKEN_STRIDE: u32 = MAX_ATTN_REFS as u32;
const ROUTE_WORD_OFF: u32 = (MAX_PREFILL_BATCH as u32) * REFS_TOKEN_STRIDE;
const IDS_WORDS: usize = (MAX_PREFILL_BATCH * MAX_ATTN_REFS) + MAX_PREFILL_BATCH * MAX_TOPK;

static NEXT_RUNNER_ID: AtomicU64 = AtomicU64::new(1);
#[cfg(test)]
thread_local! {
    static FAIL_NEXT_RUNNER_ALLOC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn gpu_err(msg: impl Into<String>) -> EngineError {
    EngineError::Inference(format!("deepseek_v41 gpu: {}", msg.into()))
}

fn unsupported(msg: impl Into<String>) -> EngineError {
    EngineError::UnsupportedFeature(format!("deepseek_v41 gpu: {}", msg.into()))
}

fn align_up(v: u64, a: u64) -> u64 {
    if a == 0 {
        return v;
    }
    v.div_ceil(a) * a
}

fn align_words(v: usize, a: usize) -> usize {
    if a == 0 {
        return v;
    }
    v.div_ceil(a) * a
}

fn row_grid(rows: usize) -> (u32, u32) {
    (rows.min(65535) as u32, rows.div_ceil(65535).max(1) as u32)
}

fn grid_div(len: usize, wg: usize) -> (u32, u32, u32) {
    (((len.div_ceil(wg.max(1))).max(1)) as u32, 1, 1)
}

fn storage_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: align_up(size.max(16), 16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn storage_init(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let padded = align_up(bytes.len() as u64, 16).max(16) as usize;
    let mut data = vec![0u8; padded];
    data[..bytes.len()].copy_from_slice(bytes);
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &data,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    })
}

fn readback_buffer(device: &wgpu::Device, label: &str, words: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (words.max(4) * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// True when a non-CPU wgpu adapter matches the optional `LOKI_GPU_ADAPTER`
/// substring filter (same rule adapter selection uses).
pub fn gpu_available() -> bool {
    let filter = std::env::var("LOKI_GPU_ADAPTER").unwrap_or_default();
    crate::gpu::list_adapters()
        .iter()
        .any(|a| crate::gpu::adapter_name_matches_filter(&a.name, &filter))
}

// Structured GPU/hybrid layout struct lives in `deepseek_v41::mod.rs` so
// `ModelInfo` keeps a stable shape without the `gpu` feature.

/// Options for the DeepSeek-V4.1 GPU/hybrid backend.
#[derive(Debug, Clone, Default)]
pub struct DeepSeekV41GpuOptions {
    pub vram_budget_mib: Option<u64>,
    /// `None` uses a RAM-aware default (at most half physical RAM, one
    /// quarter on <= 16 GiB hosts, capped at 57,344 MiB, fallback 2,048 MiB);
    /// `Some(0)` disables the host heap tier.
    pub host_expert_cache_mib: Option<u64>,
    /// VRAM routed-expert LRU budget in MiB above the active top-k wave.
    /// `None` uses the leftover VRAM headroom up to
    /// [`DEFAULT_DEEPSEEK_V41_VRAM_EXPERT_CACHE_MIB`]; `Some(0)` disables the
    /// VRAM cache (active wave only).
    pub vram_expert_cache_mib: Option<u64>,
    /// Main container path used for direct positioned reads of routed-expert
    /// slices on host-cache misses (falls back to mmap packing when absent).
    pub container_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DenseKind {
    F32,
    Q8_0,
    Q5K,
}

impl DenseKind {
    fn from_ty(ty: GgmlType) -> Result<Self, EngineError> {
        match ty {
            GgmlType::F32 => Ok(Self::F32),
            GgmlType::Q8_0 => Ok(Self::Q8_0),
            GgmlType::Q5_K => Ok(Self::Q5K),
            other => Err(unsupported(format!(
                "dense weight type {other:?} is not supported on the GPU backend (supported: F32, Q8_0, Q5_K)"
            ))),
        }
    }

    fn entry(self) -> &'static str {
        match self {
            Self::F32 => "gemv_f32",
            Self::Q8_0 => "gemv_q8_0",
            Self::Q5K => "gemv_q5k",
        }
    }

    fn row_bytes(self, cols: usize) -> Result<usize, EngineError> {
        match self {
            Self::F32 => cols
                .checked_mul(4)
                .ok_or_else(|| gpu_err("row byte size overflow")),
            Self::Q8_0 => {
                if cols == 0 || cols % 64 != 0 {
                    return Err(unsupported(format!(
                        "Q8_0 dense matrix width {cols} must be a multiple of 64 for word-aligned rows"
                    )));
                }
                Ok(cols / 32 * 34)
            }
            Self::Q5K => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(unsupported(format!(
                        "Q5_K dense matrix width {cols} must be a multiple of 256"
                    )));
                }
                Ok(cols / 256 * 176)
            }
        }
    }

    fn row_words(self, cols: usize) -> Result<u32, EngineError> {
        let rb = self.row_bytes(cols)?;
        if rb % 4 != 0 {
            return Err(unsupported(format!(
                "dense row stride {rb} for {self:?} width {cols} is not 4-byte aligned"
            )));
        }
        Ok((rb / 4) as u32)
    }
}

struct DenseWeight {
    buffer: wgpu::Buffer,
    kind: DenseKind,
    #[allow(dead_code)]
    rows: usize,
    cols: usize,
}

#[derive(Clone, Copy)]
struct LayerW {
    hc_attn_fn: u32,
    hc_ffn_fn: u32,
    q_a: u32,
    q_a_norm: u32,
    kv: u32,
    kv_norm: u32,
    q_b: u32,
    o_a: u32,
    o_b: u32,
    router: u32,
    router_bias: u32,
    sh_gate: u32,
    sh_up: u32,
    sh_down: u32,
    attn_norm: u32,
    ffn_norm: u32,
    hc_attn_base: u32,
    hc_attn_scale: u32,
    hc_ffn_base: u32,
    hc_ffn_scale: u32,
    sinks: u32,
    inv_freq: u32,
    comp_kv: Option<u32>,
    comp_gate: Option<u32>,
    comp_norm: Option<u32>,
    idx_q_b: Option<u32>,
    idx_proj: Option<u32>,
    idx_k: Option<u32>,
    idx_knorm: Option<u32>,
    engram_kv: Option<u32>,
    engram_gate: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RawExpertKind {
    F32,
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
}

impl RawExpertKind {
    fn from_ty(ty: GgmlType) -> Result<Self, EngineError> {
        match ty {
            GgmlType::F32 => Ok(Self::F32),
            GgmlType::IQ1_M => Ok(Self::Iq1M),
            GgmlType::IQ2_XXS => Ok(Self::Iq2Xxs),
            GgmlType::IQ2_XS => Ok(Self::Iq2Xs),
            other => Err(unsupported(format!(
                "routed expert type {other:?} is not supported on the GPU backend (supported: F32, IQ1_M, IQ2_XXS, IQ2_XS)"
            ))),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Iq1M => "IQ1_M",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
        }
    }

    fn row_bytes(self, cols: usize) -> Result<usize, EngineError> {
        match self {
            Self::F32 => cols
                .checked_mul(4)
                .ok_or_else(|| gpu_err("expert row size overflow")),
            Self::Iq1M => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(unsupported(format!(
                        "IQ1_M expert width {cols} is not a multiple of 256"
                    )));
                }
                Ok(cols / 256 * 56)
            }
            Self::Iq2Xxs => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(unsupported(format!(
                        "IQ2_XXS expert width {cols} is not a multiple of 256"
                    )));
                }
                Ok(cols / 256 * 66)
            }
            Self::Iq2Xs => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(unsupported(format!(
                        "IQ2_XS expert width {cols} is not a multiple of 256"
                    )));
                }
                Ok(cols / 256 * 74)
            }
        }
    }
}

#[derive(Clone)]
struct ExpertLayerMeta {
    gate_kind: RawExpertKind,
    down_kind: RawExpertKind,
    gate_tensor: String,
    down_tensor: String,
    gate_row_bytes: usize,
    gate_row_words: u32,
    up_off_words: u32,
    down_off_words: u32,
    down_row_bytes: usize,
    down_row_words: u32,
    gate_per_expert_bytes: usize,
    down_per_expert_bytes: usize,
    /// Absolute offsets inside the main container file (backing 0) when the
    /// virtual GGUF exposes a file-backed range, used for direct positioned
    /// reads on host-cache misses instead of per-page mmap faults.
    gate_file_off: Option<u64>,
    down_file_off: Option<u64>,
}

struct BatchLayout {
    stack: u32,
    xin: u32,
    qr: u32,
    q: u32,
    kv: u32,
    comp_kv: u32,
    attn_out: u32,
    o_concat: u32,
    a: u32,
    gate: u32,
    up: u32,
    h: u32,
    router: u32,
    latent: u32,
    pooled: u32,
    comp_tmp: u32,
    idx_q: u32,
    idx_k: u32,
    idx_weights: u32,
    engram_emb: u32,
    engram_kv: u32,
    pre_mix: u32,
    w_attn_pre: u32,
    w_attn_post: u32,
    w_attn_comb: u32,
    w_ffn_post: u32,
    w_ffn_comb: u32,
    hc_proj: u32,
    weights: u32,
    total_words: u32,
}

impl BatchLayout {
    fn new(cfg: &DeepSeekV41Config) -> Result<Self, EngineError> {
        let mut cur = 0usize;
        let mut alloc = |n: usize| -> Result<u32, EngineError> {
            let off = cur;
            cur = cur
                .checked_add(n.max(1))
                .ok_or_else(|| gpu_err("batch scratch layout overflow"))?;
            if cur > u32::MAX as usize {
                return Err(gpu_err("batch scratch layout exceeds u32 words"));
            }
            Ok(off as u32)
        };
        let b = MAX_PREFILL_BATCH;
        let hidden = cfg.n_embd;
        let hc = cfg.hc_mult;
        let mix = cfg.hc_mix_count();
        let stack = alloc(b * hc * hidden)?;
        let xin = alloc(b * hidden)?;
        let qr = alloc(b * cfg.q_lora_rank)?;
        let q = alloc(b * cfg.q_dim())?;
        let kv = alloc(b * cfg.head_dim)?;
        let comp_kv = alloc(b * cfg.head_dim)?;
        let attn_out = alloc(b * cfg.q_dim())?;
        let o_concat = alloc(b * cfg.o_groups * cfg.o_lora_rank)?;
        let a = alloc(b * hidden)?;
        let gate = alloc(b * cfg.moe_inter)?;
        let up = alloc(b * cfg.moe_inter)?;
        let h = alloc(b * cfg.moe_inter)?;
        let router = alloc(b * cfg.n_expert)?;
        let latent = alloc(b * cfg.head_dim)?;
        let pooled = alloc(b * cfg.head_dim)?;
        let comp_tmp = alloc(b * cfg.head_dim)?;
        let idx_q = alloc(b * cfg.index_heads * cfg.index_head_dim)?;
        let idx_k = alloc(b * cfg.index_head_dim)?;
        let idx_weights = alloc(b * cfg.index_heads)?;
        let engram_emb = alloc(b * (cfg.engram_hash_cols() * cfg.engram_head_dim).max(1))?;
        let engram_kv = alloc(b * (hc + 1) * hidden)?;
        let pre_mix = alloc(b * hc)?;
        let w_attn_pre = alloc(b * hc)?;
        let w_attn_post = alloc(b * hc)?;
        let w_attn_comb = alloc(b * hc * hc)?;
        let w_ffn_post = alloc(b * hc)?;
        let w_ffn_comb = alloc(b * hc * hc)?;
        let hc_proj = alloc(b * mix)?;
        let weights = alloc(b * MAX_TOPK)?;
        Ok(Self {
            stack,
            xin,
            qr,
            q,
            kv,
            comp_kv,
            attn_out,
            o_concat,
            a,
            gate,
            up,
            h,
            router,
            latent,
            pooled,
            comp_tmp,
            idx_q,
            idx_k,
            idx_weights,
            engram_emb,
            engram_kv,
            pre_mix,
            w_attn_pre,
            w_attn_post,
            w_attn_comb,
            w_ffn_post,
            w_ffn_comb,
            hc_proj,
            weights,
            total_words: cur as u32,
        })
    }
}

struct ScratchLayout {
    stack: u32,
    xin: u32,
    xin2: u32,
    qr: u32,
    q: u32,
    kv: u32,
    attn_out: u32,
    o_concat: u32,
    a: u32,
    gate: u32,
    up: u32,
    h: u32,
    router: u32,
    latent: u32,
    pooled: u32,
    comp_tmp: u32,
    idx_q: u32,
    idx_k: u32,
    idx_weights: u32,
    idx_scores: u32,
    engram_emb: u32,
    engram_kv: u32,
    pre_mix: u32,
    w_attn_pre: u32,
    w_attn_post: u32,
    w_attn_comb: u32,
    w_ffn_post: u32,
    w_ffn_comb: u32,
    hc_proj: u32,
    logits: u32,
    batch_base: u32,
    batch: BatchLayout,
    total_words: u32,
}

impl ScratchLayout {
    fn new(cfg: &DeepSeekV41Config, capacity: usize) -> Result<Self, EngineError> {
        let mut cur = 0usize;
        let mut alloc = |n: usize| -> Result<u32, EngineError> {
            let off = cur;
            cur = cur
                .checked_add(n.max(1))
                .ok_or_else(|| gpu_err("scratch layout overflow"))?;
            if cur > u32::MAX as usize {
                return Err(gpu_err("scratch layout exceeds u32 words"));
            }
            Ok(off as u32)
        };
        let hidden = cfg.n_embd;
        let hc = cfg.hc_mult;
        let mix = cfg.hc_mix_count();
        let stack = alloc(hc * hidden)?;
        let xin = alloc(hidden)?;
        let xin2 = alloc(hidden)?;
        let qr = alloc(cfg.q_lora_rank)?;
        let q = alloc(cfg.q_dim())?;
        let kv = alloc(cfg.head_dim)?;
        let attn_out = alloc(cfg.q_dim())?;
        let o_concat = alloc(cfg.o_groups * cfg.o_lora_rank)?;
        let a = alloc(hidden)?;
        let gate = alloc(cfg.moe_inter)?;
        let up = alloc(cfg.moe_inter)?;
        let h = alloc(cfg.moe_inter)?;
        let router = alloc(cfg.n_expert)?;
        let latent = alloc(cfg.head_dim)?;
        let pooled = alloc(cfg.head_dim)?;
        let comp_tmp = alloc(cfg.head_dim)?;
        let idx_q = alloc(cfg.index_heads * cfg.index_head_dim)?;
        let idx_k = alloc(cfg.index_head_dim)?;
        let idx_weights = alloc(cfg.index_heads)?;
        let idx_scores = alloc(capacity.saturating_add(2))?;
        let engram_emb = alloc(
            cfg.engram_hash_cols()
                .saturating_mul(cfg.engram_head_dim)
                .max(1),
        )?;
        let engram_kv = alloc((hc + 1) * hidden)?;
        let pre_mix = alloc(hc)?;
        let w_attn_pre = alloc(hc)?;
        let w_attn_post = alloc(hc)?;
        let w_attn_comb = alloc(hc * hc)?;
        let w_ffn_post = alloc(hc)?;
        let w_ffn_comb = alloc(hc * hc)?;
        let hc_proj = alloc(mix)?;
        let logits = alloc(cfg.n_vocab)?;
        let batch_base = cur;
        let batch = BatchLayout::new(cfg)?;
        cur = cur
            .checked_add(batch.total_words as usize)
            .ok_or_else(|| gpu_err("scratch layout overflow"))?;
        if cur > u32::MAX as usize {
            return Err(gpu_err("scratch layout exceeds u32 words"));
        }
        Ok(Self {
            stack,
            xin,
            xin2,
            qr,
            q,
            kv,
            attn_out,
            o_concat,
            a,
            gate,
            up,
            h,
            router,
            latent,
            pooled,
            comp_tmp,
            idx_q,
            idx_k,
            idx_weights,
            idx_scores,
            engram_emb,
            engram_kv,
            pre_mix,
            w_attn_pre,
            w_attn_post,
            w_attn_comb,
            w_ffn_post,
            w_ffn_comb,
            hc_proj,
            logits,
            batch_base: batch_base as u32,
            batch,
            total_words: cur as u32,
        })
    }
}

struct StateLayout {
    window_base: u32,
    compress: Vec<Option<u32>>,
    compress_rows: Vec<usize>,
    index: Vec<Option<u32>>,
    partial_kv: Vec<Option<u32>>,
    partial_score: Vec<Option<u32>>,
    total_words: u32,
}

impl StateLayout {
    fn new(cfg: &DeepSeekV41Config, capacity: usize) -> Result<Self, EngineError> {
        let mut cur = 0usize;
        let mut alloc = |n: usize| -> Result<u32, EngineError> {
            let off = cur;
            cur = cur
                .checked_add(n)
                .ok_or_else(|| gpu_err("state layout overflow"))?;
            if cur > u32::MAX as usize {
                return Err(gpu_err("state layout exceeds u32 words"));
            }
            Ok(off as u32)
        };
        let window_words = cfg
            .n_layer
            .checked_mul(cfg.window)
            .and_then(|v| v.checked_mul(cfg.head_dim))
            .ok_or_else(|| gpu_err("window state size overflow"))?;
        let window_base = alloc(window_words)?;
        let mut compress = vec![None; cfg.n_layer];
        let mut compress_rows = vec![0usize; cfg.n_layer];
        let mut index = vec![None; cfg.n_layer];
        let mut partial_kv = vec![None; cfg.n_layer];
        let mut partial_score = vec![None; cfg.n_layer];
        for layer in 0..cfg.n_layer {
            let ratio = cfg.compress_ratios[layer] as usize;
            if cfg.is_kv_source(layer) && ratio > 0 {
                let rows = capacity / ratio + 1;
                let words = rows
                    .checked_mul(cfg.head_dim)
                    .ok_or_else(|| gpu_err("compress cache size overflow"))?;
                compress[layer] = Some(alloc(words)?);
                compress_rows[layer] = rows;
                if ratio > 1 {
                    let part = ratio
                        .checked_mul(cfg.head_dim)
                        .ok_or_else(|| gpu_err("compressor partial size overflow"))?;
                    partial_kv[layer] = Some(alloc(part)?);
                    partial_score[layer] = Some(alloc(part)?);
                }
            }
            if cfg.owns_index_key(layer) && ratio > 0 {
                let rows = capacity / ratio + 1;
                let words = rows
                    .checked_mul(cfg.index_head_dim)
                    .ok_or_else(|| gpu_err("index cache size overflow"))?;
                index[layer] = Some(alloc(words)?);
            }
        }
        Ok(Self {
            window_base,
            compress,
            compress_rows,
            index,
            partial_kv,
            partial_score,
            total_words: cur as u32,
        })
    }
}

struct LayerAux {
    attn_norm: u32,
    ffn_norm: u32,
    q_a_norm: u32,
    kv_norm: u32,
    hc_attn_base: u32,
    hc_attn_scale: u32,
    hc_ffn_base: u32,
    hc_ffn_scale: u32,
    sinks: u32,
    router_bias: u32,
    comp_norm: Option<u32>,
    idx_knorm: Option<u32>,
    engram_gate: Option<u32>,
    inv_freq: u32,
}

struct AuxLayout {
    layers: Vec<LayerAux>,
    output_norm: u32,
    identity_pre: u32,
    values: Vec<f32>,
    bytes: u64,
}

fn read_aux_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>, EngineError> {
    let vals = gguf
        .tensor_f32(name)
        .map_err(|e| gpu_err(format!("tensor '{name}': {e}")))?;
    if vals.len() != expected {
        return Err(gpu_err(format!(
            "tensor '{name}' has {} values, expected {expected}",
            vals.len()
        )));
    }
    Ok(vals)
}

fn build_aux(gguf: &GgufFile, cfg: &DeepSeekV41Config) -> Result<AuxLayout, EngineError> {
    let mut values: Vec<f32> = Vec::new();
    let mut push = |vals: &[f32]| -> u32 {
        let off = values.len() as u32;
        values.extend_from_slice(vals);
        off
    };
    let hidden = cfg.n_embd;
    let hc = cfg.hc_mult;
    let mix = cfg.hc_mix_count();
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for layer in 0..cfg.n_layer {
        let p = format!("blk.{layer}.");
        let ratio = cfg.compress_ratios[layer];
        let inv = if ratio > 0 {
            rope_inv_freq(
                cfg.compress_rope_theta,
                cfg.rope_dim,
                Some(YarnParams {
                    orig_ctx: cfg.rope_orig_ctx,
                    factor: cfg.rope_factor,
                    beta_fast: cfg.rope_beta_fast,
                    beta_slow: cfg.rope_beta_slow,
                }),
            )
        } else {
            rope_inv_freq(cfg.rope_theta, cfg.rope_dim, None)
        };
        let attn_norm = push(&read_aux_vec(
            gguf,
            &format!("{p}attn_norm.weight"),
            hidden,
        )?);
        let ffn_norm = push(&read_aux_vec(gguf, &format!("{p}ffn_norm.weight"), hidden)?);
        let q_a_norm = push(&read_aux_vec(
            gguf,
            &format!("{p}attn_q_a_norm.weight"),
            cfg.q_lora_rank,
        )?);
        let kv_norm = push(&read_aux_vec(
            gguf,
            &format!("{p}attn_kv_a_norm.weight"),
            cfg.head_dim,
        )?);
        let hc_attn_base = push(&read_aux_vec(
            gguf,
            &format!("{p}hc_attn_base.weight"),
            mix,
        )?);
        let hc_attn_scale = push(&read_aux_vec(gguf, &format!("{p}hc_attn_scale.weight"), 3)?);
        let hc_ffn_base = push(&read_aux_vec(gguf, &format!("{p}hc_ffn_base.weight"), mix)?);
        let hc_ffn_scale = push(&read_aux_vec(gguf, &format!("{p}hc_ffn_scale.weight"), 3)?);
        let sinks = push(&read_aux_vec(
            gguf,
            &format!("{p}attn_sinks.weight"),
            cfg.n_head,
        )?);
        let router_bias = push(&read_aux_vec(
            gguf,
            &format!("{p}exp_probs_b.bias"),
            cfg.n_expert,
        )?);
        let comp_norm = if cfg.is_kv_source(layer) {
            Some(push(&read_aux_vec(
                gguf,
                &format!("{p}attn_compressor_norm.weight"),
                cfg.head_dim,
            )?))
        } else {
            None
        };
        let idx_knorm = if cfg.owns_index_key(layer) {
            Some(push(&read_aux_vec(
                gguf,
                &format!("{p}indexer.k_norm.weight"),
                cfg.index_head_dim,
            )?))
        } else {
            None
        };
        let engram_gate = if cfg.engram_layers.contains(&layer) {
            Some(push(&read_aux_vec(
                gguf,
                &format!("{p}engram_gate.weight"),
                hc * hidden,
            )?))
        } else {
            None
        };
        let inv_freq = push(&inv);
        layers.push(LayerAux {
            attn_norm,
            ffn_norm,
            q_a_norm,
            kv_norm,
            hc_attn_base,
            hc_attn_scale,
            hc_ffn_base,
            hc_ffn_scale,
            sinks,
            router_bias,
            comp_norm,
            idx_knorm,
            engram_gate,
            inv_freq,
        });
    }
    let output_norm = push(&read_aux_vec(gguf, "output_norm.weight", hidden)?);
    let mut ident = vec![0.0f32; hc];
    if hc > 0 {
        ident[0] = 1.0;
    }
    let identity_pre = push(&ident);
    let bytes = align_up((values.len() * 4) as u64, 16);
    Ok(AuxLayout {
        layers,
        output_norm,
        identity_pre,
        values,
        bytes,
    })
}

fn raw_iq_tables(device: &wgpu::Device) -> wgpu::Buffer {
    use loki_gguf::quant_tables::{
        IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    };
    const SIGNS: usize = 0;
    const XXS_LO: usize = 32;
    const XXS_HI: usize = 288;
    const XS_LO: usize = 544;
    const XS_HI: usize = 1056;
    const IQ2S_LO: usize = 1568;
    const IQ2S_HI: usize = 2592;
    const IQ1S_LO: usize = 3616;
    const IQ1S_HI: usize = 5664;
    const IQ3XXS_OFF: usize = 7712;
    const IQ3S_OFF: usize = 7968;
    let mut words = vec![0u32; RAW_IQ_TABLE_WORDS];
    for (i, chunk) in KSIGNS_IQ2XS.chunks(4).enumerate() {
        let mut w = 0u32;
        for (b, &v) in chunk.iter().enumerate() {
            w |= u32::from(v) << (8 * b);
        }
        words[SIGNS + i] = w;
    }
    for (i, &v) in IQ2XXS_GRID.iter().enumerate() {
        words[XXS_LO + i] = v as u32;
        words[XXS_HI + i] = (v >> 32) as u32;
    }
    for (i, &v) in IQ2XS_GRID.iter().enumerate() {
        words[XS_LO + i] = v as u32;
        words[XS_HI + i] = (v >> 32) as u32;
    }
    for (i, &v) in IQ2S_GRID.iter().enumerate() {
        words[IQ2S_LO + i] = v as u32;
        words[IQ2S_HI + i] = (v >> 32) as u32;
    }
    for (i, &v) in IQ1S_GRID.iter().enumerate() {
        words[IQ1S_LO + i] = v as u32;
        words[IQ1S_HI + i] = (v >> 32) as u32;
    }
    for (i, &v) in IQ3XXS_GRID.iter().enumerate() {
        words[IQ3XXS_OFF + i] = v;
    }
    for (i, &v) in IQ3S_GRID.iter().enumerate() {
        words[IQ3S_OFF + i] = v;
    }
    storage_init(device, "loki-ds41-raw-tables", bytemuck::cast_slice(&words))
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DevParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    experts_off: u32,
    slot_words: u32,
    layer_base_word: u32,
    mat_off_words: u32,
    row_words: u32,
    topk: u32,
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
}

const STD_ENTRIES: [&str; 24] = [
    "gemv_f32",
    "gemv_q8_0",
    "gemv_q5k",
    "embed_expand",
    "copy_f32",
    "scale_f32",
    "rms_norm",
    "hc_mixes",
    "hc_pre_norm",
    "hc_post",
    "rope",
    "qd_fp8_32",
    "qd_fp4_32_e8m0",
    "qd_fp4_16_e4m3",
    "compressor_pool_norm",
    "indexer_scores",
    "sparse_attn",
    "silu_clamp_mul",
    "combine_moe",
    "combine_moe_post",
    "combine_moe_post_batch",
    "experts_f32_gate_up",
    "experts_f32_down",
    "engram_gate",
];

fn make_pipe(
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

fn raw_shader_source(kind: RawExpertKind) -> Option<&'static str> {
    match kind {
        RawExpertKind::F32 => None,
        RawExpertKind::Iq1M => Some(include_str!("../shaders/moe_raw_iq1_m.wgsl")),
        RawExpertKind::Iq2Xxs => Some(include_str!("../shaders/moe_raw_iq2_xxs.wgsl")),
        RawExpertKind::Iq2Xs => Some(include_str!("../shaders/moe_raw_iq2_xs.wgsl")),
    }
}

fn std_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let mut entries = Vec::with_capacity(9);
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    });
    for binding in 1..=8u32 {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("loki-ds41-std-bgl"),
        entries: &entries,
    })
}

fn raw_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let entries = [
        storage(0, false),
        storage(1, true),
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: None,
            },
            count: None,
        },
        storage(3, true),
        storage(4, false),
        storage(5, false),
        storage(6, true),
    ];
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("loki-ds41-raw-bgl"),
        entries: &entries,
    })
}

fn check_storage_limit(label: &str, bytes: u64, limits: &wgpu::Limits) -> Result<(), EngineError> {
    let limit = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size as u64);
    if bytes > limit {
        return Err(unsupported(format!(
            "{label} requires {bytes} bytes, above the adapter storage buffer limit {limit} bytes (max_buffer_size {}, max_storage_buffer_binding_size {})",
            limits.max_buffer_size, limits.max_storage_buffer_binding_size
        )));
    }
    Ok(())
}

fn validate_gpu_geometry(cfg: &DeepSeekV41Config) -> Result<(), EngineError> {
    if cfg.n_layer == 0 || cfg.n_embd == 0 || cfg.n_vocab == 0 {
        return Err(unsupported("zero layer/hidden/vocab dimension"));
    }
    if cfg.hc_mult == 0 || cfg.hc_mult > MAX_HC || cfg.hc_mix_count() > 32 {
        return Err(unsupported(format!(
            "hyper-connection stream count {} is outside the GPU kernel range 1..={MAX_HC}",
            cfg.hc_mult
        )));
    }
    if cfg.head_dim == 0 || cfg.head_dim > MAX_HEAD_DIM || cfg.head_dim % 32 != 0 {
        return Err(unsupported(format!(
            "attention head_dim {} must be a positive multiple of 32 and <= {MAX_HEAD_DIM}",
            cfg.head_dim
        )));
    }
    if cfg.rope_dim == 0 || cfg.rope_dim % 2 != 0 || cfg.rope_dim > cfg.head_dim {
        return Err(unsupported(format!(
            "rope_dim {} is not a positive even value <= head_dim {}",
            cfg.rope_dim, cfg.head_dim
        )));
    }
    if cfg.index_heads == 0 || cfg.index_heads > MAX_INDEX_HEADS {
        return Err(unsupported(format!(
            "indexer heads {} is outside the GPU kernel range 1..={MAX_INDEX_HEADS}",
            cfg.index_heads
        )));
    }
    if cfg.index_head_dim == 0 || cfg.index_head_dim > MAX_HEAD_DIM || cfg.index_head_dim % 32 != 0
    {
        return Err(unsupported(format!(
            "indexer head_dim {} must be a positive multiple of 32 and <= {MAX_HEAD_DIM}",
            cfg.index_head_dim
        )));
    }
    if cfg.rope_dim > cfg.index_head_dim {
        return Err(unsupported(format!(
            "rope_dim {} exceeds indexer head_dim {}",
            cfg.rope_dim, cfg.index_head_dim
        )));
    }
    if cfg.window.saturating_add(cfg.index_topk) > MAX_ATTN_REFS {
        return Err(unsupported(format!(
            "window {} + indexer top-k {} exceeds the GPU attention ref capacity {MAX_ATTN_REFS}",
            cfg.window, cfg.index_topk
        )));
    }
    if cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_expert || cfg.n_expert_used > MAX_TOPK {
        return Err(unsupported(format!(
            "expert_used_count {} is outside the GPU kernel range 1..={MAX_TOPK} (<= expert_count {})",
            cfg.n_expert_used, cfg.n_expert
        )));
    }
    if cfg.compress_ratios.len() != cfg.n_layer {
        return Err(unsupported("compress_ratios length mismatch"));
    }
    if cfg.engram_max_ngram > 4 {
        return Err(unsupported(format!(
            "engram_max_ngram_size {} exceeds the 4-slot Engram history state",
            cfg.engram_max_ngram
        )));
    }
    Ok(())
}

fn build_expert_meta(
    gguf: &GgufFile,
    cfg: &DeepSeekV41Config,
) -> Result<(Vec<ExpertLayerMeta>, u32, u64, usize), EngineError> {
    let hidden = cfg.n_embd;
    let inter = cfg.moe_inter;
    let mut metas = Vec::with_capacity(cfg.n_layer);
    let mut max_words = 0usize;
    for layer in 0..cfg.n_layer {
        let gate_name = format!("blk.{layer}.ffn_gate_up_exps.weight");
        let down_name = format!("blk.{layer}.ffn_down_exps.weight");
        let ginfo = gguf
            .tensor(&gate_name)
            .ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
        let dinfo = gguf
            .tensor(&down_name)
            .ok_or_else(|| EngineError::MissingTensor(down_name.clone()))?;
        let gate_kind = RawExpertKind::from_ty(ginfo.ty)?;
        let down_kind = RawExpertKind::from_ty(dinfo.ty)?;
        if gate_kind == RawExpertKind::F32 && down_kind != RawExpertKind::F32 {
            return Err(unsupported(format!(
                "layer {layer} mixes F32 gate_up experts with {:?} down experts",
                down_kind
            )));
        }
        if gate_kind != RawExpertKind::F32 && down_kind == RawExpertKind::F32 {
            return Err(unsupported(format!(
                "layer {layer} mixes {:?} gate_up experts with F32 down experts",
                gate_kind
            )));
        }
        let gate_row_bytes = gate_kind.row_bytes(hidden)?;
        let down_row_bytes = down_kind.row_bytes(inter)?;
        let gate_row_words = align_words(gate_row_bytes, 4) as u32 / 4;
        let down_row_words = align_words(down_row_bytes, 4) as u32 / 4;
        let gate_rows = 2 * inter;
        let gate_per_expert_bytes = gate_rows
            .checked_mul(gate_row_bytes)
            .ok_or_else(|| gpu_err("expert gate slice size overflow"))?;
        let down_per_expert_bytes = hidden
            .checked_mul(down_row_bytes)
            .ok_or_else(|| gpu_err("expert down slice size overflow"))?;
        let check_len = |info: &loki_gguf::TensorInfo, per: usize, rows: usize, name: &str| {
            let expected = per
                .checked_mul(cfg.n_expert)
                .ok_or_else(|| gpu_err("expert tensor size overflow"))?;
            if info.byte_len as usize != expected {
                return Err(gpu_err(format!(
                    "expert tensor '{name}' has {} bytes, expected {expected} ({rows} rows/expert x {} experts)",
                    info.byte_len, cfg.n_expert
                )));
            }
            Ok(expected)
        };
        let expected_gate_len = check_len(ginfo, gate_per_expert_bytes, gate_rows, &gate_name)?;
        let expected_down_len = check_len(dinfo, down_per_expert_bytes, hidden, &down_name)?;
        let up_off_words = inter
            .checked_mul(gate_row_words as usize)
            .ok_or_else(|| gpu_err("expert up offset overflow"))?;
        let down_off_words = gate_rows
            .checked_mul(gate_row_words as usize)
            .ok_or_else(|| gpu_err("expert down offset overflow"))?;
        let raw_words = down_off_words
            .checked_add(
                hidden
                    .checked_mul(down_row_words as usize)
                    .ok_or_else(|| gpu_err("expert down words overflow"))?,
            )
            .ok_or_else(|| gpu_err("expert slot words overflow"))?;
        if raw_words > u32::MAX as usize {
            return Err(gpu_err("expert slot words exceed u32"));
        }
        let gate_file_off = match gguf.tensor_backing_range(&gate_name) {
            Some((0, off, len)) if len as usize == expected_gate_len => Some(off),
            _ => None,
        };
        let down_file_off = match gguf.tensor_backing_range(&down_name) {
            Some((0, off, len)) if len as usize == expected_down_len => Some(off),
            _ => None,
        };
        max_words = max_words.max(raw_words);
        metas.push(ExpertLayerMeta {
            gate_kind,
            down_kind,
            gate_tensor: gate_name,
            down_tensor: down_name,
            gate_row_bytes,
            gate_row_words,
            up_off_words: up_off_words as u32,
            down_off_words: down_off_words as u32,
            down_row_bytes,
            down_row_words,
            gate_per_expert_bytes,
            down_per_expert_bytes,
            gate_file_off,
            down_file_off,
        });
    }
    let slot_words = align_words(max_words, 64) as u32;
    let slot_bytes = align_up(slot_words as u64 * 4, 256);
    let total_keys = cfg
        .n_layer
        .checked_mul(cfg.n_expert)
        .ok_or_else(|| gpu_err("expert key count overflow"))?;
    Ok((metas, slot_words, slot_bytes, total_keys))
}

const RAW_IQ_TABLE_WORDS: usize = 8480;
const DUMMY_BYTES: u64 = 16;

fn raw_iq_tables_bytes() -> u64 {
    align_up((RAW_IQ_TABLE_WORDS * 4) as u64, 16).max(16)
}

struct DensePlanEntry {
    name: String,
    kind: DenseKind,
    rows: usize,
    cols: usize,
    data_bytes: u64,
    size: u64,
}

struct DensePlan {
    entries: Vec<DensePlanEntry>,
    layers: Vec<LayerW>,
    output: u32,
    total_bytes: u64,
}

fn buffer_size(bytes: u64) -> u64 {
    align_up(bytes.max(16), 16)
}

fn readback_size(words: usize) -> u64 {
    (words.max(4) * 4) as u64
}

/// Plan every dense GPU tensor from GGUF metadata (no device allocation and
/// no payload copy) so the VRAM budget can be validated before the device is
/// touched and before any buffer is created.
fn build_dense_plan(
    gguf: &GgufFile,
    cfg: &DeepSeekV41Config,
    aux: &AuxLayout,
) -> Result<DensePlan, EngineError> {
    let mut entries: Vec<DensePlanEntry> = Vec::new();
    let mut total_bytes = 0u64;
    let mut push = |name: &str| -> Result<u32, EngineError> {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        if info.dims.len() < 2 {
            return Err(gpu_err(format!("tensor '{name}' is not a matrix")));
        }
        let kind = DenseKind::from_ty(info.ty)?;
        let rows = usize::try_from(info.rows())
            .map_err(|_| gpu_err(format!("tensor '{name}' row count overflows usize")))?;
        let cols = usize::try_from(info.cols())
            .map_err(|_| gpu_err(format!("tensor '{name}' column count overflows usize")))?;
        let row_bytes = kind.row_bytes(cols)?;
        let expected = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| gpu_err(format!("dense tensor '{name}' byte size overflow")))?;
        let data_bytes = usize::try_from(info.byte_len).map_err(|_| {
            gpu_err(format!(
                "tensor '{name}' byte length {} overflows usize",
                info.byte_len
            ))
        })?;
        if data_bytes != expected {
            return Err(gpu_err(format!(
                "tensor '{name}' has {data_bytes} bytes, expected {expected} ({rows} rows x {cols} cols, {kind:?})"
            )));
        }
        if data_bytes % 4 != 0 {
            return Err(gpu_err(format!(
                "tensor '{name}' byte size {data_bytes} is not 4-byte aligned for staging upload"
            )));
        }
        let size = buffer_size(data_bytes as u64);
        let id = u32::try_from(entries.len())
            .map_err(|_| gpu_err("too many dense tensors for u32 ids"))?;
        entries.push(DensePlanEntry {
            name: name.to_string(),
            kind,
            rows,
            cols,
            data_bytes: data_bytes as u64,
            size,
        });
        total_bytes = total_bytes.saturating_add(size);
        Ok(id)
    };

    let mut layers = Vec::with_capacity(cfg.n_layer);
    for layer in 0..cfg.n_layer {
        let p = format!("blk.{layer}.");
        let hc_attn_fn = push(&format!("{p}hc_attn_fn.weight"))?;
        let hc_ffn_fn = push(&format!("{p}hc_ffn_fn.weight"))?;
        let q_a = push(&format!("{p}attn_q_a.weight"))?;
        let kv = push(&format!("{p}attn_kv.weight"))?;
        let q_b = push(&format!("{p}attn_q_b.weight"))?;
        let o_a = push(&format!("{p}attn_output_a.weight"))?;
        let o_b = push(&format!("{p}attn_output_b.weight"))?;
        let router = push(&format!("{p}ffn_gate_inp.weight"))?;
        let sh_gate = push(&format!("{p}ffn_gate_shexp.weight"))?;
        let sh_up = push(&format!("{p}ffn_up_shexp.weight"))?;
        let sh_down = push(&format!("{p}ffn_down_shexp.weight"))?;
        let comp_kv = if cfg.is_kv_source(layer) && cfg.compress_ratios[layer] > 0 {
            Some(push(&format!("{p}attn_compressor_kv.weight"))?)
        } else {
            None
        };
        let comp_gate = if cfg.is_kv_source(layer) && cfg.compress_ratios[layer] > 1 {
            Some(push(&format!("{p}attn_compressor_gate.weight"))?)
        } else {
            None
        };
        let idx_q_b = if cfg.is_index_source(layer) {
            Some(push(&format!("{p}indexer.attn_q_b.weight"))?)
        } else {
            None
        };
        let idx_proj = if cfg.is_index_source(layer) {
            Some(push(&format!("{p}indexer.proj.weight"))?)
        } else {
            None
        };
        let idx_k = if cfg.owns_index_key(layer) {
            Some(push(&format!("{p}indexer.attn_k.weight"))?)
        } else {
            None
        };
        let engram_kv = if cfg.engram_layers.contains(&layer) {
            Some(push(&format!("{p}engram_kv.weight"))?)
        } else {
            None
        };
        let la = &aux.layers[layer];
        layers.push(LayerW {
            hc_attn_fn,
            hc_ffn_fn,
            q_a,
            q_a_norm: la.q_a_norm,
            kv,
            kv_norm: la.kv_norm,
            q_b,
            o_a,
            o_b,
            router,
            router_bias: la.router_bias,
            sh_gate,
            sh_up,
            sh_down,
            attn_norm: la.attn_norm,
            ffn_norm: la.ffn_norm,
            hc_attn_base: la.hc_attn_base,
            hc_attn_scale: la.hc_attn_scale,
            hc_ffn_base: la.hc_ffn_base,
            hc_ffn_scale: la.hc_ffn_scale,
            sinks: la.sinks,
            inv_freq: la.inv_freq,
            comp_kv,
            comp_gate,
            comp_norm: la.comp_norm,
            idx_q_b,
            idx_proj,
            idx_k,
            idx_knorm: la.idx_knorm,
            engram_kv,
            engram_gate: la.engram_gate,
        });
    }
    let output = push("output.weight")?;
    Ok(DensePlan {
        entries,
        layers,
        output,
        total_bytes,
    })
}

/// Test-only process-wide device for DeepSeek unit tests. Kept separate from
/// the generic `gpu` module test device so error scopes from other concurrent
/// test modules cannot interleave on the same wgpu device error-sink stack.
#[cfg(test)]
fn test_shared_device() -> Result<
    (
        crate::gpu::GpuAdapterInfo,
        Arc<wgpu::Device>,
        Arc<wgpu::Queue>,
    ),
    String,
> {
    use std::sync::OnceLock;
    static SHARED: OnceLock<
        Result<
            (
                crate::gpu::GpuAdapterInfo,
                Arc<wgpu::Device>,
                Arc<wgpu::Queue>,
            ),
            String,
        >,
    > = OnceLock::new();
    SHARED.get_or_init(crate::gpu::create_gpu_device).clone()
}

#[cfg(test)]
fn test_scope_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

struct ScopeErrors {
    validation: Option<wgpu::Error>,
    oom: Option<wgpu::Error>,
}

/// RAII guard for a paired wgpu Validation + OutOfMemory error-scope pair.
/// `finish()` polls and returns both errors; `Drop` pops any still-active
/// scopes so an early `?` can never leak scopes on a shared/test device.
/// wgpu's error-scope stack is device-global, so unit tests sharing a device
/// hold a process-wide test lock for the whole scope.
struct ErrorScopeGuard<'a> {
    device: &'a wgpu::Device,
    active: bool,
    #[cfg(test)]
    _scope_lock: std::sync::MutexGuard<'static, ()>,
}

impl<'a> ErrorScopeGuard<'a> {
    fn new(device: &'a wgpu::Device) -> Self {
        #[cfg(test)]
        let scope_lock = test_scope_lock();
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        Self {
            device,
            active: true,
            #[cfg(test)]
            _scope_lock: scope_lock,
        }
    }

    fn finish(mut self) -> ScopeErrors {
        self.active = false;
        let _ = self.device.poll(wgpu::Maintain::Wait);
        let oom = pollster::block_on(self.device.pop_error_scope());
        let validation = pollster::block_on(self.device.pop_error_scope());
        ScopeErrors { validation, oom }
    }
}

impl Drop for ErrorScopeGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.device.poll(wgpu::Maintain::Wait);
            let _ = pollster::block_on(self.device.pop_error_scope());
            let _ = pollster::block_on(self.device.pop_error_scope());
        }
    }
}

pub struct DeepSeekV41GpuShared {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    cfg: DeepSeekV41Config,
    pub(crate) gguf: Arc<GgufFile>,
    std_bgl: wgpu::BindGroupLayout,
    _std_layout: wgpu::PipelineLayout,
    raw_bgl: wgpu::BindGroupLayout,
    _raw_layout: wgpu::PipelineLayout,
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
    raw_pipes: HashMap<(RawExpertKind, bool), wgpu::ComputePipeline>,
    raw_tables: wgpu::Buffer,
    dummy: wgpu::Buffer,
    aux: wgpu::Buffer,
    aux_layout: AuxLayout,
    dense: Vec<DenseWeight>,
    layers: Vec<LayerW>,
    output: u32,
    expert_layers: Vec<ExpertLayerMeta>,
    expert_file: Option<Arc<File>>,
    max_expert_slice_bytes: usize,
    slot_words: u32,
    slot_bytes: u64,
    pool_bytes: u64,
    pool_slots: u32,
    max_topk: usize,
    exp_tmp_off: u32,
    readback_words: usize,
    host_cache: Option<Arc<HostSlotCache>>,
    summary: DeepSeekV41GpuSummary,
    uniform_arena: wgpu::Buffer,
    uniform_stride: u64,
    uniform_state: Mutex<UniformArenaState>,
    uniform_cv: Condvar,
    bg_cache: Mutex<HashMap<[usize; 9], Arc<wgpu::BindGroup>>>,
    capacity: usize,
    scratch_layout: ScratchLayout,
    state_layout: StateLayout,
}

#[derive(Default)]
struct UniformArenaState {
    cursor: u64,
    /// Reservations handed to live `Batch` values (submitted or not yet
    /// submitted). The arena cursor may only wrap when this reaches zero,
    /// after a device wait proves all earlier submitted work has completed.
    outstanding: usize,
}

fn mib_to_bytes(mib: u64) -> Result<u64, EngineError> {
    mib.checked_mul(MIB)
        .ok_or_else(|| unsupported(format!("VRAM/cache budget {mib} MiB overflows bytes")))
}

impl DeepSeekV41GpuShared {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: DeepSeekV41Config,
        capacity: usize,
        slots: usize,
        options: DeepSeekV41GpuOptions,
    ) -> Result<Arc<Self>, EngineError> {
        validate_gpu_geometry(&cfg)?;
        if capacity == 0 {
            return Err(gpu_err("context capacity must be positive"));
        }
        if slots == 0 {
            return Err(gpu_err("GPU runner needs at least one slot"));
        }
        let scratch_layout = ScratchLayout::new(&cfg, capacity)?;
        let state_layout = StateLayout::new(&cfg, capacity)?;
        let (expert_layers, slot_words, slot_bytes, total_keys) = build_expert_meta(&gguf, &cfg)?;
        let max_expert_slice_bytes = expert_layers
            .iter()
            .map(|m| m.gate_per_expert_bytes.max(m.down_per_expert_bytes))
            .max()
            .unwrap_or(0);
        let expert_file = if expert_layers
            .iter()
            .all(|m| m.gate_file_off.is_some() && m.down_file_off.is_some())
        {
            match &options.container_path {
                Some(path) => Some(Arc::new(File::open(path).map_err(|e| {
                    gpu_err(format!(
                        "failed to open main container '{}' for expert reads: {e}",
                        path.display()
                    ))
                })?)),
                None => None,
            }
        } else {
            None
        };
        let max_topk = cfg.n_expert_used.min(cfg.n_expert);
        if max_topk == 0 || max_topk > MAX_TOPK {
            return Err(unsupported("invalid MoE top-k"));
        }
        let active_expert_bytes = buffer_size(
            slot_bytes
                .checked_mul(max_topk as u64)
                .ok_or_else(|| gpu_err("active expert buffer size overflow"))?,
        );
        let exp_tmp_off = MAX_PREFILL_BATCH
            .checked_mul(max_topk)
            .and_then(|v| v.checked_mul(cfg.moe_inter))
            .ok_or_else(|| gpu_err("expert intermediate offset overflow"))?;
        if exp_tmp_off > u32::MAX as usize {
            return Err(gpu_err("expert intermediate exceeds u32 words"));
        }
        let exp_act_words = MAX_PREFILL_BATCH
            .checked_mul(max_topk)
            .and_then(|v| v.checked_mul(cfg.moe_inter.saturating_add(cfg.n_embd)))
            .ok_or_else(|| gpu_err("expert intermediate size overflow"))?;
        let scratch_bytes_per_slot = buffer_size((scratch_layout.total_words as u64) * 4);
        let state_bytes_per_slot = buffer_size((state_layout.total_words as u64) * 4);
        let ids_bytes = buffer_size((IDS_WORDS as u64) * 4);
        let exp_act_bytes = buffer_size((exp_act_words as u64) * 4);
        let readback_words = cfg
            .n_vocab
            .max(cfg.n_expert)
            .max(capacity.saturating_add(2))
            .max(4);
        let readback_bytes = readback_size(readback_words);
        let per_slot_base = state_bytes_per_slot
            .saturating_add(scratch_bytes_per_slot)
            .saturating_add(ids_bytes)
            .saturating_add(exp_act_bytes)
            .saturating_add(readback_bytes);

        let host_cache_mib = options
            .host_expert_cache_mib
            .unwrap_or_else(|| default_deepseek_v41_host_expert_cache_mib(slot_bytes));
        if host_cache_mib > MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB {
            return Err(unsupported(format!(
                "host expert cache budget {host_cache_mib} MiB exceeds the supported maximum {MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB} MiB"
            )));
        }
        let explicit_host = options.host_expert_cache_mib.is_some();
        let host_cache = if host_cache_mib == 0 {
            None
        } else {
            let budget = mib_to_bytes(host_cache_mib)?;
            let cache = HostSlotCache::new(budget, slot_bytes, total_keys);
            if cache.is_none() && explicit_host {
                return Err(unsupported(format!(
                    "--host-expert-cache-mib {host_cache_mib} MiB is smaller than one packed expert slot ({:.2} MiB, {slot_bytes} bytes)",
                    slot_bytes as f64 / MIB as f64
                )));
            }
            cache
        };
        let vram_budget_mib = options
            .vram_budget_mib
            .unwrap_or(DEFAULT_DEEPSEEK_V41_VRAM_BUDGET_MIB);
        if vram_budget_mib == 0 {
            return Err(unsupported("VRAM budget must be positive"));
        }
        let vram_budget = mib_to_bytes(vram_budget_mib)?;

        // Metadata-only preflight: every GPU buffer size is known before the
        // adapter/device is even created, so an undersized budget fails cleanly
        // without uploading dense weights or touching GPU memory.
        let aux_layout = build_aux(&gguf, &cfg)?;
        let aux_bytes = buffer_size(aux_layout.bytes);
        let raw_tables_bytes = raw_iq_tables_bytes();
        let dense_plan = build_dense_plan(&gguf, &cfg, &aux_layout)?;
        let dense_budget_bytes = dense_plan.total_bytes;
        let fixed_with_active = dense_budget_bytes
            .saturating_add(aux_bytes)
            .saturating_add(raw_tables_bytes)
            .saturating_add(DUMMY_BYTES)
            .saturating_add(UNIFORM_ARENA_BYTES)
            .saturating_add(
                per_slot_base
                    .saturating_add(active_expert_bytes)
                    .saturating_mul(slots as u64),
            );
        if fixed_with_active > vram_budget {
            return Err(unsupported(format!(
                "VRAM budget {vram_budget_mib} MiB ({vram_budget} bytes) is too small: dense weights {} MiB + aux table {} MiB + raw expert tables {} KiB + dummy {} B + uniform arena {} MiB + {slots} slot(s) x (state {} MiB + scratch {} MiB + ids {} KiB + expert intermediate {} KiB + readback {} KiB + expert pool {} MiB [active experts {} MiB + VRAM cache 0 MiB]) = {} MiB; raise --vram-budget-mib or lower --ctx-size/slots",
                dense_budget_bytes / MIB,
                aux_bytes / MIB,
                raw_tables_bytes / 1024,
                DUMMY_BYTES,
                UNIFORM_ARENA_BYTES / MIB,
                state_bytes_per_slot / MIB,
                scratch_bytes_per_slot / MIB,
                ids_bytes / 1024,
                exp_act_bytes / 1024,
                readback_bytes / 1024,
                active_expert_bytes / MIB,
                active_expert_bytes / MIB,
                fixed_with_active / MIB
            )));
        }
        let vram_available_for_cache = vram_budget - fixed_with_active;
        let max_cache_slots_by_budget = vram_available_for_cache / slot_bytes;
        let explicit_vram_cache = options.vram_expert_cache_mib.is_some();
        let requested_cache_slots: u32 = match options.vram_expert_cache_mib {
            Some(0) => 0,
            Some(mib) => {
                let bytes = mib_to_bytes(mib)?;
                if bytes < slot_bytes {
                    return Err(unsupported(format!(
                        "--vram-expert-cache-mib {mib} MiB is smaller than one packed expert slot ({:.2} MiB, {slot_bytes} bytes)",
                        slot_bytes as f64 / MIB as f64
                    )));
                }
                let want = bytes / slot_bytes;
                if want > max_cache_slots_by_budget {
                    return Err(unsupported(format!(
                        "--vram-expert-cache-mib {mib} MiB needs {want} packed expert slots ({:.2} MiB) but only {max_cache_slots_by_budget} slots ({:.2} MiB) fit in the VRAM budget headroom; lower --vram-expert-cache-mib or raise --vram-budget-mib",
                        (want * slot_bytes) as f64 / MIB as f64,
                        (max_cache_slots_by_budget * slot_bytes) as f64 / MIB as f64
                    )));
                }
                want as u32
            }
            None => {
                let cap_bytes = mib_to_bytes(DEFAULT_DEEPSEEK_V41_VRAM_EXPERT_CACHE_MIB)?;
                (vram_available_for_cache.min(cap_bytes) / slot_bytes) as u32
            }
        };
        let requested_cache_slots = requested_cache_slots
            .min(total_keys.saturating_sub(max_topk).min(u32::MAX as usize) as u32);
        let mut pool_slots = (max_topk as u32).saturating_add(requested_cache_slots);
        let mut pool_bytes = buffer_size(
            slot_bytes
                .checked_mul(pool_slots as u64)
                .ok_or_else(|| gpu_err("expert pool buffer size overflow"))?,
        );
        let mut vram_fixed = fixed_with_active
            .saturating_sub(active_expert_bytes.saturating_mul(slots as u64))
            .saturating_add(pool_bytes.saturating_mul(slots as u64));
        if vram_fixed > vram_budget {
            return Err(unsupported(format!(
                "VRAM budget {vram_budget_mib} MiB is too small for the expert pool ({pool_bytes} bytes x {slots} slot(s)); raise --vram-budget-mib or lower --ctx-size/slots"
            )));
        }

        let (adapter, device, queue) = {
            #[cfg(test)]
            {
                test_shared_device()
            }
            #[cfg(not(test))]
            {
                crate::gpu::create_gpu_device()
            }
        }
        .map_err(|e| gpu_err(e))?;
        let limits = device.limits();
        // Clamp the automatic VRAM cache to the adapter's largest accessible
        // buffer (the staged expert pool is bound as one storage buffer).
        let adapter_pool_limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size as u64);
        let adapter_max_pool_slots = adapter_pool_limit / slot_bytes;
        if pool_slots as u64 > adapter_max_pool_slots {
            if explicit_vram_cache && requested_cache_slots > 0 {
                return Err(unsupported(format!(
                    "VRAM expert cache needs a {pool_bytes}-byte expert pool ({pool_slots} slots) above the adapter storage buffer limit {adapter_pool_limit} bytes; lower --vram-expert-cache-mib"
                )));
            }
            let clamped = adapter_max_pool_slots
                .min(u32::MAX as u64)
                .max(max_topk as u64) as u32;
            pool_slots = clamped;
            pool_bytes = buffer_size(
                slot_bytes
                    .checked_mul(pool_slots as u64)
                    .ok_or_else(|| gpu_err("expert pool buffer size overflow"))?,
            );
            vram_fixed = fixed_with_active
                .saturating_sub(active_expert_bytes.saturating_mul(slots as u64))
                .saturating_add(pool_bytes.saturating_mul(slots as u64));
            if vram_fixed > vram_budget {
                return Err(unsupported(format!(
                    "VRAM budget {vram_budget_mib} MiB is too small for the expert pool ({pool_bytes} bytes x {slots} slot(s)); raise --vram-budget-mib or lower --ctx-size/slots"
                )));
            }
        }
        let vram_cache_slots = pool_slots.saturating_sub(max_topk as u32);
        check_storage_limit("uniform arena", UNIFORM_ARENA_BYTES, &limits)?;
        check_storage_limit("state buffer", state_bytes_per_slot, &limits)?;
        check_storage_limit("scratch buffer", scratch_bytes_per_slot, &limits)?;
        check_storage_limit("expert pool buffer", pool_bytes, &limits)?;
        check_storage_limit("expert intermediate buffer", exp_act_bytes, &limits)?;
        check_storage_limit("ids buffer", ids_bytes, &limits)?;
        check_storage_limit("aux table", aux_bytes, &limits)?;
        check_storage_limit("raw expert tables", raw_tables_bytes, &limits)?;
        check_storage_limit("dummy buffer", DUMMY_BYTES, &limits)?;
        for entry in &dense_plan.entries {
            check_storage_limit(&entry.name, entry.size, &limits)?;
        }
        if readback_bytes > limits.max_buffer_size {
            return Err(unsupported(format!(
                "readback buffer requires {readback_bytes} bytes, above the adapter max_buffer_size {} bytes",
                limits.max_buffer_size
            )));
        }

        let scope = ErrorScopeGuard::new(&device);

        let std_bgl = std_bind_group_layout(&device);
        let std_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-ds41-std-layout"),
            bind_group_layouts: &[&std_bgl],
            push_constant_ranges: &[],
        });
        let raw_bgl = raw_bind_group_layout(&device);
        let raw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-ds41-raw-layout"),
            bind_group_layouts: &[&raw_bgl],
            push_constant_ranges: &[],
        });
        let mut pipes = HashMap::new();
        let source = include_str!("../shaders/deepseek_v41.wgsl");
        for entry in STD_ENTRIES {
            pipes.insert(entry, make_pipe(&device, &std_layout, entry, source, entry));
        }
        let mut raw_pipes = HashMap::new();
        for kind in [
            RawExpertKind::Iq1M,
            RawExpertKind::Iq2Xxs,
            RawExpertKind::Iq2Xs,
        ] {
            let shader = raw_shader_source(kind).expect("raw shader");
            let label = format!("loki-ds41-raw-{}", kind.name());
            for (down, entry) in [(false, "gate_up_dev"), (true, "down_dev")] {
                raw_pipes.insert(
                    (kind, down),
                    make_pipe(&device, &raw_layout, &label, shader, entry),
                );
            }
        }
        let raw_tables = raw_iq_tables(&device);

        let aux_values = bytemuck::cast_slice(&aux_layout.values);
        let aux = storage_init(&device, "loki-ds41-aux", aux_values);

        let mut dense: Vec<DenseWeight> = Vec::with_capacity(dense_plan.entries.len());
        let mut dense_bytes = 0u64;
        let mut added_since_flush = 0u64;
        for entry in &dense_plan.entries {
            let (info, bytes, rows, cols) = gguf
                .matrix(&entry.name)
                .map_err(|e| gpu_err(format!("tensor '{}': {e}", entry.name)))?;
            let kind = DenseKind::from_ty(info.ty)?;
            if kind != entry.kind
                || rows != entry.rows
                || cols != entry.cols
                || bytes.len() as u64 != entry.data_bytes
            {
                return Err(gpu_err(format!(
                    "tensor '{}' changed between preflight and upload",
                    entry.name
                )));
            }
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&entry.name),
                size: entry.size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytes);
            dense.push(DenseWeight {
                buffer,
                kind,
                rows,
                cols,
            });
            dense_bytes = dense_bytes.saturating_add(entry.size);
            added_since_flush = added_since_flush.saturating_add(entry.size);
            if added_since_flush >= 256 * 1024 * 1024 {
                queue.submit(None::<wgpu::CommandBuffer>);
                added_since_flush = 0;
            }
        }
        queue.submit(None::<wgpu::CommandBuffer>);
        if dense_bytes != dense_budget_bytes {
            return Err(gpu_err(format!(
                "dense upload size {dense_bytes} differs from preflight total {dense_budget_bytes}"
            )));
        }
        let layers = dense_plan.layers;
        let output = dense_plan.output;

        let uniform_arena = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-ds41-uniform-arena"),
            size: UNIFORM_ARENA_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let min_align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let uniform_stride = {
            let mut s = 256u64.max(min_align);
            if min_align > 0 {
                s = s.div_ceil(min_align) * min_align;
            }
            s
        };
        let dummy = storage_buffer(&device, "loki-ds41-dummy", DUMMY_BYTES);

        let scope_errors = scope.finish();
        if let Some(error) = scope_errors.validation {
            return Err(gpu_err(format!(
                "wgpu validation error while preparing the model: {error}"
            )));
        }
        if let Some(error) = scope_errors.oom {
            return Err(unsupported(format!(
                "GPU VRAM allocation failed while uploading weights ({error}); lower --ctx-size/--max-slots or use --device cpu"
            )));
        }

        let host_slots = host_cache
            .as_ref()
            .map(|c| c.capacity_slots() as u32)
            .unwrap_or(0);
        let host_bytes = host_cache
            .as_ref()
            .map(|_| slot_bytes * host_slots as u64)
            .unwrap_or(0);
        let expert_format = {
            let mut kinds: Vec<&str> = Vec::new();
            for meta in &expert_layers {
                let a = meta.gate_kind.name();
                let b = meta.down_kind.name();
                if !kinds.contains(&a) {
                    kinds.push(a);
                }
                if !kinds.contains(&b) {
                    kinds.push(b);
                }
            }
            format!(
                "host mmap + host-RAM LRU cache + VRAM expert LRU ({} pool slots, {} cache slots); GPU kernels for {}",
                pool_slots,
                vram_cache_slots,
                kinds.join("/")
            )
        };
        let summary = DeepSeekV41GpuSummary {
            backend: "wgpu hybrid".to_string(),
            adapter: adapter.name.clone(),
            device_type: adapter.device_type.clone(),
            api: adapter.backend.clone(),
            gpu_layers: cfg.n_layer,
            cpu_layers: 0,
            slots,
            dense_weight_bytes: dense_bytes,
            dense_tensors: dense.len(),
            expert_format,
            expert_slot_words: slot_words,
            expert_slot_bytes: slot_bytes,
            active_expert_bytes,
            vram_expert_pool_slots: pool_slots,
            vram_expert_cache_slots: vram_cache_slots,
            vram_expert_pool_bytes: pool_bytes,
            host_expert_cache_slots: host_slots,
            host_expert_cache_bytes: host_bytes,
            host_expert_cache_slot_bytes: slot_bytes,
            host_expert_cache_enabled: host_cache.is_some(),
            configured_capacity: capacity,
            state_vram_bytes_per_slot: state_bytes_per_slot
                .saturating_add(ids_bytes)
                .saturating_add(exp_act_bytes)
                .saturating_add(readback_bytes),
            scratch_vram_bytes_per_slot: scratch_bytes_per_slot,
            vram_budget_mib,
            vram_fixed_bytes: vram_fixed,
            vram_headroom_bytes: vram_budget.saturating_sub(vram_fixed),
            prefill_chunk: 1,
            engram_gather_placement: "host Engram table mmap + hot-row raw cache; GPU Engram projection and stream gate".to_string(),
            gpu_ops: vec![
                "dense raw F32/Q8_0/Q5_K GEMVs (mHC, q/kv LoRA, output grouped LoRA, compressors, indexer, router logits, shared expert, Engram projection, output head)".into(),
                "mHC mixes (RMS scaling + pre/post/comb Sinkhorn), hc_pre+RMSNorm, hc_post".into(),
                "RMSNorm, adjacent-pair RoPE (plain + YaRN tables), FP8 E4M3/FP4 E2M1 quant-dequant emulation".into(),
                "compressor softmax pooling + RMSNorm, indexer query/key post-processing and per-position scores".into(),
                "sparse attention over window-ring + selected compressed rows with per-head sinks (in-kernel softmax and output accumulation)".into(),
                "routed expert gate/up/down (raw IQ1_M/IQ2_XXS/IQ2_XS WGSL kernels with SwiGLU clamp, or F32 kernels), shared expert, weighted combine".into(),
                "Engram stream gate (signed-sqrt sigmoid, RMS scaling) and value injection".into(),
            ],
            cpu_ops: vec![
                "token embedding row dequantization from the main mmap (5120 values/token); tokenizer/chat/sampling".into(),
                "router sqrt-softplus/top-k selection and renormalized weights from a compact n_expert logit readback (one per layer)".into(),
                "indexer candidate-block mask and top-k selection from a compact per-position score readback (index-source layers only), with row-ref list upload".into(),
                "routed-expert host LRU/mmap staging into VRAM expert pool slots (gate_up + down packed slots; optional host-RAM heap cache and VRAM LRU cache reusing resident slots without upload)".into(),
                "Engram n-gram hash row computation + host table row gather/dequantize (24 rows at layers 1 and 14), then upload".into(),
                "sampling and final logits readback".into(),
            ],
        };

        let shared = Arc::new(Self {
            device: Arc::clone(&device),
            queue: Arc::clone(&queue),
            cfg,
            gguf,
            std_bgl,
            _std_layout: std_layout,
            raw_bgl,
            _raw_layout: raw_layout,
            pipes,
            raw_pipes,
            raw_tables,
            dummy,
            aux,
            aux_layout,
            dense,
            layers,
            output,
            expert_layers,
            expert_file,
            max_expert_slice_bytes,
            slot_words,
            slot_bytes,
            pool_bytes,
            pool_slots,
            max_topk,
            exp_tmp_off: exp_tmp_off as u32,
            readback_words,
            host_cache,
            summary,
            uniform_arena,
            uniform_stride,
            uniform_state: Mutex::new(UniformArenaState::default()),
            uniform_cv: Condvar::new(),
            bg_cache: Mutex::new(HashMap::new()),
            capacity,
            scratch_layout,
            state_layout,
        });
        Ok(shared)
    }

    pub fn summary(&self) -> &DeepSeekV41GpuSummary {
        &self.summary
    }

    pub fn cfg(&self) -> &DeepSeekV41Config {
        &self.cfg
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[cfg(test)]
    pub(crate) fn host_cache_stats(&self) -> Option<crate::mimo2::host_cache::HostCacheStats> {
        self.host_cache.as_ref().map(|c| c.stats())
    }

    fn reserve_uniform_region(&self) -> u64 {
        let reserve = self.uniform_stride * BATCH_SLOTS as u64;
        let arena_size = self.uniform_arena.size();
        assert!(
            reserve > 0 && reserve <= arena_size,
            "DeepSeek uniform batch reservation ({reserve} B) must fit the arena ({arena_size} B)"
        );
        let mut st = self.uniform_state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if st.cursor + reserve <= arena_size {
                let base = st.cursor;
                st.cursor += reserve;
                st.outstanding += 1;
                return base;
            }
            if st.outstanding == 0 {
                // No live (submitted or unsubmitted) batch references the
                // arena; wait for every earlier submission to finish before
                // wrapping the cursor onto regions that GPU work read.
                let _ = self.device.poll(wgpu::Maintain::Wait);
                st.cursor = reserve;
                st.outstanding = 1;
                return 0;
            }
            // A batch reserved a region but has not submitted yet (e.g. a
            // slow host Engram lookup); wait for it to submit/abort instead
            // of overwriting its unsubmitted uniform words.
            st = self.uniform_cv.wait(st).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn release_uniform_region(&self) {
        let mut st = self.uniform_state.lock().unwrap_or_else(|p| p.into_inner());
        st.outstanding = st.outstanding.saturating_sub(1);
        self.uniform_cv.notify_all();
    }

    fn bind_group_for(
        &self,
        runner_id: u64,
        buffers: [&wgpu::Buffer; 8],
    ) -> Result<Arc<wgpu::BindGroup>, EngineError> {
        let key: [usize; 9] = [
            runner_id as usize,
            buffers[0] as *const wgpu::Buffer as usize,
            buffers[1] as *const wgpu::Buffer as usize,
            buffers[2] as *const wgpu::Buffer as usize,
            buffers[3] as *const wgpu::Buffer as usize,
            buffers[4] as *const wgpu::Buffer as usize,
            buffers[5] as *const wgpu::Buffer as usize,
            buffers[6] as *const wgpu::Buffer as usize,
            buffers[7] as *const wgpu::Buffer as usize,
        ];
        let mut cache = self.bg_cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(bg) = cache.get(&key) {
            return Ok(Arc::clone(bg));
        }
        let mut entries: Vec<wgpu::BindGroupEntry> = Vec::with_capacity(9);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.uniform_arena,
                offset: 0,
                size: NonZeroU64::new(self.uniform_stride),
            }),
        });
        for (i, buf) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: (i + 1) as u32,
                resource: buf.as_entire_binding(),
            });
        }
        let bg = Arc::new(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-ds41-bg"),
            layout: &self.std_bgl,
            entries: &entries,
        }));
        cache.insert(key, Arc::clone(&bg));
        Ok(bg)
    }

    fn make_raw_bind_group(
        &self,
        scratch: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        exp_pool: &wgpu::Buffer,
        exp_act: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: scratch.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: ids.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.uniform_arena,
                    offset: 0,
                    size: NonZeroU64::new(self.uniform_stride),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: exp_pool.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: exp_act.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: exp_act.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: self.raw_tables.as_entire_binding(),
            },
        ];
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-ds41-raw-bg"),
            layout: &self.raw_bgl,
            entries: &entries,
        })
    }

    pub fn create_runner(
        self: &Arc<Self>,
        engram: Option<Arc<EngramTable>>,
        prefill_chunk: usize,
    ) -> Result<DeepSeekV41GpuRunner, EngineError> {
        DeepSeekV41GpuRunner::new(Arc::clone(self), engram, prefill_chunk)
    }
}

struct RunnerGpuBufs {
    scratch: Arc<wgpu::Buffer>,
    ids: Arc<wgpu::Buffer>,
    readback: Arc<wgpu::Buffer>,
    raw_bg: Arc<wgpu::BindGroup>,
    std_bgs: Vec<Arc<wgpu::BindGroup>>,
    dummy_bg: Arc<wgpu::BindGroup>,
    exp_pool_bg: Arc<wgpu::BindGroup>,
}

enum PipeRef {
    Std(&'static str),
    Raw(RawExpertKind, bool),
}

struct Rec {
    pipe: PipeRef,
    bg: Arc<wgpu::BindGroup>,
    offset: u32,
    grid: (u32, u32, u32),
}

struct PostCopy {
    src_word: u32,
    dst_word: u32,
    count: u32,
}

struct Batch<'a> {
    shared: &'a DeepSeekV41GpuShared,
    scratch: &'a wgpu::Buffer,
    readback: &'a wgpu::Buffer,
    raw_bg: Arc<wgpu::BindGroup>,
    std_bgs: &'a [Arc<wgpu::BindGroup>],
    dummy_bg: Arc<wgpu::BindGroup>,
    exp_pool_bg: Arc<wgpu::BindGroup>,
    base: u64,
    uniform: Vec<u8>,
    slots: usize,
    records: Vec<Rec>,
    post_copies: Vec<PostCopy>,
    error: Option<String>,
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        self.shared.release_uniform_region();
    }
}

impl<'a> Batch<'a> {
    fn new(shared: &'a DeepSeekV41GpuShared, _runner_id: u64, bufs: &'a RunnerGpuBufs) -> Self {
        let base = shared.reserve_uniform_region();
        Self {
            shared,
            scratch: &bufs.scratch,
            readback: &bufs.readback,
            raw_bg: Arc::clone(&bufs.raw_bg),
            std_bgs: &bufs.std_bgs,
            dummy_bg: Arc::clone(&bufs.dummy_bg),
            exp_pool_bg: Arc::clone(&bufs.exp_pool_bg),
            base,
            uniform: Vec::new(),
            slots: 0,
            records: Vec::new(),
            post_copies: Vec::new(),
            error: None,
        }
    }

    fn set_error(&mut self, msg: impl Into<String>) {
        if self.error.is_none() {
            self.error = Some(msg.into());
        }
    }

    fn push_uniform(&mut self, words: &[u32]) -> Result<u32, EngineError> {
        let stride = self.shared.uniform_stride as usize;
        if self.slots >= BATCH_SLOTS {
            return Err(gpu_err(format!(
                "batch dispatch budget exceeded ({} dispatches; max {BATCH_SLOTS})",
                self.records.len()
            )));
        }
        let slot = self.slots;
        self.slots += 1;
        let start = self.uniform.len();
        self.uniform.resize(start + stride, 0u8);
        let source = bytemuck::cast_slice(words);
        let copy = (PARAM_WORDS * 4).min(stride).min(source.len());
        self.uniform[start..start + copy].copy_from_slice(&source[..copy]);
        Ok(slot as u32)
    }

    fn dispatch(
        &mut self,
        pipe: PipeRef,
        words: &[u32],
        bg: Arc<wgpu::BindGroup>,
        grid: (u32, u32, u32),
    ) -> Result<(), EngineError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let slot = match self.push_uniform(words) {
            Ok(s) => s,
            Err(e) => {
                self.set_error(e.to_string());
                return Ok(());
            }
        };
        let offset = (self.base + slot as u64 * self.shared.uniform_stride) as u32;
        self.records.push(Rec {
            pipe,
            bg,
            offset,
            grid,
        });
        Ok(())
    }

    fn dispatch_raw(
        &mut self,
        kind: RawExpertKind,
        down: bool,
        params: &DevParams,
        grid: (u32, u32, u32),
    ) -> Result<(), EngineError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let words = bytemuck::cast_slice::<DevParams, u32>(std::slice::from_ref(params));
        let slot = match self.push_uniform(words) {
            Ok(s) => s,
            Err(e) => {
                self.set_error(e.to_string());
                return Ok(());
            }
        };
        let offset = (self.base + slot as u64 * self.shared.uniform_stride) as u32;
        self.records.push(Rec {
            pipe: PipeRef::Raw(kind, down),
            bg: Arc::clone(&self.raw_bg),
            offset,
            grid,
        });
        Ok(())
    }

    fn copy_to_readback(&mut self, src_word: u32, dst_word: u32, count: u32) {
        self.post_copies.push(PostCopy {
            src_word,
            dst_word,
            count,
        });
    }

    fn submit(mut self) -> Result<(), EngineError> {
        if let Some(error) = self.error.take() {
            return Err(EngineError::Inference(error));
        }
        if self.records.is_empty() && self.post_copies.is_empty() {
            return Ok(());
        }
        if !self.uniform.is_empty() {
            self.shared
                .queue
                .write_buffer(&self.shared.uniform_arena, self.base, &self.uniform);
        }
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-ds41-gpu"),
                });
        if !self.records.is_empty() {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-ds41-gpu"),
                    timestamp_writes: None,
                });
                for rec in &self.records {
                    let pipeline = match &rec.pipe {
                        PipeRef::Std(entry) => self
                            .shared
                            .pipes
                            .get(entry)
                            .ok_or_else(|| gpu_err(format!("missing pipeline '{entry}'")))?,
                        PipeRef::Raw(kind, down) => self
                            .shared
                            .raw_pipes
                            .get(&(*kind, *down))
                            .ok_or_else(|| gpu_err("missing raw expert pipeline"))?,
                    };
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, rec.bg.as_ref(), &[rec.offset]);
                    pass.dispatch_workgroups(rec.grid.0, rec.grid.1, rec.grid.2);
                }
            }
        }
        for copy in &self.post_copies {
            encoder.copy_buffer_to_buffer(
                self.scratch,
                copy.src_word as u64 * 4,
                self.readback,
                copy.dst_word as u64 * 4,
                copy.count as u64 * 4,
            );
        }
        let finished = encoder.finish();
        self.shared.queue.submit(Some(finished));
        Ok(())
    }
}

impl<'a> Batch<'a> {
    fn std(
        &mut self,
        entry: &'static str,
        words: &[u32],
        bg: Arc<wgpu::BindGroup>,
        grid: (u32, u32, u32),
    ) -> Result<(), EngineError> {
        self.dispatch(PipeRef::Std(entry), words, bg, grid)
    }

    fn ops(
        &mut self,
        entry: &'static str,
        words: &[u32],
        grid: (u32, u32, u32),
    ) -> Result<(), EngineError> {
        let bg = Arc::clone(&self.dummy_bg);
        self.dispatch(PipeRef::Std(entry), words, bg, grid)
    }

    fn gemv(
        &mut self,
        id: u32,
        rows: usize,
        cols: usize,
        w_word_off: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<(), EngineError> {
        let shared = self.shared;
        let w = &shared.dense[id as usize];
        if cols != w.cols {
            return Err(gpu_err(format!(
                "gemv cols {cols} does not match tensor width {}",
                w.cols
            )));
        }
        let mut p = [0u32; PARAM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = w_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[5] = 0;
        p[6] = 0;
        p[7] = 1;
        let groups = rows.div_ceil(8).max(1);
        let (gx, gy) = (
            groups.min(65535) as u32,
            groups.div_ceil(65535).max(1) as u32,
        );
        let bg = Arc::clone(&self.std_bgs[id as usize]);
        self.dispatch(PipeRef::Std(w.kind.entry()), &p, bg, (gx, gy, 1))
    }

    /// Batched dense GEMV: applies the same dense weight block to up to
    /// [`MAX_PREFILL_BATCH`] token vectors in one dispatch (x at
    /// `x_off + t * x_stride`, y at `y_off + t * y_stride`).
    #[allow(clippy::too_many_arguments)]
    fn gemv_batch(
        &mut self,
        id: u32,
        rows: usize,
        cols: usize,
        w_word_off: u32,
        x_off: u32,
        y_off: u32,
        x_stride: u32,
        y_stride: u32,
        batch: usize,
    ) -> Result<(), EngineError> {
        let shared = self.shared;
        let w = &shared.dense[id as usize];
        if cols != w.cols {
            return Err(gpu_err(format!(
                "gemv_batch cols {cols} does not match tensor width {}",
                w.cols
            )));
        }
        if batch == 0 || batch > MAX_PREFILL_BATCH {
            return Err(gpu_err(format!(
                "gemv_batch batch size {batch} outside 1..={MAX_PREFILL_BATCH}"
            )));
        }
        let mut p = [0u32; PARAM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = w_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[5] = x_stride;
        p[6] = y_stride;
        p[7] = batch as u32;
        let groups = rows.div_ceil(8).max(1);
        let (gx, gy) = (
            groups.min(65535) as u32,
            groups.div_ceil(65535).max(1) as u32,
        );
        let bg = Arc::clone(&self.std_bgs[id as usize]);
        self.dispatch(PipeRef::Std(w.kind.entry()), &p, bg, (gx, gy, 1))
    }

    fn copy_f32(
        &mut self,
        src_sel: u32,
        src_off: u32,
        dst_sel: u32,
        dst_off: u32,
        len: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = src_sel;
        p[1] = src_off;
        p[2] = dst_sel;
        p[3] = dst_off;
        p[4] = len;
        self.ops("copy_f32", &p, grid_div(len as usize, 256))
    }

    fn embed_expand(
        &mut self,
        hidden: usize,
        hc: usize,
        emb_off: u32,
        stack_off: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = hidden as u32;
        p[1] = hc as u32;
        p[2] = emb_off;
        p[3] = stack_off;
        self.ops("embed_expand", &p, grid_div(hidden * hc, 256))
    }

    fn rms_norm(
        &mut self,
        len: usize,
        x_off: u32,
        w_off: u32,
        eps: f32,
        out_off: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = len as u32;
        p[1] = x_off;
        p[2] = w_off;
        p[3] = eps.to_bits();
        p[4] = out_off;
        self.ops("rms_norm", &p, (1, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mixes(
        &mut self,
        hc: usize,
        hidden: usize,
        stack_off: u32,
        proj_off: u32,
        base_off: u32,
        scale_off: u32,
        iters: usize,
        hc_eps: f32,
        norm_eps: f32,
        pre_off: u32,
        post_off: u32,
        comb_off: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = hc as u32;
        p[1] = hidden as u32;
        p[2] = stack_off;
        p[3] = proj_off;
        p[4] = base_off;
        p[5] = scale_off;
        p[6] = iters as u32;
        p[7] = hc_eps.to_bits();
        p[8] = norm_eps.to_bits();
        p[9] = pre_off;
        p[10] = post_off;
        p[11] = comb_off;
        self.ops("hc_mixes", &p, (1, 1, 1))
    }

    fn hc_pre_norm(
        &mut self,
        hidden: usize,
        hc: usize,
        stack_off: u32,
        pre_off: u32,
        w_off: u32,
        eps: f32,
        out_off: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = hidden as u32;
        p[1] = hc as u32;
        p[2] = stack_off;
        p[3] = pre_off;
        p[4] = w_off;
        p[5] = eps.to_bits();
        p[6] = out_off;
        self.ops("hc_pre_norm", &p, (1, 1, 1))
    }

    fn hc_post(
        &mut self,
        hidden: usize,
        hc: usize,
        stack_off: u32,
        v_off: u32,
        post_off: u32,
        comb_off: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = hidden as u32;
        p[1] = hc as u32;
        p[2] = stack_off;
        p[3] = v_off;
        p[4] = post_off;
        p[5] = comb_off;
        self.ops("hc_post", &p, grid_div(hidden, 256))
    }

    #[allow(clippy::too_many_arguments)]
    fn rope(
        &mut self,
        base_off: u32,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        inv_off: u32,
        inverse: bool,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = base_off;
        p[1] = n_heads as u32;
        p[2] = head_dim as u32;
        p[3] = rope_dim as u32;
        p[4] = pos as u32;
        p[5] = inv_off;
        p[6] = u32::from(inverse);
        let pairs = n_heads * (rope_dim / 2);
        self.ops("rope", &p, grid_div(pairs, 64))
    }

    fn qd_fp8_32(&mut self, off: u32, len: usize) -> Result<(), EngineError> {
        let blocks = len / 32;
        let mut p = [0u32; PARAM_WORDS];
        p[0] = off;
        p[1] = blocks as u32;
        self.ops("qd_fp8_32", &p, grid_div(blocks, 64))
    }

    fn qd_fp4_32_e8m0(&mut self, off: u32, len: usize) -> Result<(), EngineError> {
        let blocks = len / 32;
        let mut p = [0u32; PARAM_WORDS];
        p[0] = off;
        p[1] = blocks as u32;
        self.ops("qd_fp4_32_e8m0", &p, grid_div(blocks, 64))
    }

    fn qd_fp4_16_e4m3(&mut self, off: u32, len: usize) -> Result<(), EngineError> {
        let blocks = len / 16;
        let mut p = [0u32; PARAM_WORDS];
        p[0] = off;
        p[1] = blocks as u32;
        self.ops("qd_fp4_16_e4m3", &p, grid_div(blocks, 64))
    }

    #[allow(clippy::too_many_arguments)]
    fn compressor_pool_norm(
        &mut self,
        ratio: usize,
        hd: usize,
        kv_off: u32,
        score_off: u32,
        norm_w_off: u32,
        eps: f32,
        out_off: u32,
        tmp_off: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = ratio as u32;
        p[1] = hd as u32;
        p[2] = kv_off;
        p[3] = score_off;
        p[4] = norm_w_off;
        p[5] = eps.to_bits();
        p[6] = out_off;
        p[7] = tmp_off;
        self.ops("compressor_pool_norm", &p, (1, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer_scores(
        &mut self,
        n_idx: usize,
        ih: usize,
        id: usize,
        q_off: u32,
        k_off: u32,
        w_off: u32,
        w_scale: f32,
        out_off: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = n_idx as u32;
        p[1] = ih as u32;
        p[2] = id as u32;
        p[3] = q_off;
        p[4] = k_off;
        p[5] = w_off;
        p[6] = out_off;
        p[7] = w_scale.to_bits();
        let grid = row_grid(n_idx.div_ceil(8).max(1));
        self.ops("indexer_scores", &p, (grid.0, grid.1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_attn(
        &mut self,
        n_heads: usize,
        hd: usize,
        n_refs: usize,
        q_off: u32,
        out_off: u32,
        window_base: u32,
        comp_base: u32,
        sinks_off: u32,
        scale: f32,
        refs_off: u32,
        grid_y: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = n_heads as u32;
        p[1] = hd as u32;
        p[2] = n_refs as u32;
        p[3] = q_off;
        p[4] = out_off;
        p[5] = window_base;
        p[6] = comp_base;
        p[7] = sinks_off;
        p[8] = scale.to_bits();
        p[9] = refs_off;
        self.ops("sparse_attn", &p, (n_heads as u32, grid_y, 1))
    }

    /// Batched combine + FFN mHC post-update across `batch` tokens.
    #[allow(clippy::too_many_arguments)]
    fn combine_moe_post_batch(
        &mut self,
        hidden: usize,
        topk: usize,
        tmp_off: u32,
        shared_off: u32,
        stack_off: u32,
        post_off: u32,
        comb_off: u32,
        weights_off: u32,
        hc: usize,
        batch: usize,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = hidden as u32;
        p[1] = topk as u32;
        p[2] = tmp_off;
        p[3] = shared_off;
        p[4] = stack_off;
        p[5] = post_off;
        p[6] = comb_off;
        p[7] = hc as u32;
        p[8] = weights_off;
        self.ops(
            "combine_moe_post_batch",
            &p,
            (hidden.div_ceil(256) as u32, batch as u32, 1),
        )
    }

    fn silu_clamp_mul(
        &mut self,
        len: usize,
        gate_off: u32,
        up_off: u32,
        out_off: u32,
        limit: f32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = len as u32;
        p[1] = gate_off;
        p[2] = up_off;
        p[3] = out_off;
        p[4] = limit.to_bits();
        self.ops("silu_clamp_mul", &p, grid_div(len, 256))
    }

    fn engram_gate(
        &mut self,
        hidden: usize,
        hc: usize,
        stack_off: u32,
        kv_off: u32,
        gate_off: u32,
        eps: f32,
        inv_sqrt: f32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = hidden as u32;
        p[1] = hc as u32;
        p[2] = stack_off;
        p[3] = kv_off;
        p[4] = gate_off;
        p[5] = eps.to_bits();
        p[6] = inv_sqrt.to_bits();
        self.ops("engram_gate", &p, (hc as u32, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn combine_moe_post(
        &mut self,
        hidden: usize,
        topk: usize,
        weights: &[f32],
        tmp_off: u32,
        shared_off: u32,
        stack_off: u32,
        post_off: u32,
        comb_off: u32,
        hc: usize,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = hidden as u32;
        p[1] = topk as u32;
        p[2] = tmp_off;
        p[3] = shared_off;
        p[4] = stack_off;
        p[5] = post_off;
        p[6] = comb_off;
        p[7] = hc as u32;
        for (r, w) in weights.iter().enumerate() {
            p[8 + r] = w.to_bits();
        }
        self.ops("combine_moe_post", &p, grid_div(hidden, 256))
    }

    /// Shared expert (always active, no routing weight). Submitted separately
    /// so the GPU computes it while the host stages the routed experts.
    fn shared_expert(&mut self, layer: usize) -> Result<(), EngineError> {
        let shared = self.shared;
        let cfg = &shared.cfg;
        let sc = &shared.scratch_layout;
        let lw = &shared.layers[layer];
        let hidden = cfg.n_embd;
        let inter = cfg.moe_inter;
        let lim_s = cfg.swiglu_clamp_shexp[layer];
        self.gemv(lw.sh_gate, inter, hidden, 0, sc.xin, sc.gate)?;
        self.gemv(lw.sh_up, inter, hidden, 0, sc.xin, sc.up)?;
        self.silu_clamp_mul(inter, sc.gate, sc.up, sc.h, lim_s)?;
        self.gemv(lw.sh_down, hidden, inter, 0, sc.h, sc.a)?;
        Ok(())
    }

    /// Routed experts over the staged VRAM pool slots, weighted combine and
    /// the FFN hyper-connection post-update.
    fn routed_expert_block(
        &mut self,
        layer: usize,
        selected: &[usize],
        weights: &[f32],
    ) -> Result<(), EngineError> {
        let shared = self.shared;
        let cfg = &shared.cfg;
        let sc = &shared.scratch_layout;
        let topk = selected.len();
        if topk == 0 || topk > MAX_TOPK || weights.len() != topk {
            return Err(gpu_err("invalid routed expert selection for combine"));
        }
        let hidden = cfg.n_embd;
        let inter = cfg.moe_inter;
        let lim_r = cfg.swiglu_clamp_exp[layer];
        // Routed experts over the staged expert pool slots.
        let meta = &shared.expert_layers[layer];
        if meta.gate_kind == RawExpertKind::F32 {
            let mut p = [0u32; PARAM_WORDS];
            p[0] = inter as u32;
            p[1] = hidden as u32;
            p[2] = topk as u32;
            p[3] = shared.slot_words;
            p[4] = 0;
            p[5] = meta.up_off_words;
            p[6] = sc.xin;
            p[7] = 0;
            p[8] = lim_r.to_bits();
            p[9] = ROUTE_WORD_OFF;
            let bg = Arc::clone(&self.exp_pool_bg);
            self.std(
                "experts_f32_gate_up",
                &p,
                bg,
                (inter as u32, topk as u32, 1),
            )?;
            let mut pd = [0u32; PARAM_WORDS];
            pd[0] = hidden as u32;
            pd[1] = inter as u32;
            pd[2] = topk as u32;
            pd[3] = shared.slot_words;
            pd[4] = meta.down_off_words;
            pd[5] = 0;
            pd[6] = shared.exp_tmp_off;
            pd[7] = ROUTE_WORD_OFF;
            let bg = Arc::clone(&self.exp_pool_bg);
            self.std("experts_f32_down", &pd, bg, (hidden as u32, topk as u32, 1))?;
        } else {
            let params = DevParams {
                rows: inter as u32,
                cols: hidden as u32,
                in_off: sc.xin,
                out_off: 0,
                experts_off: ROUTE_WORD_OFF,
                slot_words: shared.slot_words,
                layer_base_word: 0,
                mat_off_words: 0,
                row_words: meta.gate_row_words,
                topk: topk as u32,
                p0: lim_r.to_bits(),
                p1: 0,
                p2: 0,
                p3: 0,
                p4: 0,
                p5: 0,
            };
            let gx = (inter.div_ceil(8)).max(1) as u32;
            self.dispatch_raw(meta.gate_kind, false, &params, (gx, 1, topk as u32))?;
            let pd = DevParams {
                rows: hidden as u32,
                cols: inter as u32,
                in_off: 0,
                out_off: shared.exp_tmp_off,
                experts_off: ROUTE_WORD_OFF,
                slot_words: shared.slot_words,
                layer_base_word: 0,
                mat_off_words: meta.down_off_words,
                row_words: meta.down_row_words,
                topk: topk as u32,
                p0: 0,
                p1: 0,
                p2: 0,
                p3: 0,
                p4: 0,
                p5: 0,
            };
            let dx = (hidden.div_ceil(8)).max(1) as u32;
            self.dispatch_raw(meta.down_kind, true, &pd, (dx, 1, topk as u32))?;
        }
        self.combine_moe_post(
            hidden,
            topk,
            weights,
            shared.exp_tmp_off,
            sc.a,
            sc.stack,
            sc.w_ffn_post,
            sc.w_ffn_comb,
            cfg.hc_mult,
        )?;
        Ok(())
    }
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<(), EngineError> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file
            .seek_read(buf, offset)
            .map_err(|e| gpu_err(format!("expert container read failed at {offset}: {e}")))?;
        if n == 0 {
            return Err(gpu_err(format!(
                "expert container reached EOF at offset {offset} ({} bytes remaining)",
                buf.len()
            )));
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<(), EngineError> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file
            .read_at(buf, offset)
            .map_err(|e| gpu_err(format!("expert container read failed at {offset}: {e}")))?;
        if n == 0 {
            return Err(gpu_err(format!(
                "expert container reached EOF at offset {offset} ({} bytes remaining)",
                buf.len()
            )));
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(not(any(windows, unix)))]
fn read_exact_at(_file: &File, _buf: &mut [u8], _offset: u64) -> Result<(), EngineError> {
    Err(gpu_err(
        "positioned expert container reads are unsupported on this platform",
    ))
}

fn copy_strided_rows(
    dst: &mut [u8],
    src: &[u8],
    rows: usize,
    row_bytes: usize,
    row_stride: usize,
) -> Result<(), EngineError> {
    let need = rows
        .checked_mul(row_stride)
        .ok_or_else(|| gpu_err("expert row layout overflow"))?;
    if dst.len() < need || src.len() < rows.saturating_mul(row_bytes) {
        return Err(gpu_err(
            "expert staging/temporary buffer too small for row copy",
        ));
    }
    for r in 0..rows {
        let s0 = r * row_bytes;
        let d0 = r * row_stride;
        dst[d0..d0 + row_bytes].copy_from_slice(&src[s0..s0 + row_bytes]);
    }
    Ok(())
}

fn read_expert_slice(
    dst: &mut [u8],
    tmp: &mut [u8],
    meta: &ExpertLayerMeta,
    expert: usize,
    file: &File,
) -> Result<(), EngineError> {
    let gate_off = meta
        .gate_file_off
        .ok_or_else(|| gpu_err("expert gate file offset unavailable"))?;
    let gate_start = gate_off
        .checked_add(
            (expert as u64)
                .checked_mul(meta.gate_per_expert_bytes as u64)
                .ok_or_else(|| gpu_err("expert gate offset overflow"))?,
        )
        .ok_or_else(|| gpu_err("expert gate offset overflow"))?;
    let gate_stride = meta.gate_row_words as usize * 4;
    let gate_rows = (meta.up_off_words as usize / meta.gate_row_words as usize)
        .checked_mul(2)
        .ok_or_else(|| gpu_err("expert gate row count overflow"))?;
    if gate_stride == meta.gate_row_bytes {
        let len = meta.gate_per_expert_bytes;
        if dst.len() < len {
            return Err(gpu_err("expert staging slot truncated for gate_up"));
        }
        read_exact_at(file, &mut dst[..len], gate_start)?;
    } else {
        let len = meta.gate_per_expert_bytes;
        if tmp.len() < len {
            return Err(gpu_err("expert read scratch truncated for gate_up"));
        }
        read_exact_at(file, &mut tmp[..len], gate_start)?;
        let region = meta.down_off_words as usize * 4;
        if dst.len() < region {
            return Err(gpu_err("expert staging slot truncated for gate_up rows"));
        }
        copy_strided_rows(
            &mut dst[..region],
            &tmp[..len],
            gate_rows,
            meta.gate_row_bytes,
            gate_stride,
        )?;
    }
    let down_off = meta
        .down_file_off
        .ok_or_else(|| gpu_err("expert down file offset unavailable"))?;
    let down_start = down_off
        .checked_add(
            (expert as u64)
                .checked_mul(meta.down_per_expert_bytes as u64)
                .ok_or_else(|| gpu_err("expert down offset overflow"))?,
        )
        .ok_or_else(|| gpu_err("expert down offset overflow"))?;
    let down_dst_off = meta.down_off_words as usize * 4;
    let down_stride = meta.down_row_words as usize * 4;
    let len = meta.down_per_expert_bytes;
    if down_stride == meta.down_row_bytes {
        if dst.len() < down_dst_off + len {
            return Err(gpu_err("expert staging slot truncated for down"));
        }
        read_exact_at(file, &mut dst[down_dst_off..down_dst_off + len], down_start)?;
    } else {
        if tmp.len() < len {
            return Err(gpu_err("expert read scratch truncated for down"));
        }
        read_exact_at(file, &mut tmp[..len], down_start)?;
        let down_rows = len / meta.down_row_bytes.max(1);
        copy_strided_rows(
            &mut dst[down_dst_off..],
            &tmp[..len],
            down_rows,
            meta.down_row_bytes,
            down_stride,
        )?;
    }
    Ok(())
}

fn pack_expert_slot(
    dst: &mut [u8],
    meta: &ExpertLayerMeta,
    expert: usize,
    gate_bytes: &[u8],
    down_bytes: &[u8],
) -> Result<(), EngineError> {
    let copy_rows = |dst: &mut [u8],
                     src: &[u8],
                     expert: usize,
                     per_expert: usize,
                     rows: usize,
                     row_bytes: usize,
                     row_words: u32|
     -> Result<(), EngineError> {
        let start = expert
            .checked_mul(per_expert)
            .ok_or_else(|| gpu_err("expert slice offset overflow"))?;
        let end = start
            .checked_add(per_expert)
            .ok_or_else(|| gpu_err("expert slice end overflow"))?;
        if end > src.len() {
            return Err(gpu_err(format!(
                "expert {expert} slice {start}..{end} exceeds tensor bytes {}",
                src.len()
            )));
        }
        let src_slice = &src[start..end];
        let stride = row_words as usize * 4;
        if stride == row_bytes {
            let need = rows
                .checked_mul(row_bytes)
                .ok_or_else(|| gpu_err("expert copy size overflow"))?;
            if dst.len() < need {
                return Err(gpu_err("expert staging slot truncated"));
            }
            dst[..need].copy_from_slice(&src_slice[..need]);
        } else {
            for r in 0..rows {
                let s0 = r
                    .checked_mul(row_bytes)
                    .ok_or_else(|| gpu_err("expert row offset overflow"))?;
                let d0 = r
                    .checked_mul(stride)
                    .ok_or_else(|| gpu_err("expert row offset overflow"))?;
                if d0 + row_bytes > dst.len() || s0 + row_bytes > src_slice.len() {
                    return Err(gpu_err("expert row copy out of bounds"));
                }
                dst[d0..d0 + row_bytes].copy_from_slice(&src_slice[s0..s0 + row_bytes]);
            }
        }
        Ok(())
    };
    let gate_rows = (meta.up_off_words as usize / meta.gate_row_words as usize)
        .checked_mul(2)
        .ok_or_else(|| gpu_err("expert gate row count overflow"))?;
    let gate_region_bytes = meta.down_off_words as usize * 4;
    if gate_region_bytes > dst.len() {
        return Err(gpu_err("expert gate region exceeds staging slot"));
    }
    copy_rows(
        &mut dst[..gate_region_bytes],
        gate_bytes,
        expert,
        meta.gate_per_expert_bytes,
        gate_rows,
        meta.gate_row_bytes,
        meta.gate_row_words,
    )?;
    let down_rows = meta.down_per_expert_bytes / meta.down_row_bytes.max(1);
    copy_rows(
        &mut dst[gate_region_bytes..],
        down_bytes,
        expert,
        meta.down_per_expert_bytes,
        down_rows,
        meta.down_row_bytes,
        meta.down_row_words,
    )?;
    Ok(())
}

fn gpu_state_bytes_at(
    shared: &DeepSeekV41GpuShared,
    capacity: usize,
) -> Result<usize, EngineError> {
    let st = StateLayout::new(&shared.cfg, capacity)?;
    let sc = ScratchLayout::new(&shared.cfg, capacity)?;
    let exp_act_words = MAX_PREFILL_BATCH
        .saturating_mul(shared.max_topk)
        .saturating_mul(shared.cfg.moe_inter.saturating_add(shared.cfg.n_embd));
    let readback_words = shared
        .cfg
        .n_vocab
        .max(shared.cfg.n_expert)
        .max(capacity.saturating_add(2))
        .max(4);
    let bytes = buffer_size((st.total_words as u64) * 4)
        .saturating_add(buffer_size((sc.total_words as u64) * 4))
        .saturating_add(buffer_size((IDS_WORDS as u64) * 4))
        .saturating_add(buffer_size((exp_act_words as u64) * 4))
        .saturating_add(readback_size(readback_words));
    usize::try_from(bytes).map_err(|_| gpu_err("per-slot state bytes overflow usize"))
}

pub struct DeepSeekV41GpuRunner {
    shared: Arc<DeepSeekV41GpuShared>,
    runner_id: u64,
    capacity: usize,
    pos: usize,
    tokens: Vec<u32>,
    engram: Option<Arc<EngramTable>>,
    token_map: Vec<u32>,
    pad_compressed: u32,
    engram_history: [u32; 3],
    shared_topk: Vec<i32>,
    shared_candidates: Vec<bool>,
    scratch: Arc<wgpu::Buffer>,
    ids: Arc<wgpu::Buffer>,
    exp_pool: Arc<wgpu::Buffer>,
    readback: Arc<wgpu::Buffer>,
    raw_bg: Arc<wgpu::BindGroup>,
    std_bgs: Vec<Arc<wgpu::BindGroup>>,
    dummy_bg: Arc<wgpu::BindGroup>,
    exp_pool_bg: Arc<wgpu::BindGroup>,
    vram_lru: VramSlotLru,
    staging: Vec<u8>,
    read_temps: Vec<u8>,
    logits: Vec<f32>,
    host_emb: Vec<f32>,
    engram_rows: Vec<u64>,
    engram_emb: Vec<f32>,
    prefill_chunk: usize,
    #[cfg(test)]
    fail_next_readback: std::cell::Cell<bool>,
}

impl Drop for DeepSeekV41GpuRunner {
    fn drop(&mut self) {
        let mut cache = self
            .shared
            .bg_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let id = self.runner_id as usize;
        cache.retain(|k, _| k[0] != id);
    }
}

impl DeepSeekV41GpuRunner {
    pub fn new(
        shared: Arc<DeepSeekV41GpuShared>,
        engram: Option<Arc<EngramTable>>,
        prefill_chunk: usize,
    ) -> Result<Self, EngineError> {
        let cfg = &shared.cfg;
        let mut token_map = Vec::new();
        let mut pad_compressed = 0u32;
        if !cfg.engram_layers.is_empty() {
            let raw = shared.gguf.tensor_bytes("engram_token_map")?;
            if raw.len() < cfg.n_vocab * 4 {
                return Err(gpu_err(format!(
                    "engram_token_map has {} bytes, expected {}",
                    raw.len(),
                    cfg.n_vocab * 4
                )));
            }
            token_map.reserve(cfg.n_vocab);
            for chunk in raw[..cfg.n_vocab * 4].chunks_exact(4) {
                token_map.push(u32::from_le_bytes(chunk.try_into().expect("4 bytes")));
            }
            if let Some(&pad) = token_map.get(cfg.engram_pad_token_id as usize) {
                if u64::from(pad) >= cfg.engram_compressed_vocab {
                    return Err(gpu_err(format!(
                        "engram_token_map[pad={}] = {pad} is outside the compressed vocab",
                        cfg.engram_pad_token_id
                    )));
                }
                pad_compressed = pad;
            }
            for (i, &v) in token_map.iter().enumerate() {
                if u64::from(v) >= cfg.engram_compressed_vocab {
                    return Err(gpu_err(format!(
                        "engram_token_map[{i}] = {v} is outside the compressed vocab {}",
                        cfg.engram_compressed_vocab
                    )));
                }
            }
        }
        if let Some(table) = &engram {
            if table.rows() != cfg.engram_table_rows {
                return Err(gpu_err(format!(
                    "Engram table has {} rows, config expects {}",
                    table.rows(),
                    cfg.engram_table_rows
                )));
            }
        }
        let device = &shared.device;
        let scope = ErrorScopeGuard::new(device);
        #[cfg(test)]
        if FAIL_NEXT_RUNNER_ALLOC.with(|flag| flag.replace(false)) {
            // Deterministic validation error captured by the runner error
            // scope (empty entries cannot satisfy the standard bind layout).
            let _ = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("loki-ds41-injected-runner-alloc-error"),
                layout: &shared.std_bgl,
                entries: &[],
            });
        }
        let runner_id = NEXT_RUNNER_ID.fetch_add(1, Ordering::Relaxed);
        let scratch = Arc::new(storage_buffer(
            device,
            "loki-ds41-scratch",
            shared.scratch_layout.total_words as u64 * 4,
        ));
        let state = Arc::new(storage_buffer(
            device,
            "loki-ds41-state",
            shared.state_layout.total_words as u64 * 4,
        ));
        let ids = Arc::new(storage_buffer(
            device,
            "loki-ds41-ids",
            IDS_WORDS as u64 * 4,
        ));
        let exp_pool = Arc::new(storage_buffer(
            device,
            "loki-ds41-exp-pool",
            shared.pool_bytes,
        ));
        let exp_act_words = MAX_PREFILL_BATCH
            .saturating_mul(shared.max_topk)
            .saturating_mul(cfg.moe_inter.saturating_add(cfg.n_embd));
        let exp_act = Arc::new(storage_buffer(
            device,
            "loki-ds41-exp-act",
            exp_act_words as u64 * 4,
        ));
        let readback = Arc::new(readback_buffer(
            device,
            "loki-ds41-readback",
            shared.readback_words,
        ));
        let raw_bg = Arc::new(shared.make_raw_bind_group(
            scratch.as_ref(),
            ids.as_ref(),
            exp_pool.as_ref(),
            exp_act.as_ref(),
        ));
        // Prebuild every standard bind group once per runner so dispatch
        // submission needs no per-dispatch lock/hash/validation lookups.
        let mut std_bgs: Vec<Arc<wgpu::BindGroup>> = Vec::with_capacity(shared.dense.len());
        for weight in &shared.dense {
            std_bgs.push(shared.bind_group_for(
                runner_id,
                [
                    &weight.buffer,
                    scratch.as_ref(),
                    state.as_ref(),
                    &shared.aux,
                    ids.as_ref(),
                    exp_pool.as_ref(),
                    exp_act.as_ref(),
                    &shared.dummy,
                ],
            )?);
        }
        let dummy_bg = shared.bind_group_for(
            runner_id,
            [
                &shared.dummy,
                scratch.as_ref(),
                state.as_ref(),
                &shared.aux,
                ids.as_ref(),
                exp_pool.as_ref(),
                exp_act.as_ref(),
                &shared.dummy,
            ],
        )?;
        let exp_pool_bg = shared.bind_group_for(
            runner_id,
            [
                exp_pool.as_ref(),
                scratch.as_ref(),
                state.as_ref(),
                &shared.aux,
                ids.as_ref(),
                exp_pool.as_ref(),
                exp_act.as_ref(),
                &shared.dummy,
            ],
        )?;
        // Initial route ids are overwritten per layer by the staging path;
        // seed them with the active wave slots for clarity/determinism.
        let route_ids: Vec<u32> = (0..shared.max_topk as u32).collect();
        shared.queue.write_buffer(
            ids.as_ref(),
            ROUTE_WORD_OFF as u64 * 4,
            bytemuck::cast_slice(&route_ids),
        );
        let scope_errors = scope.finish();
        if let Some(error) = scope_errors.validation {
            return Err(gpu_err(format!(
                "wgpu validation error while allocating runner buffers: {error}"
            )));
        }
        if let Some(error) = scope_errors.oom {
            return Err(gpu_err(format!(
                "GPU VRAM allocation failed while allocating runner buffers ({error}); lower --ctx-size/--max-slots or use --device cpu"
            )));
        }
        let staging = vec![0u8; shared.max_topk * shared.slot_bytes as usize];
        let read_temps = vec![
            0u8;
            shared
                .max_topk
                .saturating_mul(shared.max_expert_slice_bytes)
        ];
        let logits = vec![0.0f32; cfg.n_vocab];
        let host_emb = vec![0.0f32; cfg.n_embd];
        let hash_cols = cfg.engram_hash_cols();
        let engram_rows = vec![0u64; hash_cols];
        let engram_emb = vec![0.0f32; hash_cols * cfg.engram_head_dim];
        let engram_history = [pad_compressed; 3];
        let capacity = shared.capacity;
        let vram_lru = VramSlotLru::new(shared.pool_slots as usize);
        Ok(Self {
            shared,
            runner_id,
            capacity,
            pos: 0,
            tokens: Vec::new(),
            engram,
            token_map,
            pad_compressed,
            engram_history,
            shared_topk: Vec::new(),
            shared_candidates: Vec::new(),
            scratch,
            ids,
            exp_pool,
            readback,
            raw_bg,
            std_bgs,
            dummy_bg,
            exp_pool_bg,
            vram_lru,
            staging,
            read_temps,
            logits,
            host_emb,
            engram_rows,
            engram_emb,
            prefill_chunk: prefill_chunk.max(1),
            #[cfg(test)]
            fail_next_readback: std::cell::Cell::new(false),
        })
    }

    pub fn summary(&self) -> DeepSeekV41GpuSummary {
        let mut s = self.shared.summary.clone();
        s.prefill_chunk = self.prefill_chunk;
        s
    }

    pub fn config(&self) -> &DeepSeekV41Config {
        &self.shared.cfg
    }

    pub fn vram_expert_cache_stats(&self) -> VramCacheStats {
        self.vram_lru.stats()
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.tokens.clear();
        self.engram_history = [self.pad_compressed; 3];
        self.shared_topk.clear();
        self.shared_candidates.clear();
    }

    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(gpu_err(format!(
                "rewind position {pos} exceeds current position {}",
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
            .ok_or_else(|| gpu_err(format!("rewind prefix of {pos} tokens is unavailable")))?
            .to_vec();
        self.reset();
        for (i, &token) in prefix.iter().enumerate() {
            if let Err(error) = self.forward_inner(token, i, false) {
                self.reset();
                return Err(error);
            }
        }
        Ok(())
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        gpu_state_bytes_at(&self.shared, capacity).unwrap_or(0)
    }

    pub fn kv_bytes(&self) -> usize {
        self.state_bytes_at(self.capacity)
    }

    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F32
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f32 (latent)"
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn engram_table(&self) -> Option<&Arc<EngramTable>> {
        self.engram.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn debug_arm_readback_failure(&mut self) {
        self.fail_next_readback.set(true);
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if pos != self.pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        self.forward_inner(token, pos, true)?;
        Ok(&self.logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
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
        for &token in tokens {
            if token as usize >= self.shared.cfg.n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        // Layer-major batched prefill is used for raw-expert fixtures/models
        // whenever the chunk setting permits at least two tokens; the F32
        // synthetic fixture and `--prefill-chunk 1` stay on the exact
        // token-sequential path.
        let batched_prefill =
            self.prefill_chunk > 1
                && self.shared.expert_layers.iter().all(|m| {
                    m.gate_kind != RawExpertKind::F32 && m.down_kind != RawExpertKind::F32
                });
        let mut idx = 0usize;
        while idx < tokens.len() {
            let chunk_end = (idx + self.prefill_chunk).min(tokens.len());
            if batched_prefill {
                let mut local = idx;
                while local < chunk_end {
                    let take = (chunk_end - local).min(MAX_PREFILL_BATCH);
                    let want = need_last_logits && local + take == tokens.len();
                    if take == 1 {
                        self.forward_inner(tokens[local], start_pos + local, want)?;
                    } else {
                        let slice = &tokens[local..local + take];
                        if let Err(error) =
                            self.forward_prefill_chunk(slice, start_pos + local, want)
                        {
                            self.reset();
                            return Err(error);
                        }
                        self.pos = start_pos + local + take;
                        self.tokens.extend_from_slice(slice);
                    }
                    local += take;
                }
            } else {
                for local in idx..chunk_end {
                    let want = need_last_logits && local + 1 == tokens.len();
                    self.forward_inner(tokens[local], start_pos + local, want)?;
                }
            }
            idx = chunk_end;
        }
        Ok(if need_last_logits {
            Some(self.logits.clone())
        } else {
            None
        })
    }

    fn forward_inner(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        if token as usize >= self.shared.cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos != self.pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        if let Err(error) = self.forward_gpu(token, pos, need_logits) {
            self.reset();
            return Err(error);
        }
        self.pos = pos + 1;
        self.tokens.push(token);
        Ok(())
    }

    fn map_readback(&self, rb: &wgpu::Buffer, count: usize) -> Result<Vec<f32>, EngineError> {
        #[cfg(test)]
        if self.fail_next_readback.replace(false) {
            return Err(gpu_err("injected readback failure"));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = (count * 4) as u64;
        if bytes > rb.size() {
            return Err(gpu_err(format!(
                "readback of {bytes} bytes exceeds buffer {} bytes",
                rb.size()
            )));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        rb.slice(0..bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = self.shared.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| gpu_err("readback callback dropped"))?
            .map_err(|e| gpu_err(format!("readback map failed: {e}")))?;
        let out: Vec<f32> = {
            let view = rb.slice(0..bytes).get_mapped_range();
            view.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        rb.unmap();
        Ok(out)
    }

    fn read_f32(&self, rb: &wgpu::Buffer, count: usize) -> Result<Vec<f32>, EngineError> {
        self.map_readback(rb, count)
    }

    fn stage_expert_keys(&mut self, layer: usize, keys: &[u32]) -> Result<Vec<u32>, EngineError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let shared = Arc::clone(&self.shared);
        let meta = &shared.expert_layers[layer];
        let slot_bytes = shared.slot_bytes as usize;
        let staging_slots = keys.len().min(shared.max_topk).max(1);
        let need = staging_slots
            .checked_mul(slot_bytes)
            .ok_or_else(|| gpu_err("expert staging size overflow"))?;
        if self.staging.len() < need {
            self.staging.resize(need, 0);
        }
        let gate_bytes = shared.gguf.tensor_bytes(&meta.gate_tensor)?;
        let down_bytes = shared.gguf.tensor_bytes(&meta.down_tensor)?;
        let mut staging = std::mem::take(&mut self.staging);
        let mut lru = std::mem::replace(&mut self.vram_lru, VramSlotLru::new(0));
        let mut slots_by_unique = vec![0u32; keys.len()];
        let outcome: Result<Vec<u32>, EngineError> = (|| {
            let mut unique_keys: Vec<u32> = Vec::with_capacity(keys.len());
            let mut pair_unique: Vec<usize> = Vec::with_capacity(keys.len());
            for &key in keys {
                if let Some(pos) = unique_keys.iter().position(|&k| k == key) {
                    pair_unique.push(pos);
                } else {
                    pair_unique.push(unique_keys.len());
                    unique_keys.push(key);
                }
            }
            slots_by_unique.resize(unique_keys.len(), 0);
            let mut miss_unique: Vec<usize> = Vec::with_capacity(unique_keys.len());
            for (ui, &key) in unique_keys.iter().enumerate() {
                if let Some(slot) = lru.lookup(key) {
                    slots_by_unique[ui] = slot as u32;
                    continue;
                }
                let mut staged_from_host = false;
                if let Some(cache) = &shared.host_cache {
                    let exp_pool = self.exp_pool.as_ref();
                    let queue = shared.queue.as_ref();
                    staged_from_host = cache
                        .with_slot(key, |data| {
                            let (slot, _) = lru.insert(key);
                            queue.write_buffer(exp_pool, (slot * slot_bytes) as u64, data);
                            slots_by_unique[ui] = slot as u32;
                        })
                        .is_some();
                    if !staged_from_host {
                        cache.note_miss();
                    }
                }
                if !staged_from_host {
                    miss_unique.push(ui);
                }
            }
            let chunk_slots = shared.max_topk.max(1);
            for chunk in miss_unique.chunks(chunk_slots) {
                let n = chunk.len();
                if let Some(file) = &shared.expert_file {
                    let mut temps = std::mem::take(&mut self.read_temps);
                    let max_slice = shared.max_expert_slice_bytes;
                    if temps.len() < n * max_slice {
                        temps.resize(n * max_slice, 0);
                    }
                    struct ReadPtrs(*mut u8, *mut u8);
                    // SAFETY: each miss in the chunk has a distinct staging
                    // slot and a distinct scratch slice in `read_temps`.
                    unsafe impl Send for ReadPtrs {}
                    unsafe impl Sync for ReadPtrs {}
                    let ptrs = ReadPtrs(staging.as_mut_ptr(), temps.as_mut_ptr());
                    let ptr_ref = &ptrs;
                    let file_ref = file.as_ref();
                    let task = |ci: usize, expert: usize| -> Result<(), EngineError> {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                ptr_ref.0.add(ci * slot_bytes),
                                slot_bytes,
                            )
                        };
                        let tmp = unsafe {
                            std::slice::from_raw_parts_mut(ptr_ref.1.add(ci * max_slice), max_slice)
                        };
                        read_expert_slice(dst, tmp, meta, expert, file_ref)
                    };
                    if n > 1 {
                        use rayon::prelude::*;
                        let results: Vec<Result<(), EngineError>> = chunk
                            .par_iter()
                            .enumerate()
                            .map(|(ci, &ui)| {
                                let expert =
                                    (unique_keys[ui] % shared.cfg.n_expert as u32) as usize;
                                task(ci, expert)
                            })
                            .collect();
                        for res in results {
                            res?;
                        }
                    } else {
                        let expert = (unique_keys[chunk[0]] % shared.cfg.n_expert as u32) as usize;
                        task(0, expert)?;
                    }
                    self.read_temps = temps;
                } else if n > 1 {
                    struct StagingPtr(*mut u8);
                    // SAFETY: each chunk entry has a distinct staging slot.
                    unsafe impl Send for StagingPtr {}
                    unsafe impl Sync for StagingPtr {}
                    let ptr = StagingPtr(staging.as_mut_ptr());
                    use rayon::prelude::*;
                    let ptr_ref = &ptr;
                    let results: Vec<Result<(), EngineError>> = chunk
                        .par_iter()
                        .enumerate()
                        .map(|(ci, &ui)| {
                            let expert = (unique_keys[ui] % shared.cfg.n_expert as u32) as usize;
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    ptr_ref.0.add(ci * slot_bytes),
                                    slot_bytes,
                                )
                            };
                            pack_expert_slot(dst, meta, expert, gate_bytes, down_bytes)
                        })
                        .collect();
                    for res in results {
                        res?;
                    }
                } else {
                    let expert = (unique_keys[chunk[0]] % shared.cfg.n_expert as u32) as usize;
                    let dst = &mut staging[..slot_bytes];
                    pack_expert_slot(dst, meta, expert, gate_bytes, down_bytes)?;
                }
                for (ci, &ui) in chunk.iter().enumerate() {
                    let key = unique_keys[ui];
                    let chunk_bytes = &staging[ci * slot_bytes..(ci + 1) * slot_bytes];
                    let (slot, _evicted) = lru.insert(key);
                    shared.queue.write_buffer(
                        self.exp_pool.as_ref(),
                        (slot * slot_bytes) as u64,
                        chunk_bytes,
                    );
                    if let Some(cache) = &shared.host_cache {
                        cache.insert(key, chunk_bytes);
                    }
                    slots_by_unique[ui] = slot as u32;
                }
            }
            Ok(pair_unique.iter().map(|&ui| slots_by_unique[ui]).collect())
        })();
        self.vram_lru = lru;
        self.staging = staging;
        outcome
    }

    fn stage_experts(&mut self, layer: usize, selected: &[usize]) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let n_expert = shared.cfg.n_expert;
        let keys: Vec<u32> = selected
            .iter()
            .map(|&expert| (layer * n_expert + expert) as u32)
            .collect();
        let route = self.stage_expert_keys(layer, &keys)?;
        shared.queue.write_buffer(
            self.ids.as_ref(),
            ROUTE_WORD_OFF as u64 * 4,
            bytemuck::cast_slice(&route),
        );
        Ok(())
    }

    /// Layer-major batched prompt prefill for 2..=`MAX_PREFILL_BATCH` tokens.
    /// Every token keeps its sequential state semantics (window ring, compressor
    /// partial groups, index cache, candidate mask); dense projections, shared
    /// and routed expert weights are applied to all tokens of the batch in one
    /// dispatch so each weight block is decoded/uploaded once per batch.
    fn forward_prefill_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let sc = &shared.scratch_layout;
        let bl = &sc.batch;
        let st = &shared.state_layout;
        let runner_id = self.runner_id;
        let bufs = RunnerGpuBufs {
            scratch: Arc::clone(&self.scratch),
            ids: Arc::clone(&self.ids),
            readback: Arc::clone(&self.readback),
            raw_bg: Arc::clone(&self.raw_bg),
            std_bgs: self.std_bgs.clone(),
            dummy_bg: Arc::clone(&self.dummy_bg),
            exp_pool_bg: Arc::clone(&self.exp_pool_bg),
        };
        let batch_size = tokens.len();
        if batch_size < 2 || batch_size > MAX_PREFILL_BATCH {
            return Err(gpu_err(format!(
                "batched prefill size {batch_size} outside 2..={MAX_PREFILL_BATCH}"
            )));
        }
        let end_pos = start_pos
            .checked_add(batch_size)
            .ok_or_else(|| gpu_err("prefill position overflow"))?;
        if end_pos > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end_pos,
                capacity: self.capacity,
            });
        }
        let hidden = cfg.n_embd;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let rd = cfg.rope_dim;
        let eps = cfg.rms_eps;
        let q_dim = cfg.q_dim();
        let group_dim = cfg.output_group_dim();
        let o_groups = cfg.o_groups;
        let o_lora = cfg.o_lora_rank;
        let window = cfg.window;
        let ih = cfg.index_heads;
        let id = cfg.index_head_dim;
        let mix = cfg.hc_mix_count();
        let max_ngram = cfg.engram_max_ngram;
        let n_expert = cfg.n_expert;
        let topk = cfg.n_expert_used.min(n_expert);
        let inv_sqrt_hidden = 1.0 / (hidden as f32).sqrt();

        let b_stack = sc.batch_base + bl.stack;
        let b_xin = sc.batch_base + bl.xin;
        let b_qr = sc.batch_base + bl.qr;
        let b_q = sc.batch_base + bl.q;
        let b_kv = sc.batch_base + bl.kv;
        let b_comp_kv = sc.batch_base + bl.comp_kv;
        let b_attn_out = sc.batch_base + bl.attn_out;
        let b_o_concat = sc.batch_base + bl.o_concat;
        let b_a = sc.batch_base + bl.a;
        let b_gate = sc.batch_base + bl.gate;
        let b_up = sc.batch_base + bl.up;
        let b_h = sc.batch_base + bl.h;
        let b_router = sc.batch_base + bl.router;
        let b_latent = sc.batch_base + bl.latent;
        let b_pooled = sc.batch_base + bl.pooled;
        let b_comp_tmp = sc.batch_base + bl.comp_tmp;
        let b_idx_q = sc.batch_base + bl.idx_q;
        let b_idx_k = sc.batch_base + bl.idx_k;
        let b_idx_weights = sc.batch_base + bl.idx_weights;
        let b_engram_emb = sc.batch_base + bl.engram_emb;
        let b_engram_kv = sc.batch_base + bl.engram_kv;
        let b_pre_mix = sc.batch_base + bl.pre_mix;
        let b_w_attn_pre = sc.batch_base + bl.w_attn_pre;
        let b_w_attn_post = sc.batch_base + bl.w_attn_post;
        let b_w_attn_comb = sc.batch_base + bl.w_attn_comb;
        let b_w_ffn_post = sc.batch_base + bl.w_ffn_post;
        let b_w_ffn_comb = sc.batch_base + bl.w_ffn_comb;
        let b_hc_proj = sc.batch_base + bl.hc_proj;
        let b_weights = sc.batch_base + bl.weights;
        let stack_stride = hc * hidden;
        let q_dim_stride = q_dim;
        let o_concat_stride = o_groups * o_lora;
        let idx_q_stride = ih * id;
        let engram_cols = cfg.engram_hash_cols();
        let engram_emb_stride = engram_cols * cfg.engram_head_dim;
        let engram_kv_stride = (hc + 1) * hidden;
        let tok = |base: u32, t: usize, stride: usize| -> u32 { base + (t * stride) as u32 };

        // Token embeddings (host dequantized once per token).
        {
            let view = mat_view(&shared.gguf, "token_embd.weight")?;
            for (t, &token) in tokens.iter().enumerate() {
                if token as usize >= view.rows {
                    return Err(EngineError::InvalidToken(token));
                }
                let start = token as usize * view.row_bytes;
                let row = view
                    .bytes
                    .get(start..start + view.row_bytes)
                    .ok_or_else(|| gpu_err("embedding row out of range"))?;
                dequantize_row(view.ty, row, &mut self.host_emb)?;
                shared.queue.write_buffer(
                    bufs.scratch.as_ref(),
                    tok(b_xin, t, hidden) as u64 * 4,
                    bytemuck::cast_slice(&self.host_emb),
                );
            }
        }
        // Engram compressed-token history table for every token in the batch,
        // advancing the same 3-token history as the sequential path.
        let mut cvals_table = vec![[self.pad_compressed; 8]; batch_size];
        let mut hist_tokens = self.engram_history;
        if !self.token_map.is_empty() {
            for (t, &token) in tokens.iter().enumerate() {
                let c_new = self.token_map[token as usize];
                cvals_table[t][0] = c_new;
                for i in 1..max_ngram.min(8) {
                    cvals_table[t][i] = hist_tokens[i - 1];
                }
                hist_tokens = [c_new, hist_tokens[0], hist_tokens[1]];
            }
        }
        let mut token_topk: Vec<Vec<i32>> = vec![Vec::new(); batch_size];
        let mut token_candidates: Vec<Vec<bool>> = vec![Vec::new(); batch_size];

        for layer in 0..cfg.n_layer {
            let lw = &shared.layers[layer];
            let ratio = cfg.compress_ratios[layer] as usize;
            let is_src = cfg.is_kv_source(layer);
            let is_idx_src = cfg.is_index_source(layer);
            let owns_key = cfg.owns_index_key(layer);
            let engram_idx = cfg.engram_layer_index(layer);
            let mut batch = Batch::new(&shared, runner_id, &bufs);
            if layer == 0 {
                for t in 0..batch_size {
                    batch.copy_f32(
                        2,
                        shared.aux_layout.identity_pre,
                        0,
                        tok(b_pre_mix, t, hc),
                        hc as u32,
                    )?;
                    batch.embed_expand(
                        hidden,
                        hc,
                        tok(b_xin, t, hidden),
                        tok(b_stack, t, stack_stride),
                    )?;
                }
            }
            if let Some(li) = engram_idx {
                if let Some(table) = &self.engram {
                    let layer_base: u64 = cfg.engram_num_embeddings[..li].iter().sum();
                    let m_start = li * max_ngram;
                    let p_start = li * engram_cols;
                    for t in 0..batch_size {
                        engram_hash_rows(
                            layer_base,
                            &cvals_table[t][..max_ngram],
                            &cfg.engram_multipliers[m_start..m_start + max_ngram],
                            &cfg.engram_primes[p_start..p_start + engram_cols],
                            &cfg.engram_offsets[p_start..p_start + engram_cols],
                            cfg.engram_n_heads,
                            max_ngram,
                            &mut self.engram_rows,
                        );
                        table.lookup(&self.engram_rows, &mut self.engram_emb)?;
                        shared.queue.write_buffer(
                            bufs.scratch.as_ref(),
                            tok(b_engram_emb, t, engram_emb_stride) as u64 * 4,
                            bytemuck::cast_slice(&self.engram_emb),
                        );
                    }
                    let kv_id = lw
                        .engram_kv
                        .ok_or_else(|| gpu_err("missing Engram projection tensor"))?;
                    batch.gemv_batch(
                        kv_id,
                        (hc + 1) * hidden,
                        engram_emb_stride,
                        0,
                        b_engram_emb,
                        b_engram_kv,
                        engram_emb_stride as u32,
                        engram_kv_stride as u32,
                        batch_size,
                    )?;
                    let gate_off = lw
                        .engram_gate
                        .ok_or_else(|| gpu_err("missing Engram gate weights"))?;
                    for t in 0..batch_size {
                        batch.engram_gate(
                            hidden,
                            hc,
                            tok(b_stack, t, stack_stride),
                            tok(b_engram_kv, t, engram_kv_stride),
                            gate_off,
                            eps,
                            inv_sqrt_hidden,
                        )?;
                    }
                }
            }
            // Attention sub-block: batched dense projections.
            batch.gemv_batch(
                lw.hc_attn_fn,
                mix,
                stack_stride,
                0,
                b_stack,
                b_hc_proj,
                stack_stride as u32,
                mix as u32,
                batch_size,
            )?;
            for t in 0..batch_size {
                batch.hc_mixes(
                    hc,
                    hidden,
                    tok(b_stack, t, stack_stride),
                    tok(b_hc_proj, t, mix),
                    lw.hc_attn_base,
                    lw.hc_attn_scale,
                    cfg.hc_iters,
                    cfg.hc_eps,
                    eps,
                    tok(b_w_attn_pre, t, hc),
                    tok(b_w_attn_post, t, hc),
                    tok(b_w_attn_comb, t, hc * hc),
                )?;
                batch.hc_pre_norm(
                    hidden,
                    hc,
                    tok(b_stack, t, stack_stride),
                    tok(b_pre_mix, t, hc),
                    lw.attn_norm,
                    eps,
                    tok(b_xin, t, hidden),
                )?;
            }
            batch.gemv_batch(
                lw.q_a,
                cfg.q_lora_rank,
                hidden,
                0,
                b_xin,
                b_qr,
                hidden as u32,
                cfg.q_lora_rank as u32,
                batch_size,
            )?;
            for t in 0..batch_size {
                batch.rms_norm(
                    cfg.q_lora_rank,
                    tok(b_qr, t, cfg.q_lora_rank),
                    lw.q_a_norm,
                    eps,
                    tok(b_qr, t, cfg.q_lora_rank),
                )?;
            }
            batch.gemv_batch(
                lw.q_b,
                q_dim,
                cfg.q_lora_rank,
                0,
                b_qr,
                b_q,
                cfg.q_lora_rank as u32,
                q_dim as u32,
                batch_size,
            )?;
            for t in 0..batch_size {
                batch.rope(
                    tok(b_q, t, q_dim),
                    cfg.n_head,
                    hd,
                    rd,
                    start_pos + t,
                    lw.inv_freq,
                    false,
                )?;
            }
            batch.gemv_batch(
                lw.kv,
                hd,
                hidden,
                0,
                b_xin,
                b_kv,
                hidden as u32,
                hd as u32,
                batch_size,
            )?;
            for t in 0..batch_size {
                let pos = start_pos + t;
                batch.rms_norm(hd, tok(b_kv, t, hd), lw.kv_norm, eps, tok(b_kv, t, hd))?;
                batch.rope(tok(b_kv, t, hd), 1, hd, rd, pos, lw.inv_freq, false)?;
                batch.qd_fp8_32(tok(b_kv, t, hd), hd)?;
            }
            if ratio > 0 && is_src {
                let ck = lw
                    .comp_kv
                    .ok_or_else(|| gpu_err("missing compressor kv tensor"))?;
                if ratio == 1 {
                    batch.gemv_batch(
                        ck,
                        hd,
                        hidden,
                        0,
                        b_xin,
                        b_latent,
                        hidden as u32,
                        hd as u32,
                        batch_size,
                    )?;
                } else {
                    let cg = lw
                        .comp_gate
                        .ok_or_else(|| gpu_err("missing compressor gate tensor"))?;
                    batch.gemv_batch(
                        ck,
                        hd,
                        hidden,
                        0,
                        b_xin,
                        b_comp_kv,
                        hidden as u32,
                        hd as u32,
                        batch_size,
                    )?;
                    batch.gemv_batch(
                        cg,
                        hd,
                        hidden,
                        0,
                        b_xin,
                        b_pooled,
                        hidden as u32,
                        hd as u32,
                        batch_size,
                    )?;
                }
            }
            let mut latent_ready = [false; MAX_PREFILL_BATCH];
            if ratio > 0 {
                for t in 0..batch_size {
                    let pos = start_pos + t;
                    if is_src {
                        let cn = lw
                            .comp_norm
                            .ok_or_else(|| gpu_err("missing compressor norm weights"))?;
                        if ratio == 1 {
                            batch.rms_norm(
                                hd,
                                tok(b_latent, t, hd),
                                cn,
                                eps,
                                tok(b_latent, t, hd),
                            )?;
                            latent_ready[t] = true;
                        } else {
                            let slot = pos % ratio;
                            let pk = st.partial_kv[layer]
                                .ok_or_else(|| gpu_err("missing compressor kv state"))?;
                            let ps = st.partial_score[layer]
                                .ok_or_else(|| gpu_err("missing compressor score state"))?;
                            batch.copy_f32(
                                0,
                                tok(b_comp_kv, t, hd),
                                1,
                                pk + (slot * hd) as u32,
                                hd as u32,
                            )?;
                            batch.copy_f32(
                                0,
                                tok(b_pooled, t, hd),
                                1,
                                ps + (slot * hd) as u32,
                                hd as u32,
                            )?;
                            if (pos + 1) % ratio == 0 {
                                batch.compressor_pool_norm(
                                    ratio,
                                    hd,
                                    pk,
                                    ps,
                                    cn,
                                    eps,
                                    tok(b_latent, t, hd),
                                    tok(b_comp_tmp, t, hd),
                                )?;
                                latent_ready[t] = true;
                            }
                        }
                    }
                    if latent_ready[t] && owns_key {
                        let ik = lw
                            .idx_k
                            .ok_or_else(|| gpu_err("missing indexer key tensor"))?;
                        let kn = lw
                            .idx_knorm
                            .ok_or_else(|| gpu_err("missing indexer key norm weights"))?;
                        batch.gemv(ik, id, hd, 0, tok(b_latent, t, hd), tok(b_idx_k, t, id))?;
                        batch.rms_norm(id, tok(b_idx_k, t, id), kn, eps, tok(b_idx_k, t, id))?;
                        let group_pos = pos + 1 - ratio;
                        batch.rope(
                            tok(b_idx_k, t, id),
                            1,
                            id,
                            rd,
                            group_pos,
                            lw.inv_freq,
                            false,
                        )?;
                        batch.qd_fp4_32_e8m0(tok(b_idx_k, t, id), id)?;
                        let off = st.index[layer]
                            .ok_or_else(|| gpu_err("missing index key cache state"))?;
                        let row_j = (pos + 1) / ratio - 1;
                        batch.copy_f32(
                            0,
                            tok(b_idx_k, t, id),
                            1,
                            off + (row_j * id) as u32,
                            id as u32,
                        )?;
                    }
                    if latent_ready[t] {
                        let group_pos = pos + 1 - ratio;
                        batch.rope(
                            tok(b_latent, t, hd),
                            1,
                            hd,
                            rd,
                            group_pos,
                            lw.inv_freq,
                            false,
                        )?;
                        batch.qd_fp4_16_e4m3(tok(b_latent, t, hd), hd)?;
                        let coff = st.compress[layer]
                            .ok_or_else(|| gpu_err("missing compressed kv cache state"))?;
                        let row_j = (pos + 1) / ratio - 1;
                        batch.copy_f32(
                            0,
                            tok(b_latent, t, hd),
                            1,
                            coff + (row_j * hd) as u32,
                            hd as u32,
                        )?;
                    }
                }
            }
            if is_idx_src {
                let iqb = lw
                    .idx_q_b
                    .ok_or_else(|| gpu_err("missing indexer query tensor"))?;
                let ipr = lw
                    .idx_proj
                    .ok_or_else(|| gpu_err("missing indexer projection tensor"))?;
                batch.gemv_batch(
                    iqb,
                    ih * id,
                    cfg.q_lora_rank,
                    0,
                    b_qr,
                    b_idx_q,
                    cfg.q_lora_rank as u32,
                    idx_q_stride as u32,
                    batch_size,
                )?;
                batch.gemv_batch(
                    ipr,
                    ih,
                    hidden,
                    0,
                    b_xin,
                    b_idx_weights,
                    hidden as u32,
                    ih as u32,
                    batch_size,
                )?;
                for t in 0..batch_size {
                    let pos = start_pos + t;
                    batch.rope(
                        tok(b_idx_q, t, idx_q_stride),
                        ih,
                        id,
                        rd,
                        pos,
                        lw.inv_freq,
                        false,
                    )?;
                    batch.qd_fp4_32_e8m0(tok(b_idx_q, t, idx_q_stride), ih * id)?;
                }
            }
            batch.submit()?;

            let candidate_enabled = cfg.candidate_topk_blocks > 0
                && cfg
                    .index_source_layers
                    .contains(&cfg.candidate_source_layer);
            if is_idx_src {
                let owner = cfg
                    .index_key_owner(layer)
                    .ok_or_else(|| gpu_err(format!("layer {layer} has no index key owner")))?;
                let owner_ratio = cfg.compress_ratios[owner] as usize;
                let koff =
                    st.index[owner].ok_or_else(|| gpu_err("missing index key cache state"))?;
                let w_scale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
                for t in 0..batch_size {
                    let pos = start_pos + t;
                    let n_idx = if owner_ratio > 0 {
                        (pos + 1) / owner_ratio
                    } else {
                        0
                    };
                    token_topk[t].clear();
                    if n_idx == 0 {
                        continue;
                    }
                    let mut sbatch = Batch::new(&shared, runner_id, &bufs);
                    sbatch.indexer_scores(
                        n_idx,
                        ih,
                        id,
                        tok(b_idx_q, t, idx_q_stride),
                        koff,
                        tok(b_idx_weights, t, ih),
                        w_scale,
                        sc.idx_scores,
                    )?;
                    sbatch.copy_to_readback(sc.idx_scores, 0, n_idx as u32);
                    sbatch.submit()?;
                    let mut scores = self.read_f32(&bufs.readback, n_idx)?;
                    if candidate_enabled && layer == cfg.candidate_source_layer {
                        let mut mask = vec![false; n_idx];
                        select_candidate_mask(
                            &scores,
                            n_idx,
                            cfg.candidate_topk_blocks,
                            cfg.candidate_block_size,
                            &mut mask,
                        );
                        token_candidates[t] = mask;
                    } else if candidate_enabled && layer > cfg.candidate_source_layer {
                        for (ti, score) in scores.iter_mut().enumerate() {
                            let keep = token_candidates[t].get(ti).copied().unwrap_or(false);
                            if !keep {
                                *score = f32::NEG_INFINITY;
                            }
                        }
                    }
                    let reveal = cfg.index_topk.min(n_idx);
                    let picked = topk_sorted_indices(&scores, reveal);
                    token_topk[t].reserve(picked.len());
                    for idx in picked {
                        token_topk[t].push((idx + window) as i32);
                    }
                }
            }

            let src_for_layer = cfg.kv_source_for(layer);
            let comp_base = if ratio > 0 {
                src_for_layer.and_then(|s| st.compress[s]).unwrap_or(0)
            } else {
                0
            };
            let window_base = st.window_base + ((layer * window * hd) as u32);
            let mut refs_counts = vec![0usize; batch_size];
            for t in 0..batch_size {
                let pos = start_pos + t;
                let mut refs: Vec<u32> = Vec::with_capacity(window + cfg.index_topk);
                let window_rows = (pos + 1).min(window);
                let oldest = if pos + 1 >= window {
                    (pos + 1) % window
                } else {
                    0
                };
                for i in 0..window_rows {
                    refs.push(((oldest + i) % window) as u32);
                }
                if ratio > 0 {
                    let src = src_for_layer
                        .ok_or_else(|| gpu_err(format!("no kv source for layer {layer}")))?;
                    let src_ratio = cfg.compress_ratios[src] as usize;
                    let count = if src_ratio > 0 {
                        (pos + 1) / src_ratio
                    } else {
                        0
                    };
                    let max_rows = st.compress_rows[src];
                    for &idx in &token_topk[t] {
                        if idx < 0 {
                            continue;
                        }
                        let iu = idx as usize;
                        if iu < window {
                            continue;
                        }
                        let tt = iu - window;
                        if tt < count && tt < max_rows {
                            refs.push(0x8000_0000u32 | (tt as u32));
                        }
                    }
                }
                if refs.len() > MAX_ATTN_REFS {
                    return Err(gpu_err(format!(
                        "attention ref list has {} entries, max {MAX_ATTN_REFS}",
                        refs.len()
                    )));
                }
                if !refs.is_empty() {
                    shared.queue.write_buffer(
                        bufs.ids.as_ref(),
                        (t as u32 * REFS_TOKEN_STRIDE) as u64 * 4,
                        bytemuck::cast_slice(&refs),
                    );
                }
                refs_counts[t] = refs.len();
            }

            // Sparse attention, output projections, FFN mixes and router.
            let mut abatch = Batch::new(&shared, runner_id, &bufs);
            for t in 0..batch_size {
                let pos = start_pos + t;
                // Write this token's window KV only immediately before its
                // own attention so later tokens in the batch cannot overwrite
                // ring slots still visible to earlier tokens.
                let win_slot = pos % window;
                let win_dst = st.window_base + ((layer * window + win_slot) * hd) as u32;
                abatch.copy_f32(0, tok(b_kv, t, hd), 1, win_dst, hd as u32)?;
                abatch.sparse_attn(
                    cfg.n_head,
                    hd,
                    refs_counts[t],
                    tok(b_q, t, q_dim),
                    tok(b_attn_out, t, q_dim),
                    window_base,
                    comp_base,
                    lw.sinks,
                    (hd as f32).sqrt().recip(),
                    (t as u32) * REFS_TOKEN_STRIDE,
                    1,
                )?;
                abatch.rope(
                    tok(b_attn_out, t, q_dim),
                    cfg.n_head,
                    hd,
                    rd,
                    pos,
                    lw.inv_freq,
                    true,
                )?;
                abatch.qd_fp8_32(tok(b_attn_out, t, q_dim), q_dim)?;
            }
            let oa_kind = shared.dense[lw.o_a as usize].kind;
            let oa_rw = oa_kind.row_words(group_dim)?;
            for g in 0..o_groups {
                let w_off = ((g * o_lora) as u32)
                    .checked_mul(oa_rw)
                    .ok_or_else(|| gpu_err("output_a row offset overflow"))?;
                abatch.gemv_batch(
                    lw.o_a,
                    o_lora,
                    group_dim,
                    w_off,
                    b_attn_out + (g * group_dim) as u32,
                    b_o_concat + (g * o_lora) as u32,
                    q_dim_stride as u32,
                    o_concat_stride as u32,
                    batch_size,
                )?;
            }
            abatch.gemv_batch(
                lw.o_b,
                hidden,
                o_groups * o_lora,
                0,
                b_o_concat,
                b_a,
                o_concat_stride as u32,
                hidden as u32,
                batch_size,
            )?;
            for t in 0..batch_size {
                abatch.hc_post(
                    hidden,
                    hc,
                    tok(b_stack, t, stack_stride),
                    tok(b_a, t, hidden),
                    tok(b_w_attn_post, t, hc),
                    tok(b_w_attn_comb, t, hc * hc),
                )?;
            }
            abatch.gemv_batch(
                lw.hc_ffn_fn,
                mix,
                stack_stride,
                0,
                b_stack,
                b_hc_proj,
                stack_stride as u32,
                mix as u32,
                batch_size,
            )?;
            for t in 0..batch_size {
                abatch.hc_mixes(
                    hc,
                    hidden,
                    tok(b_stack, t, stack_stride),
                    tok(b_hc_proj, t, mix),
                    lw.hc_ffn_base,
                    lw.hc_ffn_scale,
                    cfg.hc_iters,
                    cfg.hc_eps,
                    eps,
                    tok(b_pre_mix, t, hc),
                    tok(b_w_ffn_post, t, hc),
                    tok(b_w_ffn_comb, t, hc * hc),
                )?;
                abatch.hc_pre_norm(
                    hidden,
                    hc,
                    tok(b_stack, t, stack_stride),
                    tok(b_w_attn_pre, t, hc),
                    lw.ffn_norm,
                    eps,
                    tok(b_xin, t, hidden),
                )?;
            }
            abatch.gemv_batch(
                lw.router,
                n_expert,
                hidden,
                0,
                b_xin,
                b_router,
                hidden as u32,
                n_expert as u32,
                batch_size,
            )?;
            abatch.copy_to_readback(b_router, 0, (batch_size * n_expert) as u32);
            abatch.submit()?;
            let router_flat = self.read_f32(&bufs.readback, batch_size * n_expert)?;
            let bias_start = lw.router_bias as usize;
            let bias = shared
                .aux_layout
                .values
                .get(bias_start..bias_start + n_expert)
                .ok_or_else(|| gpu_err("router bias slice out of range"))?;
            let mut keys_pairs: Vec<u32> = Vec::with_capacity(batch_size * topk);
            let mut weights_slab = vec![0.0f32; batch_size * MAX_TOPK];
            let mut scores = vec![0.0f32; n_expert];
            for t in 0..batch_size {
                let router = &router_flat[t * n_expert..(t + 1) * n_expert];
                sqrt_softplus_scores(router, &mut scores);
                let selected = select_experts(&scores, bias, topk);
                let weights = route_weights(&scores, &selected, cfg.routed_scale);
                for (r, &expert) in selected.iter().enumerate() {
                    keys_pairs.push((layer * n_expert + expert) as u32);
                    weights_slab[t * MAX_TOPK + r] = weights[r];
                }
            }
            let route = self.stage_expert_keys(layer, &keys_pairs)?;
            shared.queue.write_buffer(
                bufs.ids.as_ref(),
                ROUTE_WORD_OFF as u64 * 4,
                bytemuck::cast_slice(&route),
            );
            shared.queue.write_buffer(
                bufs.scratch.as_ref(),
                b_weights as u64 * 4,
                bytemuck::cast_slice(&weights_slab),
            );

            let mut ebatch = Batch::new(&shared, runner_id, &bufs);
            let lim_s = cfg.swiglu_clamp_shexp[layer];
            let lim_r = cfg.swiglu_clamp_exp[layer];
            ebatch.gemv_batch(
                lw.sh_gate,
                cfg.moe_inter,
                hidden,
                0,
                b_xin,
                b_gate,
                hidden as u32,
                cfg.moe_inter as u32,
                batch_size,
            )?;
            ebatch.gemv_batch(
                lw.sh_up,
                cfg.moe_inter,
                hidden,
                0,
                b_xin,
                b_up,
                hidden as u32,
                cfg.moe_inter as u32,
                batch_size,
            )?;
            ebatch.silu_clamp_mul(batch_size * cfg.moe_inter, b_gate, b_up, b_h, lim_s)?;
            ebatch.gemv_batch(
                lw.sh_down,
                hidden,
                cfg.moe_inter,
                0,
                b_h,
                b_a,
                cfg.moe_inter as u32,
                hidden as u32,
                batch_size,
            )?;
            let meta = &shared.expert_layers[layer];
            let pairs = batch_size * topk;
            let params = DevParams {
                rows: cfg.moe_inter as u32,
                cols: hidden as u32,
                in_off: b_xin,
                out_off: 0,
                experts_off: ROUTE_WORD_OFF,
                slot_words: shared.slot_words,
                layer_base_word: 0,
                mat_off_words: 0,
                row_words: meta.gate_row_words,
                topk: topk as u32,
                p0: lim_r.to_bits(),
                p1: 0,
                p2: 0,
                p3: 0,
                p4: 0,
                p5: 0,
            };
            let gx = cfg.moe_inter.div_ceil(8).max(1) as u32;
            ebatch.dispatch_raw(meta.gate_kind, false, &params, (gx, 1, pairs as u32))?;
            let pd = DevParams {
                rows: hidden as u32,
                cols: cfg.moe_inter as u32,
                in_off: 0,
                out_off: shared.exp_tmp_off,
                experts_off: ROUTE_WORD_OFF,
                slot_words: shared.slot_words,
                layer_base_word: 0,
                mat_off_words: meta.down_off_words,
                row_words: meta.down_row_words,
                topk: topk as u32,
                p0: 0,
                p1: 0,
                p2: 0,
                p3: 0,
                p4: 0,
                p5: 0,
            };
            let dx = hidden.div_ceil(8).max(1) as u32;
            ebatch.dispatch_raw(meta.down_kind, true, &pd, (dx, 1, pairs as u32))?;
            ebatch.combine_moe_post_batch(
                hidden,
                topk,
                shared.exp_tmp_off,
                b_a,
                b_stack,
                b_w_ffn_post,
                b_w_ffn_comb,
                b_weights,
                hc,
                batch_size,
            )?;
            ebatch.submit()?;
        }

        let last = batch_size - 1;
        let mut fbatch = Batch::new(&shared, runner_id, &bufs);
        fbatch.hc_pre_norm(
            hidden,
            hc,
            tok(b_stack, last, stack_stride),
            tok(b_pre_mix, last, hc),
            shared.aux_layout.output_norm,
            eps,
            sc.xin2,
        )?;
        if need_last_logits {
            fbatch.gemv(shared.output, cfg.n_vocab, hidden, 0, sc.xin2, sc.logits)?;
            fbatch.copy_to_readback(sc.logits, 0, cfg.n_vocab as u32);
        }
        fbatch.submit()?;
        if need_last_logits {
            self.logits = self.read_f32(&bufs.readback, cfg.n_vocab)?;
        }
        self.shared_topk = token_topk[last].clone();
        self.shared_candidates = token_candidates[last].clone();
        if !cfg.engram_layers.is_empty() && max_ngram > 1 {
            self.engram_history = hist_tokens;
        }
        Ok(())
    }

    fn forward_gpu(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let sc = &shared.scratch_layout;
        let st = &shared.state_layout;
        let runner_id = self.runner_id;
        let bufs = RunnerGpuBufs {
            scratch: Arc::clone(&self.scratch),
            ids: Arc::clone(&self.ids),
            readback: Arc::clone(&self.readback),
            raw_bg: Arc::clone(&self.raw_bg),
            std_bgs: self.std_bgs.clone(),
            dummy_bg: Arc::clone(&self.dummy_bg),
            exp_pool_bg: Arc::clone(&self.exp_pool_bg),
        };
        let hidden = cfg.n_embd;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let rd = cfg.rope_dim;
        let eps = cfg.rms_eps;
        let q_dim = cfg.q_dim();
        let group_dim = cfg.output_group_dim();
        let o_groups = cfg.o_groups;
        let o_lora = cfg.o_lora_rank;
        let window = cfg.window;
        let ih = cfg.index_heads;
        let id = cfg.index_head_dim;
        let mix = cfg.hc_mix_count();
        let max_ngram = cfg.engram_max_ngram;
        let n_expert = cfg.n_expert;

        // Token embedding row dequantized on the host from the container mmap.
        {
            let view = mat_view(&shared.gguf, "token_embd.weight")?;
            if token as usize >= view.rows {
                return Err(EngineError::InvalidToken(token));
            }
            let start = token as usize * view.row_bytes;
            let row = view
                .bytes
                .get(start..start + view.row_bytes)
                .ok_or_else(|| gpu_err("embedding row out of range"))?;
            dequantize_row(view.ty, row, &mut self.host_emb)?;
            shared.queue.write_buffer(
                bufs.scratch.as_ref(),
                sc.xin as u64 * 4,
                bytemuck::cast_slice(&self.host_emb),
            );
        }
        let c_new = if self.token_map.is_empty() {
            0
        } else {
            self.token_map[token as usize]
        };
        let mut cvals = [self.pad_compressed; 8];
        if !cfg.engram_layers.is_empty() {
            cvals[0] = c_new;
            for i in 1..max_ngram.min(8) {
                cvals[i] = self.engram_history[i - 1];
            }
        }
        let mut prev_route: Option<(usize, Vec<usize>, Vec<f32>)> = None;

        for layer in 0..cfg.n_layer {
            let lw = &shared.layers[layer];
            let ratio = cfg.compress_ratios[layer] as usize;
            let is_src = cfg.is_kv_source(layer);
            let is_idx_src = cfg.is_index_source(layer);
            let owns_key = cfg.owns_index_key(layer);
            let engram_idx = cfg.engram_layer_index(layer);
            let mut batch = Batch::new(&shared, runner_id, &bufs);
            if let Some((pl, sel, w)) = prev_route.take() {
                batch.routed_expert_block(pl, &sel, &w)?;
            }
            if layer == 0 {
                batch.copy_f32(2, shared.aux_layout.identity_pre, 0, sc.pre_mix, hc as u32)?;
                batch.embed_expand(hidden, hc, sc.xin, sc.stack)?;
            }
            if let Some(li) = engram_idx {
                if let Some(table) = &self.engram {
                    let layer_base: u64 = cfg.engram_num_embeddings[..li].iter().sum();
                    let hash_cols = cfg.engram_hash_cols();
                    let m_start = li * max_ngram;
                    let p_start = li * hash_cols;
                    engram_hash_rows(
                        layer_base,
                        &cvals[..max_ngram],
                        &cfg.engram_multipliers[m_start..m_start + max_ngram],
                        &cfg.engram_primes[p_start..p_start + hash_cols],
                        &cfg.engram_offsets[p_start..p_start + hash_cols],
                        cfg.engram_n_heads,
                        max_ngram,
                        &mut self.engram_rows,
                    );
                    table.lookup(&self.engram_rows, &mut self.engram_emb)?;
                    shared.queue.write_buffer(
                        bufs.scratch.as_ref(),
                        sc.engram_emb as u64 * 4,
                        bytemuck::cast_slice(&self.engram_emb),
                    );
                    let kv_id = lw
                        .engram_kv
                        .ok_or_else(|| gpu_err("missing Engram projection tensor"))?;
                    batch.gemv(
                        kv_id,
                        (hc + 1) * hidden,
                        hash_cols * cfg.engram_head_dim,
                        0,
                        sc.engram_emb,
                        sc.engram_kv,
                    )?;
                    let gate_off = lw
                        .engram_gate
                        .ok_or_else(|| gpu_err("missing Engram gate weights"))?;
                    batch.engram_gate(
                        hidden,
                        hc,
                        sc.stack,
                        sc.engram_kv,
                        gate_off,
                        eps,
                        1.0 / (hidden as f32).sqrt(),
                    )?;
                }
            }
            // Attention sub-block.
            batch.gemv(lw.hc_attn_fn, mix, hc * hidden, 0, sc.stack, sc.hc_proj)?;
            batch.hc_mixes(
                hc,
                hidden,
                sc.stack,
                sc.hc_proj,
                lw.hc_attn_base,
                lw.hc_attn_scale,
                cfg.hc_iters,
                cfg.hc_eps,
                eps,
                sc.w_attn_pre,
                sc.w_attn_post,
                sc.w_attn_comb,
            )?;
            batch.hc_pre_norm(hidden, hc, sc.stack, sc.pre_mix, lw.attn_norm, eps, sc.xin)?;
            batch.gemv(lw.q_a, cfg.q_lora_rank, hidden, 0, sc.xin, sc.qr)?;
            batch.rms_norm(cfg.q_lora_rank, sc.qr, lw.q_a_norm, eps, sc.qr)?;
            batch.gemv(lw.q_b, q_dim, cfg.q_lora_rank, 0, sc.qr, sc.q)?;
            batch.rope(sc.q, cfg.n_head, hd, rd, pos, lw.inv_freq, false)?;
            batch.gemv(lw.kv, hd, hidden, 0, sc.xin, sc.kv)?;
            batch.rms_norm(hd, sc.kv, lw.kv_norm, eps, sc.kv)?;
            batch.rope(sc.kv, 1, hd, rd, pos, lw.inv_freq, false)?;
            batch.qd_fp8_32(sc.kv, hd)?;
            let win_slot = pos % window;
            let win_dst = st.window_base + ((layer * window + win_slot) * hd) as u32;
            batch.copy_f32(0, sc.kv, 1, win_dst, hd as u32)?;
            let mut refs: Vec<u32> = Vec::with_capacity(window + cfg.index_topk);
            let window_rows = (pos + 1).min(window);
            let oldest = if pos + 1 >= window {
                (pos + 1) % window
            } else {
                0
            };
            for i in 0..window_rows {
                refs.push(((oldest + i) % window) as u32);
            }
            let mut latent_ready = false;
            if ratio > 0 {
                if is_src {
                    let ck = lw
                        .comp_kv
                        .ok_or_else(|| gpu_err("missing compressor kv tensor"))?;
                    let cn = lw
                        .comp_norm
                        .ok_or_else(|| gpu_err("missing compressor norm weights"))?;
                    if ratio == 1 {
                        batch.gemv(ck, hd, hidden, 0, sc.xin, sc.latent)?;
                        batch.rms_norm(hd, sc.latent, cn, eps, sc.latent)?;
                        latent_ready = true;
                    } else {
                        let cg = lw
                            .comp_gate
                            .ok_or_else(|| gpu_err("missing compressor gate tensor"))?;
                        batch.gemv(ck, hd, hidden, 0, sc.xin, sc.kv)?;
                        batch.gemv(cg, hd, hidden, 0, sc.xin, sc.pooled)?;
                        let slot = pos % ratio;
                        let pk = st.partial_kv[layer]
                            .ok_or_else(|| gpu_err("missing compressor kv state"))?;
                        let ps = st.partial_score[layer]
                            .ok_or_else(|| gpu_err("missing compressor score state"))?;
                        batch.copy_f32(0, sc.kv, 1, pk + (slot * hd) as u32, hd as u32)?;
                        batch.copy_f32(0, sc.pooled, 1, ps + (slot * hd) as u32, hd as u32)?;
                        if (pos + 1) % ratio == 0 {
                            batch.compressor_pool_norm(
                                ratio,
                                hd,
                                pk,
                                ps,
                                cn,
                                eps,
                                sc.latent,
                                sc.comp_tmp,
                            )?;
                            latent_ready = true;
                        }
                    }
                }
                if latent_ready && owns_key {
                    let ik = lw
                        .idx_k
                        .ok_or_else(|| gpu_err("missing indexer key tensor"))?;
                    let kn = lw
                        .idx_knorm
                        .ok_or_else(|| gpu_err("missing indexer key norm weights"))?;
                    batch.gemv(ik, id, hd, 0, sc.latent, sc.idx_k)?;
                    batch.rms_norm(id, sc.idx_k, kn, eps, sc.idx_k)?;
                    let group_pos = pos + 1 - ratio;
                    batch.rope(sc.idx_k, 1, id, rd, group_pos, lw.inv_freq, false)?;
                    batch.qd_fp4_32_e8m0(sc.idx_k, id)?;
                    let off =
                        st.index[layer].ok_or_else(|| gpu_err("missing index key cache state"))?;
                    let row_j = (pos + 1) / ratio - 1;
                    batch.copy_f32(0, sc.idx_k, 1, off + (row_j * id) as u32, id as u32)?;
                }
                if is_idx_src {
                    self.shared_topk.clear();
                    let owner = cfg
                        .index_key_owner(layer)
                        .ok_or_else(|| gpu_err(format!("layer {layer} has no index key owner")))?;
                    let owner_ratio = cfg.compress_ratios[owner] as usize;
                    let n_idx = if owner_ratio > 0 {
                        (pos + 1) / owner_ratio
                    } else {
                        0
                    };
                    if n_idx > 0 {
                        let iqb = lw
                            .idx_q_b
                            .ok_or_else(|| gpu_err("missing indexer query tensor"))?;
                        let ipr = lw
                            .idx_proj
                            .ok_or_else(|| gpu_err("missing indexer projection tensor"))?;
                        batch.gemv(iqb, ih * id, cfg.q_lora_rank, 0, sc.qr, sc.idx_q)?;
                        batch.rope(sc.idx_q, ih, id, rd, pos, lw.inv_freq, false)?;
                        batch.qd_fp4_32_e8m0(sc.idx_q, ih * id)?;
                        batch.gemv(ipr, ih, hidden, 0, sc.xin, sc.idx_weights)?;
                        let w_scale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
                        let koff = st.index[owner]
                            .ok_or_else(|| gpu_err("missing index key cache state"))?;
                        batch.indexer_scores(
                            n_idx,
                            ih,
                            id,
                            sc.idx_q,
                            koff,
                            sc.idx_weights,
                            w_scale,
                            sc.idx_scores,
                        )?;
                        batch.copy_to_readback(sc.idx_scores, 0, n_idx as u32);
                        batch.submit()?;
                        let mut scores = self.read_f32(&bufs.readback, n_idx)?;
                        let candidate_enabled = cfg.candidate_topk_blocks > 0
                            && cfg
                                .index_source_layers
                                .contains(&cfg.candidate_source_layer);
                        if candidate_enabled && layer == cfg.candidate_source_layer {
                            let mut mask = vec![false; n_idx];
                            select_candidate_mask(
                                &scores,
                                n_idx,
                                cfg.candidate_topk_blocks,
                                cfg.candidate_block_size,
                                &mut mask,
                            );
                            self.shared_candidates = mask;
                        } else if candidate_enabled && layer > cfg.candidate_source_layer {
                            for (t, score) in scores.iter_mut().enumerate() {
                                let keep = self.shared_candidates.get(t).copied().unwrap_or(false);
                                if !keep {
                                    *score = f32::NEG_INFINITY;
                                }
                            }
                        }
                        let topk = cfg.index_topk.min(n_idx);
                        let picked = topk_sorted_indices(&scores, topk);
                        self.shared_topk.reserve(picked.len());
                        for idx in picked {
                            self.shared_topk.push((idx + window) as i32);
                        }
                        batch = Batch::new(&shared, runner_id, &bufs);
                    }
                }
                if latent_ready {
                    let group_pos = pos + 1 - ratio;
                    batch.rope(sc.latent, 1, hd, rd, group_pos, lw.inv_freq, false)?;
                    batch.qd_fp4_16_e4m3(sc.latent, hd)?;
                    let coff = st.compress[layer]
                        .ok_or_else(|| gpu_err("missing compressed kv cache state"))?;
                    let row_j = (pos + 1) / ratio - 1;
                    batch.copy_f32(0, sc.latent, 1, coff + (row_j * hd) as u32, hd as u32)?;
                }
            }
            let src_for_layer = cfg.kv_source_for(layer);
            if ratio > 0 {
                let src = src_for_layer
                    .ok_or_else(|| gpu_err(format!("no kv source for layer {layer}")))?;
                let src_ratio = cfg.compress_ratios[src] as usize;
                let count = if src_ratio > 0 {
                    (pos + 1) / src_ratio
                } else {
                    0
                };
                let max_rows = st.compress_rows[src];
                for &idx in &self.shared_topk {
                    if idx < 0 {
                        continue;
                    }
                    let iu = idx as usize;
                    if iu < window {
                        continue;
                    }
                    let t = iu - window;
                    if t < count && t < max_rows {
                        refs.push(0x8000_0000u32 | (t as u32));
                    }
                }
            }
            if refs.len() > MAX_ATTN_REFS {
                return Err(gpu_err(format!(
                    "attention ref list has {} entries, max {MAX_ATTN_REFS}",
                    refs.len()
                )));
            }
            if !refs.is_empty() {
                shared.queue.write_buffer(
                    bufs.ids.as_ref(),
                    REFS_WORD_OFF as u64 * 4,
                    bytemuck::cast_slice(&refs),
                );
            }
            let comp_base = if ratio > 0 {
                src_for_layer.and_then(|s| st.compress[s]).unwrap_or(0)
            } else {
                0
            };
            let window_base = st.window_base + ((layer * window * hd) as u32);
            batch.sparse_attn(
                cfg.n_head,
                hd,
                refs.len(),
                sc.q,
                sc.attn_out,
                window_base,
                comp_base,
                lw.sinks,
                (hd as f32).sqrt().recip(),
                REFS_WORD_OFF,
                1,
            )?;
            batch.rope(sc.attn_out, cfg.n_head, hd, rd, pos, lw.inv_freq, true)?;
            batch.qd_fp8_32(sc.attn_out, q_dim)?;
            let oa_kind = shared.dense[lw.o_a as usize].kind;
            let oa_rw = oa_kind.row_words(group_dim)?;
            for g in 0..o_groups {
                let w_off = ((g * o_lora) as u32)
                    .checked_mul(oa_rw)
                    .ok_or_else(|| gpu_err("output_a row offset overflow"))?;
                batch.gemv(
                    lw.o_a,
                    o_lora,
                    group_dim,
                    w_off,
                    sc.attn_out + (g * group_dim) as u32,
                    sc.o_concat + (g * o_lora) as u32,
                )?;
            }
            batch.gemv(lw.o_b, hidden, o_groups * o_lora, 0, sc.o_concat, sc.a)?;
            batch.hc_post(hidden, hc, sc.stack, sc.a, sc.w_attn_post, sc.w_attn_comb)?;
            // FFN hyper-connection mixes + normalized FFN input + router logits.
            batch.gemv(lw.hc_ffn_fn, mix, hc * hidden, 0, sc.stack, sc.hc_proj)?;
            batch.hc_mixes(
                hc,
                hidden,
                sc.stack,
                sc.hc_proj,
                lw.hc_ffn_base,
                lw.hc_ffn_scale,
                cfg.hc_iters,
                cfg.hc_eps,
                eps,
                sc.pre_mix,
                sc.w_ffn_post,
                sc.w_ffn_comb,
            )?;
            batch.hc_pre_norm(
                hidden,
                hc,
                sc.stack,
                sc.w_attn_pre,
                lw.ffn_norm,
                eps,
                sc.xin,
            )?;
            batch.gemv(lw.router, n_expert, hidden, 0, sc.xin, sc.router)?;
            batch.copy_to_readback(sc.router, 0, n_expert as u32);
            batch.submit()?;
            let router = self.read_f32(&bufs.readback, n_expert)?;
            let mut scores = vec![0.0f32; n_expert];
            sqrt_softplus_scores(&router, &mut scores);
            let bias_start = lw.router_bias as usize;
            let bias = shared
                .aux_layout
                .values
                .get(bias_start..bias_start + n_expert)
                .ok_or_else(|| gpu_err("router bias slice out of range"))?;
            let selected = select_experts(&scores, bias, cfg.n_expert_used);
            let weights = route_weights(&scores, &selected, cfg.routed_scale);
            // Launch the routing-independent shared expert first; the GPU
            // executes it while the host stages the routed experts.
            let mut shared_batch = Batch::new(&shared, runner_id, &bufs);
            shared_batch.shared_expert(layer)?;
            shared_batch.submit()?;
            self.stage_experts(layer, &selected)?;
            prev_route = Some((layer, selected, weights));
        }

        let mut batch = Batch::new(&shared, runner_id, &bufs);
        if let Some((pl, sel, w)) = prev_route.take() {
            batch.routed_expert_block(pl, &sel, &w)?;
        }
        batch.hc_pre_norm(
            hidden,
            hc,
            sc.stack,
            sc.pre_mix,
            shared.aux_layout.output_norm,
            eps,
            sc.xin2,
        )?;
        if need_logits {
            batch.gemv(shared.output, cfg.n_vocab, hidden, 0, sc.xin2, sc.logits)?;
            batch.copy_to_readback(sc.logits, 0, cfg.n_vocab as u32);
        }
        batch.submit()?;
        if need_logits {
            self.logits = self.read_f32(&bufs.readback, cfg.n_vocab)?;
        }
        if !cfg.engram_layers.is_empty() && max_ngram > 1 {
            let hist = self.engram_history;
            let mut next = [self.pad_compressed; 3];
            next[0] = c_new;
            next[1] = hist[0];
            next[2] = hist[1];
            self.engram_history = next;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek_v41::runner::DeepSeekV41Runner;
    use crate::deepseek_v41::test_fixture::{
        tiny_gguf, CAND_BLOCKS, CAND_BLOCK_SIZE, CAND_SOURCE, ENGRAM_HEADS, ENGRAM_HEAD_DIM,
        ENGRAM_LAYER, ENGRAM_NGRAM, ENGRAM_TABLE_ROWS, EXPERTS, EXPERTS_USED, HC, HC_ITER, HEADS,
        HEAD_DIM, HIDDEN, INDEX_HEADS, INDEX_HEAD_DIM, INDEX_TOPK, LAYERS, MOE_INTER, O_GROUPS,
        O_LORA, Q_LORA, ROPE_DIM, VOCAB, WINDOW,
    };

    fn small_config() -> DeepSeekV41Config {
        DeepSeekV41Config {
            name: "tiny-ds41".into(),
            n_layer: LAYERS,
            n_vocab: VOCAB as usize,
            n_embd: HIDDEN as usize,
            context_length: 64,
            n_head: HEADS as usize,
            n_head_kv: 1,
            head_dim: HEAD_DIM as usize,
            rope_dim: ROPE_DIM as usize,
            rope_theta: 10000.0,
            compress_rope_theta: 160000.0,
            rope_factor: 16.0,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            rope_orig_ctx: 65536,
            rms_eps: 1e-20,
            q_lora_rank: Q_LORA as usize,
            o_lora_rank: O_LORA as usize,
            o_groups: O_GROUPS as usize,
            window: WINDOW as usize,
            compress_ratios: vec![0, 2, 1, 1],
            kv_source_layers: vec![1, 2],
            index_source_layers: vec![1, 2, 3],
            candidate_source_layer: CAND_SOURCE as usize,
            index_heads: INDEX_HEADS as usize,
            index_head_dim: INDEX_HEAD_DIM as usize,
            index_topk: INDEX_TOPK as usize,
            candidate_block_size: CAND_BLOCK_SIZE as usize,
            candidate_topk_blocks: CAND_BLOCKS as usize,
            n_expert: EXPERTS as usize,
            n_expert_used: EXPERTS_USED as usize,
            moe_inter: MOE_INTER as usize,
            n_expert_shared: 1,
            expert_weights_norm: true,
            routed_scale: 1.5,
            swiglu_clamp_exp: vec![10.0; LAYERS],
            swiglu_clamp_shexp: vec![10.0; LAYERS],
            hc_mult: HC as usize,
            hc_iters: HC_ITER as usize,
            hc_eps: 1e-6,
            engram_layers: vec![ENGRAM_LAYER as usize],
            engram_num_embeddings: vec![ENGRAM_TABLE_ROWS],
            engram_max_ngram: ENGRAM_NGRAM as usize,
            engram_n_heads: ENGRAM_HEADS as usize,
            engram_head_dim: ENGRAM_HEAD_DIM as usize,
            engram_pad_token_id: 2,
            engram_compressed_vocab: 16,
            engram_multipliers: vec![3, 5, 7],
            engram_primes: vec![5, 7, 11, 13],
            engram_offsets: vec![0, 5, 12, 23],
            engram_table_rows: ENGRAM_TABLE_ROWS,
            engram_hot_profile: false,
            table_attached: true,
            dspark: None,
            vision_ignored: false,
        }
    }

    fn argmax(logits: &[f32]) -> u32 {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        best as u32
    }

    fn bufs_of(r: &DeepSeekV41GpuRunner) -> RunnerGpuBufs {
        RunnerGpuBufs {
            scratch: Arc::clone(&r.scratch),
            ids: Arc::clone(&r.ids),
            readback: Arc::clone(&r.readback),
            raw_bg: Arc::clone(&r.raw_bg),
            std_bgs: r.std_bgs.clone(),
            dummy_bg: Arc::clone(&r.dummy_bg),
            exp_pool_bg: Arc::clone(&r.exp_pool_bg),
        }
    }

    #[test]
    fn host_cache_default_is_bounded_by_physical_ram() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let slot = 10_240_000u64;
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(Some(96 * GIB), slot),
            49_152
        );
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(Some(64 * GIB), slot),
            32_768
        );
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(Some(32 * GIB), slot),
            16_384
        );
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(Some(16 * GIB), slot),
            4_096
        );
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(Some(12 * GIB), slot),
            3_072
        );
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(Some(8 * GIB), slot),
            2_048
        );
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(Some(512 * GIB), slot),
            DEFAULT_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB
        );
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(None, slot),
            FALLBACK_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB
        );
        // Tiny RAM still reserves at least one packed slot.
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(Some(4 * MIB), slot),
            slot.div_ceil(MIB)
        );
        let big_slot = 40 * MIB;
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(Some(4 * MIB), big_slot),
            40
        );
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(None, big_slot),
            FALLBACK_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB
        );
        let huge_slot = 10_000 * MIB;
        assert_eq!(
            default_deepseek_v41_host_expert_cache_mib_for_ram(None, huge_slot),
            10_000
        );
    }

    #[test]
    fn gpu_uniform_arena_wrap_waits_for_unsubmitted_reservations() {
        if !gpu_available() {
            eprintln!(
                "skipping gpu_uniform_arena_wrap_waits_for_unsubmitted_reservations: no GPU adapter"
            );
            return;
        }
        let gguf = Arc::new(tiny_gguf());
        let cfg = small_config();
        let shared = DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg,
            16,
            1,
            DeepSeekV41GpuOptions {
                vram_budget_mib: None,
                host_expert_cache_mib: Some(0),
                vram_expert_cache_mib: None,
                container_path: None,
            },
        )
        .unwrap();
        let per_batch = shared.uniform_stride * BATCH_SLOTS as u64;
        let n = (shared.uniform_arena.size() / per_batch) as usize;
        assert!(n >= 2, "arena must hold at least two batches, holds {n}");
        let held = shared.reserve_uniform_region();
        assert_eq!(held, 0);
        for _ in 1..n {
            let _ = shared.reserve_uniform_region();
        }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            let waiter_shared = Arc::clone(&shared);
            let handle = s.spawn(move || {
                let base = waiter_shared.reserve_uniform_region();
                let _ = tx.send(base);
                waiter_shared.release_uniform_region();
            });
            // Arena is full and a live unsubmitted reservation exists: the
            // waiter must not wrap/overwrite the held region.
            assert!(
                rx.recv_timeout(std::time::Duration::from_millis(80))
                    .is_err(),
                "reservation wrapped while an unsubmitted batch held the arena"
            );
            // Release every other reservation but keep the original held one.
            for _ in 1..n {
                shared.release_uniform_region();
            }
            assert!(
                rx.recv_timeout(std::time::Duration::from_millis(80))
                    .is_err(),
                "reservation wrapped while the held batch was still unsubmitted"
            );
            // Releasing the final outstanding reservation lets the waiter poll
            // the device and wrap cleanly to base 0.
            shared.release_uniform_region();
            let base = rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("waiter should wake after final reservation release");
            assert_eq!(base, 0);
            handle.join().unwrap();
        });
        assert_eq!(
            shared
                .uniform_state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .outstanding,
            0
        );
    }

    fn write_f32(shared: &DeepSeekV41GpuShared, buf: &wgpu::Buffer, off: u32, vals: &[f32]) {
        shared
            .queue
            .write_buffer(buf, off as u64 * 4, bytemuck::cast_slice(vals));
    }

    fn read_f32(
        shared: &DeepSeekV41GpuShared,
        runner: &DeepSeekV41GpuRunner,
        buf: &wgpu::Buffer,
        off: u32,
        count: usize,
    ) -> Vec<f32> {
        let mut enc = shared
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ds41-test-read"),
            });
        enc.copy_buffer_to_buffer(buf, off as u64 * 4, &runner.readback, 0, count as u64 * 4);
        shared.queue.submit(Some(enc.finish()));
        runner.read_f32(&runner.readback, count).unwrap()
    }

    #[test]
    fn gpu_primitive_kernels_match_cpu() {
        if !gpu_available() {
            eprintln!("skipping gpu_primitive_kernels_match_cpu: no GPU adapter");
            return;
        }
        let gguf = Arc::new(tiny_gguf());
        let cfg = small_config();
        let shared = DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            32,
            1,
            DeepSeekV41GpuOptions {
                vram_budget_mib: None,
                host_expert_cache_mib: Some(0),
                vram_expert_cache_mib: None,
                container_path: None,
            },
        )
        .unwrap();
        let runner = shared.create_runner(None, 1).unwrap();
        let sc = &shared.scratch_layout;
        let bufs = bufs_of(&runner);
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin()).collect();
        write_f32(&shared, &runner.scratch, 0, &x);
        {
            let mut b = Batch::new(&shared, runner.runner_id, &bufs);
            b.gemv(shared.layers[0].hc_attn_fn, 8, 64, 0, 0, 64)
                .unwrap();
            b.submit().unwrap();
        }
        let gpu = read_f32(&shared, &runner, &runner.scratch, 64, 8);
        let view = mat_view(&gguf, "blk.0.hc_attn_fn.weight").unwrap();
        let mut cpu = vec![0.0f32; 8];
        crate::forward::matvec_view(&view, 0, &x, &mut cpu).unwrap();
        let diff = gpu
            .iter()
            .zip(cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "gemv_f32 diff {diff}");

        // rms_norm
        let x32: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.21).cos()).collect();
        let w_off = shared.aux_layout.layers[0].attn_norm;
        let w = shared.aux_layout.values[w_off as usize..w_off as usize + 32].to_vec();
        write_f32(&shared, &runner.scratch, 0, &x32);
        {
            let mut b = Batch::new(&shared, runner.runner_id, &bufs);
            b.rms_norm(32, 0, w_off, 1e-20, 0).unwrap();
            b.submit().unwrap();
        }
        let gpu = read_f32(&shared, &runner, &runner.scratch, 0, 32);
        let mut cpu = vec![0.0f32; 32];
        crate::deepseek_v41::ops::rms_norm(&x32, &w, 1e-20, &mut cpu);
        let diff = gpu
            .iter()
            .zip(cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-3, "rms_norm diff {diff}");

        // rope
        let q: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.07).sin()).collect();
        let inv_off = shared.aux_layout.layers[0].inv_freq;
        let inv = shared.aux_layout.values[inv_off as usize..inv_off as usize + 4].to_vec();
        write_f32(&shared, &runner.scratch, 0, &q);
        {
            let mut b = Batch::new(&shared, runner.runner_id, &bufs);
            b.rope(0, 2, 32, 8, 3, inv_off, false).unwrap();
            b.submit().unwrap();
        }
        let gpu = read_f32(&shared, &runner, &runner.scratch, 0, 64);
        let mut cpu = q.clone();
        for h in 0..2 {
            crate::deepseek_v41::ops::rope_tail(&mut cpu[h * 32..(h + 1) * 32], 8, 3, &inv, false);
        }
        let diff = gpu
            .iter()
            .zip(cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-3, "rope diff {diff}");

        // qd_fp8_32
        let mut q8: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.31).sin() * 3.0).collect();
        write_f32(&shared, &runner.scratch, 0, &q8);
        {
            let mut b = Batch::new(&shared, runner.runner_id, &bufs);
            b.qd_fp8_32(0, 64).unwrap();
            b.submit().unwrap();
        }
        let gpu = read_f32(&shared, &runner, &runner.scratch, 0, 64);
        crate::deepseek_v41::ops::qd_fp8_32(&mut q8);
        let diff = gpu
            .iter()
            .zip(q8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-5, "qd_fp8 diff {diff}");

        // hc_mixes
        let la = &shared.aux_layout.layers[0];
        let hc = cfg.hc_mult;
        let hidden = cfg.n_embd;
        let stack: Vec<f32> = (0..hc * hidden)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let proj: Vec<f32> = (0..cfg.hc_mix_count())
            .map(|i| ((i as f32) * 0.29).cos())
            .collect();
        write_f32(&shared, &runner.scratch, sc.stack, &stack);
        write_f32(&shared, &runner.scratch, sc.hc_proj, &proj);
        {
            let mut b = Batch::new(&shared, runner.runner_id, &bufs);
            b.hc_mixes(
                hc,
                hidden,
                sc.stack,
                sc.hc_proj,
                la.hc_attn_base,
                la.hc_attn_scale,
                cfg.hc_iters,
                cfg.hc_eps,
                cfg.rms_eps,
                sc.w_attn_pre,
                sc.w_attn_post,
                sc.w_attn_comb,
            )
            .unwrap();
            b.submit().unwrap();
        }
        let pre = read_f32(&shared, &runner, &runner.scratch, sc.w_attn_pre, hc);
        let post = read_f32(&shared, &runner, &runner.scratch, sc.w_attn_post, hc);
        let comb = read_f32(&shared, &runner, &runner.scratch, sc.w_attn_comb, hc * hc);
        let base = &shared.aux_layout.values[la.hc_attn_base as usize..];
        let scale = &shared.aux_layout.values[la.hc_attn_scale as usize..];
        let mut cpre = vec![0.0f32; hc];
        let mut cpost = vec![0.0f32; hc];
        let mut ccomb = vec![0.0f32; hc * hc];
        crate::deepseek_v41::ops::hc_mixes(
            &proj,
            &stack,
            &base[..cfg.hc_mix_count()],
            &scale[..3],
            hc,
            cfg.hc_iters,
            cfg.rms_eps,
            cfg.hc_eps,
            &mut cpre,
            &mut cpost,
            &mut ccomb,
        );
        let mut diff = 0.0f32;
        for (a, b) in pre
            .iter()
            .zip(cpre.iter())
            .chain(post.iter().zip(cpost.iter()))
            .chain(comb.iter().zip(ccomb.iter()))
        {
            diff = diff.max((a - b).abs());
        }
        assert!(diff < 1e-3, "hc_mixes diff {diff}");

        // hc_pre_norm
        let pre_mix = vec![0.5f32, 0.5];
        write_f32(&shared, &runner.scratch, sc.stack, &stack);
        write_f32(&shared, &runner.scratch, sc.pre_mix, &pre_mix);
        {
            let mut b = Batch::new(&shared, runner.runner_id, &bufs);
            b.hc_pre_norm(
                hidden,
                hc,
                sc.stack,
                sc.pre_mix,
                la.ffn_norm,
                cfg.rms_eps,
                sc.xin,
            )
            .unwrap();
            b.submit().unwrap();
        }
        let gpu = read_f32(&shared, &runner, &runner.scratch, sc.xin, hidden);
        let mut cpre = vec![0.0f32; hidden];
        crate::deepseek_v41::ops::hc_pre(&stack, hc, hidden, &pre_mix, &mut cpre);
        let wn = &shared.aux_layout.values[la.ffn_norm as usize..la.ffn_norm as usize + hidden];
        let mut cnorm = vec![0.0f32; hidden];
        crate::deepseek_v41::ops::rms_norm(&cpre, wn, cfg.rms_eps, &mut cnorm);
        let diff = gpu
            .iter()
            .zip(cnorm.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-3, "hc_pre_norm diff {diff}");

        // Indexer score 2D grid (M7): >65535 x-workgroups must dispatch
        // without wgpu validation errors and produce correct boundary rows.
        let device = &shared.device;
        let queue = &shared.queue;
        let n_idx = 65535usize * 8 + 9;
        let ih = 1usize;
        let id = 8usize;
        let out_off = 0usize;
        let q_off = n_idx;
        let w_off = n_idx + ih * id;
        let scratch_words = w_off + ih;
        let state_words = n_idx * id;
        let scratch_buf =
            storage_buffer(device, "test-indexer-scratch", (scratch_words * 4) as u64);
        let state_buf = storage_buffer(device, "test-indexer-state", (state_words * 4) as u64);
        let dummy_buf = storage_buffer(device, "test-indexer-dummy", 16);
        let mut scratch_init = vec![0.0f32; scratch_words];
        for v in &mut scratch_init[q_off..q_off + ih * id] {
            *v = 1.0;
        }
        for v in &mut scratch_init[w_off..w_off + ih] {
            *v = 2.0;
        }
        write_f32(&shared, &scratch_buf, 0, &scratch_init);
        let state_init = vec![1.0f32; state_words];
        write_f32(&shared, &state_buf, 0, &state_init);
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-indexer-uniform"),
            size: shared.uniform_stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut p = [0u32; PARAM_WORDS];
        p[0] = n_idx as u32;
        p[1] = ih as u32;
        p[2] = id as u32;
        p[3] = q_off as u32;
        p[4] = 0;
        p[5] = w_off as u32;
        p[6] = out_off as u32;
        p[7] = 1.0f32.to_bits();
        let mut uniform_bytes = vec![0u8; shared.uniform_stride as usize];
        uniform_bytes[..PARAM_WORDS * 4].copy_from_slice(bytemuck::cast_slice(&p));
        queue.write_buffer(&uniform_buf, 0, &uniform_bytes);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test-indexer-bg"),
            layout: &shared.std_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buf,
                        offset: 0,
                        size: NonZeroU64::new(shared.uniform_stride),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dummy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scratch_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dummy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: dummy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: dummy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: dummy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: dummy_buf.as_entire_binding(),
                },
            ],
        });
        let pipeline = make_pipe(
            device,
            &shared._std_layout,
            "test-indexer-pipe",
            include_str!("../shaders/deepseek_v41.wgsl"),
            "indexer_scores",
        );
        let grid = row_grid(n_idx.div_ceil(8));
        assert_eq!(grid, (65535, 2));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-indexer-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("test-indexer-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[0]);
            pass.dispatch_workgroups(grid.0, grid.1, 1);
        }
        queue.submit(Some(enc.finish()));
        for &row in &[0usize, 65535 * 8, n_idx - 1] {
            let got = read_f32(&shared, &runner, &scratch_buf, row as u32, 1);
            assert!(
                (got[0] - 16.0).abs() < 1e-4,
                "indexer row {row} got {}",
                got[0]
            );
        }
    }

    #[test]
    fn gpu_quantized_fixture_matches_cpu_and_host_cache_is_invariant() {
        if !gpu_available() {
            eprintln!("skipping gpu_quantized_fixture_matches_cpu_and_host_cache_is_invariant: no GPU adapter");
            return;
        }
        let gguf = Arc::new(crate::deepseek_v41::test_fixture::gpu_quant_gguf());
        let cfg = DeepSeekV41Config::from_gguf(&gguf).expect("quant fixture config");
        let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
        let shared = DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            DeepSeekV41GpuOptions {
                vram_budget_mib: None,
                host_expert_cache_mib: Some(256),
                vram_expert_cache_mib: None,
                container_path: None,
            },
        )
        .expect("gpu shared quant");
        let shared_nocache = DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            DeepSeekV41GpuOptions {
                vram_budget_mib: None,
                host_expert_cache_mib: Some(0),
                vram_expert_cache_mib: Some(0),
                container_path: None,
            },
        )
        .expect("gpu shared quant nocache");
        let shared_hostonly = DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            DeepSeekV41GpuOptions {
                vram_budget_mib: None,
                host_expert_cache_mib: Some(256),
                vram_expert_cache_mib: Some(0),
                container_path: None,
            },
        )
        .expect("gpu shared quant host-only cache");
        let mut cpu = DeepSeekV41Runner::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            Some(Arc::clone(&table)),
            2,
        )
        .unwrap();
        let mut gpu = shared.create_runner(Some(Arc::clone(&table)), 2).unwrap();
        let mut gpu_nc = shared_nocache
            .create_runner(Some(Arc::clone(&table)), 2)
            .unwrap();
        // Direct dense Q8_0 and Q5_K GEMV parity (fixture layer-0 q_a is
        // Q8_0, q_b is Q5_K) against the CPU matvec reference.
        {
            let bufs_g = bufs_of(&gpu);
            for (label, id, name) in [
                ("Q8_0", shared.layers[0].q_a, "blk.0.attn_q_a.weight"),
                ("Q5_K", shared.layers[0].q_b, "blk.0.attn_q_b.weight"),
            ] {
                let w = &shared.dense[id as usize];
                let cols = w.cols;
                let rows = w.rows;
                let x: Vec<f32> = (0..cols)
                    .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                    .collect();
                write_f32(&shared, &gpu.scratch, 0, &x);
                let out_off = cols as u32;
                {
                    let mut b = Batch::new(&shared, gpu.runner_id, &bufs_g);
                    b.gemv(id, rows, cols, 0, 0, out_off).unwrap();
                    b.submit().unwrap();
                }
                let rb = readback_buffer(&shared.device, "test-gemv-readback", rows);
                let mut enc =
                    shared
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("test-gemv-read"),
                        });
                enc.copy_buffer_to_buffer(
                    &gpu.scratch,
                    out_off as u64 * 4,
                    &rb,
                    0,
                    rows as u64 * 4,
                );
                shared.queue.submit(Some(enc.finish()));
                let gpu_out = gpu.map_readback(&rb, rows).unwrap();
                let view = mat_view(&gguf, name).unwrap();
                let mut cpu_out = vec![0.0f32; rows];
                crate::forward::matvec_view(&view, 0, &x, &mut cpu_out).unwrap();
                let diff = gpu_out
                    .iter()
                    .zip(cpu_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff < 2e-4, "{label} gemv max diff {diff}");
            }
        }
        let prompt = [3u32, 7, 11, 5, 9, 2];
        let mut max_diff = 0.0f32;
        for (i, &tok) in prompt.iter().enumerate() {
            let lc = cpu.forward_token(tok, i).unwrap().to_vec();
            let lg = gpu.forward_token(tok, i).unwrap().to_vec();
            let lgn = gpu_nc.forward_token(tok, i).unwrap().to_vec();
            assert_eq!(
                lg.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                lgn.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "host cache changed GPU logits at {i}"
            );
            let diff = lc
                .iter()
                .zip(lg.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_diff = max_diff.max(diff);
            assert!(lc.iter().all(|v| v.is_finite()) && lg.iter().all(|v| v.is_finite()));
            assert_eq!(argmax(&lc), argmax(&lg), "quant argmax mismatch at {i}");
        }
        assert!(
            max_diff < 1e-4,
            "quant max logit diff {max_diff} (previously measured ~6.1e-5)"
        );
        let mut tok = argmax(cpu.logits());
        for step in 0..3 {
            let pos = prompt.len() + step;
            let lc = cpu.forward_token(tok, pos).unwrap().to_vec();
            let lg = gpu.forward_token(tok, pos).unwrap().to_vec();
            let diff = lc
                .iter()
                .zip(lg.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_diff = max_diff.max(diff);
            assert_eq!(
                argmax(&lc),
                argmax(&lg),
                "quant decode argmax mismatch {step}"
            );
            tok = argmax(cpu.logits());
        }
        assert!(
            max_diff < 1e-4,
            "quant decode max logit diff {max_diff} (previously measured ~6.1e-5)"
        );
        // Host cache stats should show hits after the prompt repeat on the
        // host-only tier; the default shared runner keeps resident experts in
        // its VRAM LRU and reports VRAM hits on replay instead.
        {
            let mut host_gpu = shared_hostonly
                .create_runner(Some(Arc::clone(&table)), 2)
                .unwrap();
            for _round in 0..2 {
                for (i, &tok) in prompt.iter().enumerate() {
                    let logits = host_gpu.forward_token(tok, i).unwrap().to_vec();
                    assert!(logits.iter().all(|v| v.is_finite()));
                }
                host_gpu.reset();
            }
            let stats = shared_hostonly.host_cache_stats().unwrap();
            assert!(stats.hits > 0, "host-only cache had no hits: {stats:?}");
            assert!(stats.misses > 0);
            assert_eq!(host_gpu.vram_expert_cache_stats().hits, 0);
        }
        // Rewind replay parity (also exercises VRAM LRU hits on replay).
        let vram_before = gpu.vram_expert_cache_stats();
        assert!(vram_before.capacity_slots >= 2);
        assert!(vram_before.hits > 0, "no VRAM expert hits: {vram_before:?}");
        gpu.rewind(2).unwrap();
        cpu.rewind(2).unwrap();
        let tail = [2u32, 9, 21];
        let lg = gpu.prefill_batch(&tail, 2, true).unwrap().unwrap();
        let lc = cpu.prefill_batch(&tail, 2, true).unwrap().unwrap();
        let diff = lc
            .iter()
            .zip(lg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "quant rewind diff {diff}");
        let vram_after = gpu.vram_expert_cache_stats();
        assert!(vram_after.hits > vram_before.hits);
    }

    #[test]
    fn gpu_batched_prefill_chunk_sizes_match_sequential() {
        if !gpu_available() {
            eprintln!("skipping gpu_batched_prefill_chunk_sizes_match_sequential: no GPU adapter");
            return;
        }
        let gguf = Arc::new(crate::deepseek_v41::test_fixture::gpu_quant_gguf());
        let cfg = DeepSeekV41Config::from_gguf(&gguf).expect("quant fixture config");
        let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
        let shared = DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            DeepSeekV41GpuOptions {
                vram_budget_mib: None,
                host_expert_cache_mib: Some(256),
                vram_expert_cache_mib: None,
                container_path: None,
            },
        )
        .expect("gpu shared");
        let prompt = [3u32, 7, 11, 5, 9, 2, 13, 6, 1];
        let mut seq = shared.create_runner(Some(Arc::clone(&table)), 1).unwrap();
        let seq_logits = seq.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        for chunk in [2usize, 3, 7, 8] {
            let mut seq_chunk = shared.create_runner(Some(Arc::clone(&table)), 1).unwrap();
            let seq_chunk_logits = seq_chunk.prefill_batch(&prompt, 0, true).unwrap().unwrap();
            assert_eq!(seq_chunk_logits, seq_logits);
            let mut batched = shared
                .create_runner(Some(Arc::clone(&table)), chunk)
                .unwrap();
            let logits = batched.prefill_batch(&prompt, 0, true).unwrap().unwrap();
            let diff = seq_logits
                .iter()
                .zip(logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 1e-5,
                "chunk {chunk} prefill max logit diff {diff} (seq argmax {}, batched argmax {})",
                argmax(&seq_logits),
                argmax(&logits)
            );
            assert_eq!(argmax(&seq_logits), argmax(&logits), "chunk {chunk} argmax");
            let stats = batched.vram_expert_cache_stats();
            assert!(stats.capacity_slots >= cfg.n_expert_used as u32);
            // Decode two tokens after the batched prefill and compare to the
            // sequential runner.
            let mut tok_seq = argmax(&seq_logits);
            let mut tok_batched = argmax(&logits);
            for step in 0..2 {
                let pos = prompt.len() + step;
                let ls = seq_chunk.forward_token(tok_seq, pos).unwrap().to_vec();
                let lb = batched.forward_token(tok_batched, pos).unwrap().to_vec();
                let d = ls
                    .iter()
                    .zip(lb.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(d < 1e-5, "chunk {chunk} decode step {step} diff {d}");
                assert_eq!(argmax(&ls), argmax(&lb), "chunk {chunk} decode argmax");
                tok_seq = argmax(&ls);
                tok_batched = argmax(&lb);
            }
        }
    }

    #[test]
    fn gpu_runner_rollback_and_multislot_safety() {
        if !gpu_available() {
            eprintln!("skipping gpu_runner_rollback_and_multislot_safety: no GPU adapter");
            return;
        }
        let gguf = Arc::new(tiny_gguf());
        let cfg = small_config();
        let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
        let shared = DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            2,
            DeepSeekV41GpuOptions {
                vram_budget_mib: None,
                host_expert_cache_mib: Some(0),
                vram_expert_cache_mib: None,
                container_path: None,
            },
        )
        .unwrap();
        // A readback failure inside forward rolls the slot back to position 0
        // and a retry reproduces the CPU logits.
        let mut cpu = DeepSeekV41Runner::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            Some(Arc::clone(&table)),
            2,
        )
        .unwrap();
        // Runner buffer allocation failures must return a clean EngineError
        // and leave the shared device's error scopes balanced.
        FAIL_NEXT_RUNNER_ALLOC.with(|flag| flag.set(true));
        let err = match shared.create_runner(Some(Arc::clone(&table)), 2) {
            Ok(_) => panic!("injected runner allocation error must be reported"),
            Err(err) => err.to_string(),
        };
        assert!(
            err.contains("wgpu validation error while allocating runner buffers"),
            "{err}"
        );
        let mut gpu = shared.create_runner(Some(Arc::clone(&table)), 2).unwrap();
        gpu.debug_arm_readback_failure();
        let err = gpu.forward_token(3, 0).unwrap_err();
        assert!(
            err.to_string().contains("injected readback failure"),
            "{err}"
        );
        assert_eq!(gpu.position(), 0);
        let lc = cpu.forward_token(3, 0).unwrap().to_vec();
        let lg = gpu.forward_token(3, 0).unwrap().to_vec();
        let diff = lc
            .iter()
            .zip(lg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-3, "retry diff {diff}");

        // Two slots sharing weights/engram table and running concurrently
        // reproduce the isolated CPU outputs.
        cpu.reset();
        let prompt = [5u32, 13, 2, 9];
        let mut cpu_expected = Vec::new();
        for &tok in &prompt {
            cpu_expected.push(cpu.forward_token(tok, cpu.position()).unwrap().to_vec());
        }
        let shared_thread = Arc::clone(&shared);
        let gguf_thread = Arc::clone(&gguf);
        let table_thread = Arc::clone(&table);
        let cfg_thread = cfg.clone();
        let other_prompt = [7u32, 3, 11, 2];
        let mut cpu_other = DeepSeekV41Runner::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            Some(Arc::clone(&table)),
            2,
        )
        .unwrap();
        let mut cpu_other_expected = Vec::new();
        for &tok in &other_prompt {
            cpu_other_expected.push(
                cpu_other
                    .forward_token(tok, cpu_other.position())
                    .unwrap()
                    .to_vec(),
            );
        }
        let (a_res, b_res) = std::thread::scope(|s| {
            let ta = s.spawn(move || -> Result<Vec<Vec<f32>>, EngineError> {
                let mut r = shared_thread.create_runner(Some(table_thread), 2)?;
                let mut out = Vec::new();
                for (i, &tok) in prompt.iter().enumerate() {
                    out.push(r.forward_token(tok, i)?.to_vec());
                }
                Ok(out)
            });
            let shared_b = Arc::clone(&shared);
            let gguf_b = Arc::clone(&gguf_thread);
            let cfg_b = cfg_thread;
            let tb = s.spawn(move || -> Result<Vec<Vec<f32>>, EngineError> {
                let table_b = Arc::new(EngramTable::new(Arc::clone(&gguf_b), &cfg_b, 0, None)?);
                let mut r = shared_b.create_runner(Some(table_b), 2)?;
                let mut out = Vec::new();
                for (i, &tok) in other_prompt.iter().enumerate() {
                    out.push(r.forward_token(tok, i)?.to_vec());
                }
                Ok(out)
            });
            (ta.join().unwrap(), tb.join().unwrap())
        });
        let a_out = a_res.unwrap();
        let b_out = b_res.unwrap();
        for (i, (gpu_row, cpu_row)) in a_out.iter().zip(cpu_expected.iter()).enumerate() {
            assert_eq!(argmax(gpu_row), argmax(cpu_row), "slot A argmax at {i}");
            let diff = gpu_row
                .iter()
                .zip(cpu_row.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 5e-3, "slot A diff {diff}");
        }
        for (i, (gpu_row, cpu_row)) in b_out.iter().zip(cpu_other_expected.iter()).enumerate() {
            assert_eq!(argmax(gpu_row), argmax(cpu_row), "slot B argmax at {i}");
            let diff = gpu_row
                .iter()
                .zip(cpu_row.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 5e-3, "slot B diff {diff}");
        }
    }

    #[test]
    fn gpu_budget_and_geometry_validation_rejects_cleanly() {
        if !gpu_available() {
            eprintln!(
                "skipping gpu_budget_and_geometry_validation_rejects_cleanly: no GPU adapter"
            );
            return;
        }
        let gguf = Arc::new(crate::deepseek_v41::test_fixture::gpu_quant_gguf());
        let cfg = DeepSeekV41Config::from_gguf(&gguf).unwrap();
        let opts = |vram: Option<u64>, host: Option<u64>| DeepSeekV41GpuOptions {
            vram_budget_mib: vram,
            host_expert_cache_mib: host,
            vram_expert_cache_mib: None,
            container_path: None,
        };
        let opts_cache =
            |vram: Option<u64>, host: Option<u64>, cache: Option<u64>| DeepSeekV41GpuOptions {
                vram_budget_mib: vram,
                host_expert_cache_mib: host,
                vram_expert_cache_mib: cache,
                container_path: None,
            };
        let err = match DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            opts(Some(1), Some(0)),
        ) {
            Ok(_) => panic!("VRAM budget 1 MiB must be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("VRAM budget") && err.contains("too small"),
            "{err}"
        );
        assert!(
            err.contains("aux table")
                && err.contains("raw expert tables")
                && err.contains("dummy")
                && err.contains("uniform arena"),
            "budget error must account for all preflight buffers: {err}"
        );
        let shared0 = DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            opts_cache(None, Some(0), Some(0)),
        )
        .expect("zero host cache");
        let summary0 = shared0.summary().clone();
        assert_eq!(summary0.vram_expert_cache_slots, 0);
        assert_eq!(
            summary0.vram_expert_pool_slots as usize,
            summary0
                .vram_expert_pool_bytes
                .div_ceil(summary0.expert_slot_bytes)
                .max(1) as usize,
            "no-cache pool must hold only the active wave"
        );
        let shared_auto =
            DeepSeekV41GpuShared::new(Arc::clone(&gguf), cfg.clone(), 16, 1, opts(None, Some(0)))
                .expect("automatic VRAM cache");
        let auto_summary = shared_auto.summary().clone();
        assert!(auto_summary.vram_expert_cache_slots > 0);
        assert!(auto_summary.vram_expert_pool_slots >= summary0.vram_expert_pool_slots);
        if let Some(mib) = summary0.expert_slot_bytes.checked_div(MIB) {
            if mib >= 1 && summary0.expert_slot_bytes > MIB {
                let err = match DeepSeekV41GpuShared::new(
                    Arc::clone(&gguf),
                    cfg.clone(),
                    16,
                    1,
                    opts_cache(None, Some(0), Some(1)),
                ) {
                    Ok(_) => panic!("VRAM cache smaller than one slot must be rejected"),
                    Err(e) => e.to_string(),
                };
                assert!(err.contains("smaller than one packed expert slot"), "{err}");
            }
        }
        let err = match DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            opts_cache(None, Some(0), Some(1_048_576)),
        ) {
            Ok(_) => panic!("oversized VRAM cache must be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("VRAM budget headroom") || err.contains("storage buffer limit"),
            "{err}"
        );
        // Explicitly requesting a budget smaller than one packed expert slot
        // is rejected; exercise this when the fixture slot exceeds 1 MiB.
        if summary0.expert_slot_bytes > MIB {
            let err = match DeepSeekV41GpuShared::new(
                Arc::clone(&gguf),
                cfg.clone(),
                16,
                1,
                opts(None, Some(1)),
            ) {
                Ok(_) => panic!("host cache 1 MiB must be rejected"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("smaller than one packed expert slot"), "{err}");
        }
        // Preflight budget is checked from metadata before any device buffer
        // allocation: one byte below vram_fixed must fail, and ceiling MiB fits.
        let fixed = summary0.vram_fixed_bytes;
        let below_mib = fixed.saturating_sub(1) / MIB;
        assert!(below_mib > 0);
        let err = match DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            opts_cache(Some(below_mib), Some(0), Some(0)),
        ) {
            Ok(_) => panic!("budget {below_mib} MiB must be rejected as too small"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("VRAM budget") && err.contains("too small") && err.contains("aux table"),
            "{err}"
        );
        let exact_mib = fixed.div_ceil(MIB);
        let shared_exact = DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            opts_cache(Some(exact_mib), Some(0), Some(0)),
        )
        .expect("ceiling-MiB budget must cover vram_fixed");
        assert_eq!(shared_exact.summary().vram_fixed_bytes, fixed);
        let err = match DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            8_000_000,
            1,
            opts(None, Some(0)),
        ) {
            Ok(_) => panic!("oversized capacity must be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("storage buffer limit") || err.contains("buffer"),
            "{err}"
        );
        let err = match DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            opts_cache(
                None,
                Some(MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB + 1),
                Some(0),
            ),
        ) {
            Ok(_) => panic!("oversized host cache must be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("exceeds the supported maximum"), "{err}");
        let err = match DeepSeekV41GpuShared::new(Arc::clone(&gguf), cfg, 0, 1, opts(None, Some(0)))
        {
            Ok(_) => panic!("zero capacity must be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("capacity must be positive"), "{err}");
    }

    #[test]
    fn gpu_tiny_fixture_matches_cpu_runner() {
        if !gpu_available() {
            eprintln!("skipping gpu_tiny_fixture_matches_cpu_runner: no GPU adapter");
            return;
        }
        let gguf = Arc::new(tiny_gguf());
        let cfg = small_config();
        let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
        let shared = DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            32,
            1,
            DeepSeekV41GpuOptions {
                vram_budget_mib: None,
                host_expert_cache_mib: Some(0),
                vram_expert_cache_mib: None,
                container_path: None,
            },
        )
        .expect("gpu shared");
        let mut cpu = DeepSeekV41Runner::new(
            Arc::clone(&gguf),
            cfg.clone(),
            32,
            Some(Arc::clone(&table)),
            4,
        )
        .unwrap();
        let mut gpu = shared.create_runner(Some(Arc::clone(&table)), 4).unwrap();
        // Per-slot state accounting must recompute scratch for the queried
        // capacity (idx_scores is capacity-dependent), not reuse the
        // configured capacity layout.
        let st16 = StateLayout::new(&cfg, 16).unwrap();
        let sc16 = ScratchLayout::new(&cfg, 16).unwrap();
        let exp_act_words = MAX_PREFILL_BATCH
            .saturating_mul(cfg.n_expert_used.min(cfg.n_expert))
            .saturating_mul(cfg.moe_inter.saturating_add(cfg.n_embd));
        let rb16 = cfg
            .n_vocab
            .max(cfg.n_expert)
            .max(16usize.saturating_add(2))
            .max(4);
        let expected16 = buffer_size((st16.total_words as u64) * 4)
            + buffer_size((sc16.total_words as u64) * 4)
            + buffer_size((IDS_WORDS as u64) * 4)
            + buffer_size((exp_act_words as u64) * 4)
            + readback_size(rb16);
        assert_eq!(gpu.state_bytes_at(16) as u64, expected16);
        assert_ne!(gpu.state_bytes_at(16), gpu.state_bytes_at(32));
        let prompt = [3u32, 7, 11, 5, 9, 2];
        let mut max_diff = 0.0f32;
        for (i, &tok) in prompt.iter().enumerate() {
            let lc = cpu.forward_token(tok, i).unwrap().to_vec();
            let lg = gpu.forward_token(tok, i).unwrap().to_vec();
            let diff = lc
                .iter()
                .zip(lg.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_diff = max_diff.max(diff);
            assert!(
                lc.iter().all(|v| v.is_finite()) && lg.iter().all(|v| v.is_finite()),
                "non-finite logits at {i}"
            );
            assert_eq!(argmax(&lc), argmax(&lg), "argmax mismatch at token {i}");
        }
        // Degraded (no Engram) comparison.
        let mut cpu_deg =
            DeepSeekV41Runner::new(Arc::clone(&gguf), cfg.clone(), 32, None, 4).unwrap();
        let mut gpu_deg = shared.create_runner(None, 4).unwrap();
        let mut deg_diff = 0.0f32;
        for (i, &tok) in prompt.iter().enumerate() {
            let lc = cpu_deg.forward_token(tok, i).unwrap().to_vec();
            let lg = gpu_deg.forward_token(tok, i).unwrap().to_vec();
            let diff = lc
                .iter()
                .zip(lg.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            deg_diff = deg_diff.max(diff);
        }
        assert!(deg_diff < 1e-6, "degraded max diff {deg_diff}");
        let mut tok = argmax(cpu.logits());
        for step in 0..4 {
            let pos = prompt.len() + step;
            let lc = cpu.forward_token(tok, pos).unwrap().to_vec();
            let lg = gpu.forward_token(tok, pos).unwrap().to_vec();
            let diff = lc
                .iter()
                .zip(lg.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_diff = max_diff.max(diff);
            assert_eq!(
                argmax(&lc),
                argmax(&lg),
                "decode argmax mismatch step {step}"
            );
            tok = argmax(cpu.logits());
        }
        assert!(max_diff < 1e-6, "max logit diff {max_diff}");
        // Chunked prefill equivalence: chunk sizes cannot change the
        // token-sequential state machine outputs.
        let mut g1 = shared.create_runner(Some(Arc::clone(&table)), 1).unwrap();
        let mut g3 = shared.create_runner(Some(Arc::clone(&table)), 3).unwrap();
        let l1 = g1.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        let l3 = g3.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        assert_eq!(
            l1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            l3.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        gpu.rewind(2).unwrap();
        cpu.rewind(2).unwrap();
        let tail = [2u32, 9, 21];
        let lg = gpu.prefill_batch(&tail, 2, true).unwrap().unwrap();
        let lc = cpu.prefill_batch(&tail, 2, true).unwrap().unwrap();
        let diff = lc
            .iter()
            .zip(lg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-6, "rewind diff {diff}");
    }
}
