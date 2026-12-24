//! GPU/hybrid forward pass for DeepSeek-V4.1-Flash (`deepseek_v41`).
//!
//! The full 40-layer text stack executes as WGSL compute kernels on a wgpu
//! device: dense raw-quant/F32 GEMVs, mHC mixing/Sinkhorn/post, RMSNorm, RoPE,
//! FP8/FP4 quant-dequant emulation, compressors, indexer scoring, sparse
//! attention with sinks, routed and shared MoE, Engram projection/gate and the
//! output head. Routed experts live in a host-RAM tier and are evaluated on the
//! CPU, while the most used ones are kept in spare VRAM and run on the GPU; with
//! the tier disabled every expert is staged per layer into a VRAM active buffer
//! for the raw GGML IQ1_M/IQ2_XXS/IQ2_XS (or F32) kernels. The Engram table is
//! gathered on the host from the companion mmap + hot-row cache; indexer
//! candidate/topk selection and router top-k selection run on the host from
//! compact GPU score/logit readbacks.

mod prefill;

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
use crate::deepseek_v41::engram::{EngramTable, TABLE_TENSOR as ENGRAM_TABLE_TENSOR};
use crate::deepseek_v41::ops::{
    engram_hash_rows, rope_inv_freq, route_weights, select_candidate_mask, select_experts,
    sqrt_softplus_scores, topk_sorted_indices, YarnParams,
};
use crate::forward::mat_view;
use crate::gpu::{fits_gemv4, gemv4_width, quant_gemv4_source};
use crate::gpu_awake::GpuKeepAwake;
use crate::gpu_checkpoint::Checkpoints;
use crate::gpu_context::{Placement, Resize};
use crate::gpu_memory::WeightBuffer;
use crate::gpu_stream::OnDemand;
use crate::host_experts::{
    default_host_expert_budget_mib, release_mapping, EvalScratch, ExpertActivation, ExpertLayer,
    ExpertMatrix, ExpertView, HostExperts, RoutedExpert, VramExperts,
};
use crate::keeps::{InVram, Marks, Rows};
use crate::planner::MIB;
use crate::prompt_images::PromptImages;
use crate::EngineError;

pub const DEFAULT_DEEPSEEK_V41_VRAM_BUDGET_MIB: u64 = 14_336;
const PARAM_WORDS: usize = 64;
const BATCH_SLOTS: usize = 256;
const UNIFORM_ARENA_BYTES: u64 = 32 * 1024 * 1024;
const MAX_ATTN_REFS: usize = 1024;
const MAX_HEAD_DIM: usize = 1024;
const MAX_HC: usize = 4;
const MAX_TOPK: usize = 16;
const MAX_INDEX_HEADS: usize = 32;
const REFS_WORD_OFF: u32 = 0;
const ROUTE_WORD_OFF: u32 = 1024;
/// Slots of the VRAM-cached experts of the current layer.
const CACHED_ROUTE_WORD_OFF: u32 = ROUTE_WORD_OFF + MAX_TOPK as u32;
const IDS_WORDS: usize = 1088;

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
    /// Host-RAM tier for routed experts, which are then evaluated on the CPU.
    /// `None` uses the available memory minus a reserve; `Some(0)` disables the
    /// tier and streams every routed expert to the GPU.
    pub host_expert_cache_mib: Option<u64>,
    /// Main container path used for direct positioned reads of routed-expert
    /// slices when streaming (falls back to mmap packing when absent).
    pub container_path: Option<PathBuf>,
    /// Low-memory profile: caps the automatic host cache at 1 GiB and the
    /// default VRAM budget at 8 GiB.
    pub low_memory: bool,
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

    /// Four-row kernel for a projection whose shape allows it.
    fn gemv4_entry(self, rows: usize) -> &'static str {
        let entries = match self {
            Self::F32 => &GEMV4_ENTRIES[0..3],
            Self::Q8_0 => &GEMV4_ENTRIES[3..6],
            Self::Q5K => &GEMV4_ENTRIES[6..9],
        };
        entries[gemv4_width(rows)]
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
    buffer: WeightBuffer,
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
    moe_y: u32,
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
    total_words: u32,
}

/// Room for the index scores of `capacity` positions. It is small enough to
/// reserve for the longest context at once.
fn score_rows(cfg: &DeepSeekV41Config, capacity: usize) -> usize {
    capacity.max(cfg.context_length).saturating_add(2)
}

/// Words the CPU reads back at most after a batch.
fn readback_words(cfg: &DeepSeekV41Config, capacity: usize) -> usize {
    cfg.n_vocab
        .max(cfg.n_expert.saturating_add(cfg.n_embd))
        .max(score_rows(cfg, capacity))
}

/// Bytes of the compressed key-value cache and of the index key cache of a layer
/// for `capacity` positions; 0 if it has none. Both have a row per `ratio`
/// positions.
fn cache_bytes(cfg: &DeepSeekV41Config, layer: usize, capacity: usize) -> [u64; 2] {
    let ratio = cfg.compress_ratios[layer] as usize;
    let bytes = |present: bool, row: usize| {
        if !present || ratio == 0 {
            return 0;
        }
        let rows = (capacity / ratio) as u64 + 1;
        buffer_size(rows.saturating_mul(row as u64 * 4))
    };
    [
        bytes(cfg.is_kv_source(layer), cfg.head_dim),
        bytes(cfg.owns_index_key(layer), cfg.index_head_dim),
    ]
}

/// Bytes of the caches of all layers for `capacity` positions.
fn caches_bytes(cfg: &DeepSeekV41Config, capacity: usize) -> u64 {
    (0..cfg.n_layer)
        .flat_map(|layer| cache_bytes(cfg, layer, capacity))
        .fold(0, u64::saturating_add)
}

/// The caches of a runner that grow with its context, per layer.
struct RowCaches {
    compress: Vec<Option<wgpu::Buffer>>,
    index: Vec<Option<wgpu::Buffer>>,
}

const COMPRESS_LABEL: &str = "loki-ds41-compressed-kv";
const INDEX_LABEL: &str = "loki-ds41-index-keys";

impl RowCaches {
    fn in_vram(device: &wgpu::Device, cfg: &DeepSeekV41Config, capacity: usize) -> Self {
        let buffer = |bytes: u64, label| (bytes > 0).then(|| storage_buffer(device, label, bytes));
        let (compress, index) = (0..cfg.n_layer)
            .map(|layer| {
                let [compress, index] = cache_bytes(cfg, layer, capacity);
                (buffer(compress, COMPRESS_LABEL), buffer(index, INDEX_LABEL))
            })
            .unzip();
        Self { compress, index }
    }

    /// Resize to `capacity` positions, keeping the first `kept`.
    fn resize(
        &mut self,
        resize: &Resize<'_>,
        cfg: &DeepSeekV41Config,
        capacity: usize,
        kept: usize,
        placement: Placement,
    ) -> Result<(), EngineError> {
        for layer in 0..cfg.n_layer {
            let [compress, index] = cache_bytes(cfg, layer, capacity);
            let [kept_compress, kept_index] = cache_bytes(cfg, layer, kept);
            if let Some(rows) = &mut self.compress[layer] {
                resize.replace(rows, COMPRESS_LABEL, compress, kept_compress, placement)?;
                resize.release_replaced();
            }
            if let Some(rows) = &mut self.index[layer] {
                // Every token reads the index keys of all rows: worth some VRAM.
                let near = Placement::Vram;
                if resize
                    .replace(rows, INDEX_LABEL, index, kept_index, near)
                    .is_err()
                {
                    resize.replace(rows, INDEX_LABEL, index, kept_index, placement)?;
                }
                resize.release_replaced();
            }
        }
        Ok(())
    }
}

impl ScratchLayout {
    fn new(cfg: &DeepSeekV41Config, capacity: usize) -> Result<Self, EngineError> {
        let mut cur = 0usize;
        let mut alloc = |n: usize| -> Result<u32, EngineError> {
            let off = cur;
            // Offsets are vec4 aligned for the four-row kernels.
            cur = cur
                .checked_add(n.max(1).next_multiple_of(4))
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
        let moe_y = alloc(hidden)?;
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
        let idx_scores = alloc(score_rows(cfg, capacity))?;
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
            moe_y,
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
            total_words: cur as u32,
        })
    }
}

struct StateLayout {
    window_base: u32,
    partial_kv: Vec<Option<u32>>,
    partial_score: Vec<Option<u32>>,
    total_words: u32,
}

impl StateLayout {
    fn new(cfg: &DeepSeekV41Config) -> Result<Self, EngineError> {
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
        let mut partial_kv = vec![None; cfg.n_layer];
        let mut partial_score = vec![None; cfg.n_layer];
        for layer in 0..cfg.n_layer {
            let ratio = cfg.compress_ratios[layer] as usize;
            if cfg.is_kv_source(layer) && ratio > 1 {
                let part = ratio
                    .checked_mul(cfg.head_dim)
                    .ok_or_else(|| gpu_err("compressor partial size overflow"))?;
                partial_kv[layer] = Some(alloc(part)?);
                partial_score[layer] = Some(alloc(part)?);
            }
        }
        Ok(Self {
            window_base,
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

const GEMV4_ENTRIES: [&str; 9] = [
    "gemv4_f32_32",
    "gemv4_f32_64",
    "gemv4_f32_128",
    "gemv4_q8_0_32",
    "gemv4_q8_0_64",
    "gemv4_q8_0_128",
    "gemv4_q5k_32",
    "gemv4_q5k_64",
    "gemv4_q5k_128",
];

const STD_ENTRIES: [&str; 22] = [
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

/// The routed experts of every layer as the host tier sees them. Gate and up
/// rows of one expert are adjacent in a joint tensor.
fn host_expert_layers(
    cfg: &DeepSeekV41Config,
    metas: &[ExpertLayerMeta],
) -> Vec<Option<ExpertLayer>> {
    let (hidden, inter) = (cfg.n_embd, cfg.moe_inter);
    metas
        .iter()
        .enumerate()
        .map(|(layer, meta)| {
            let gate_up = |inner: usize| ExpertMatrix {
                tensor: meta.gate_tensor.clone(),
                rows: inter,
                cols: hidden,
                stride: meta.gate_per_expert_bytes,
                inner,
            };
            Some(ExpertLayer {
                gate: gate_up(0),
                up: gate_up(inter * meta.gate_row_bytes),
                down: ExpertMatrix {
                    tensor: meta.down_tensor.clone(),
                    rows: hidden,
                    cols: inter,
                    stride: meta.down_per_expert_bytes,
                    inner: 0,
                },
                activation: ExpertActivation::SiluClamped(cfg.swiglu_clamp_exp[layer]),
            })
        })
        .collect()
}

/// Routed experts kept in VRAM, in the packed slot layout of the raw kernels.
struct VramCache {
    shards: Vec<Arc<wgpu::Buffer>>,
    slots_per_shard: usize,
    slots: usize,
    slot_bytes: u64,
    /// Slot of every cached `layer * n_expert + expert`.
    map: HashMap<u32, u32>,
    free: Vec<u32>,
}

impl VramCache {
    fn new(device: &wgpu::Device, slots: usize, slot_bytes: u64, max_buffer_bytes: u64) -> Self {
        let slots_per_shard = ((max_buffer_bytes / slot_bytes.max(1)) as usize).max(1);
        let shards = (0..slots.div_ceil(slots_per_shard))
            .map(|shard| {
                let here = slots_per_shard.min(slots - shard * slots_per_shard);
                Arc::new(storage_buffer(
                    device,
                    "loki-ds41-expert-cache",
                    here as u64 * slot_bytes,
                ))
            })
            .collect();
        Self {
            shards,
            slots_per_shard,
            slots,
            slot_bytes,
            map: HashMap::with_capacity(slots),
            free: (0..slots as u32).rev().collect(),
        }
    }

    /// `(shard, slot within the shard)` of a cached expert.
    fn locate(&self, key: u32) -> Option<(usize, u32)> {
        let slot = *self.map.get(&key)? as usize;
        Some((
            slot / self.slots_per_shard,
            (slot % self.slots_per_shard) as u32,
        ))
    }
}

/// The VRAM cache as the target of host-tier promotions.
struct CachedExperts<'a> {
    shared: &'a DeepSeekV41GpuShared,
    cache: &'a mut VramCache,
}

impl VramExperts for CachedExperts<'_> {
    fn slot_bytes(&self) -> u64 {
        self.cache.slot_bytes
    }

    fn free_slots(&self) -> usize {
        self.cache.free.len()
    }

    fn cached_keys(&self) -> Vec<u32> {
        self.cache.map.keys().copied().collect()
    }

    fn evict(&mut self, key: u32) {
        if let Some(slot) = self.cache.map.remove(&key) {
            self.cache.free.push(slot);
        }
    }

    fn upload(&mut self, key: u32, layer: usize, view: ExpertView<'_>) -> Result<(), EngineError> {
        let slot = self
            .cache
            .free
            .pop()
            .ok_or_else(|| gpu_err("no free expert slot in VRAM"))?;
        let shard = &self.cache.shards[slot as usize / self.cache.slots_per_shard];
        let offset = (slot as usize % self.cache.slots_per_shard) as u64 * self.cache.slot_bytes;
        let packed = NonZeroU64::new(self.cache.slot_bytes)
            .and_then(|size| self.shared.queue.write_buffer_with(shard, offset, size))
            .ok_or_else(|| gpu_err("cannot stage an expert upload"))
            .and_then(|mut target| {
                pack_expert_view(&mut target, &self.shared.expert_layers[layer], view)
            });
        if let Err(error) = packed {
            self.cache.free.push(slot);
            return Err(error);
        }
        self.cache.map.insert(key, slot);
        Ok(())
    }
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
    max_topk: usize,
    exp_tmp_off: u32,
    readback_words: usize,
    /// Host tier evaluating routed experts on the CPU (`None`: stage them).
    host: Option<HostExperts>,
    vram: Mutex<VramCache>,
    /// Bridges the CPU phases of host-tier passes.
    awake: Option<GpuKeepAwake>,
    /// For long prompts, if the kernels handle the shapes of the model.
    long_chunk: Mutex<OnDemand<prefill::LongChunk>>,
    reads_chunks: bool,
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
        let state_layout = StateLayout::new(&cfg)?;
        let (expert_layers, slot_words, slot_bytes, total_keys) = build_expert_meta(&gguf, &cfg)?;
        let max_expert_slice_bytes = expert_layers
            .iter()
            .map(|m| m.gate_per_expert_bytes.max(m.down_per_expert_bytes))
            .max()
            .unwrap_or(0);
        let max_topk = cfg.n_expert_used.min(cfg.n_expert);
        if max_topk == 0 || max_topk > MAX_TOPK {
            return Err(unsupported("invalid MoE top-k"));
        }
        let active_expert_bytes = buffer_size(
            slot_bytes
                .checked_mul(max_topk as u64)
                .ok_or_else(|| gpu_err("active expert buffer size overflow"))?,
        );
        let exp_tmp_off = max_topk
            .checked_mul(cfg.moe_inter)
            .ok_or_else(|| gpu_err("expert intermediate offset overflow"))?;
        if exp_tmp_off > u32::MAX as usize {
            return Err(gpu_err("expert intermediate exceeds u32 words"));
        }
        let exp_act_words = max_topk
            .checked_mul(cfg.moe_inter.saturating_add(cfg.n_embd))
            .ok_or_else(|| gpu_err("expert intermediate size overflow"))?;
        let scratch_bytes_per_slot = buffer_size((scratch_layout.total_words as u64) * 4);
        let fixed_state_bytes = buffer_size((state_layout.total_words as u64) * 4);
        let state_bytes_per_slot = fixed_state_bytes.saturating_add(caches_bytes(&cfg, capacity));
        let ids_bytes = buffer_size((IDS_WORDS as u64) * 4);
        let exp_act_bytes = buffer_size((exp_act_words as u64) * 4);
        let readback_words = readback_words(&cfg, capacity);
        let readback_bytes = readback_size(readback_words);
        let per_slot_vram = state_bytes_per_slot
            .saturating_add(scratch_bytes_per_slot)
            .saturating_add(ids_bytes)
            .saturating_add(exp_act_bytes)
            .saturating_add(readback_bytes)
            .saturating_add(active_expert_bytes);

        let host_cache_mib = options
            .host_expert_cache_mib
            .unwrap_or_else(|| default_host_expert_budget_mib(options.low_memory));
        if host_cache_mib > MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB {
            return Err(unsupported(format!(
                "host expert cache budget {host_cache_mib} MiB exceeds the supported maximum {MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB} MiB"
            )));
        }
        let host_layers = host_expert_layers(&cfg, &expert_layers);
        let host_bytes = mib_to_bytes(host_cache_mib)?;
        let with_host = host_bytes >= HostExperts::min_budget_bytes(&gguf, &host_layers)?.max(1);
        if !with_host && options.host_expert_cache_mib.is_some_and(|mib| mib > 0) {
            return Err(unsupported(format!(
                "--host-expert-cache-mib {host_cache_mib} MiB is smaller than one packed expert slot ({:.2} MiB, {slot_bytes} bytes)",
                slot_bytes as f64 / MIB as f64
            )));
        }
        // Only the streaming path reads through this handle. With a host tier it
        // must stay closed: a buffered handle opened while the file is mapped keeps
        // Windows serialising the tier's unbuffered reads after the mapping is gone.
        let expert_file = if !with_host
            && expert_layers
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
        let vram_budget_mib = options.vram_budget_mib.unwrap_or_else(|| {
            crate::gpu_memory::default_vram_budget_mib(
                DEFAULT_DEEPSEEK_V41_VRAM_BUDGET_MIB,
                options.low_memory,
            )
        });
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
        let vram_fixed = dense_budget_bytes
            .saturating_add(aux_bytes)
            .saturating_add(raw_tables_bytes)
            .saturating_add(DUMMY_BYTES)
            .saturating_add(UNIFORM_ARENA_BYTES)
            .saturating_add(per_slot_vram.saturating_mul(slots as u64));
        if vram_fixed > vram_budget {
            return Err(unsupported(format!(
                "VRAM budget {vram_budget_mib} MiB ({vram_budget} bytes) is too small: dense weights {} MiB + aux table {} MiB + raw expert tables {} KiB + dummy {} B + uniform arena {} MiB + {slots} slot(s) x (state {} MiB + scratch {} MiB + ids {} KiB + expert intermediate {} KiB + readback {} KiB + active experts {} MiB) = {} MiB; raise --vram-budget-mib or lower --ctx-size/slots",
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
                vram_fixed / MIB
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
        check_storage_limit("uniform arena", UNIFORM_ARENA_BYTES, &limits)?;
        check_storage_limit("state buffer", fixed_state_bytes, &limits)?;
        for bytes in (0..cfg.n_layer).flat_map(|layer| cache_bytes(&cfg, layer, capacity)) {
            check_storage_limit("attention cache buffer", bytes, &limits)?;
        }
        check_storage_limit("scratch buffer", scratch_bytes_per_slot, &limits)?;
        check_storage_limit("active expert buffer", active_expert_bytes, &limits)?;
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
        let source = quant_gemv4_source(&["f32", "q8_0", "q5k"]);
        for entry in GEMV4_ENTRIES {
            pipes.insert(
                entry,
                make_pipe(&device, &std_layout, entry, &source, entry),
            );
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
            let buffer = WeightBuffer::new(&device, &entry.name, entry.size);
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

        // Without a host tier the experts are staged from the mapping. The tier
        // starts reading at once, so it is created after the dense upload.
        let gguf = if with_host {
            release_mapping(&gguf, |tensor| {
                matches!(
                    tensor.name.as_str(),
                    "token_embd.weight" | "engram_token_map" | ENGRAM_TABLE_TENSOR
                )
            })?
        } else {
            gguf
        };
        let host = HostExperts::new(
            Arc::clone(&gguf),
            host_layers,
            cfg.n_expert,
            host_bytes,
            true,
        )?;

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

        // Spare VRAM holds the most used experts, which only the host tier
        // promotes and only the raw kernels can address.
        let raw_experts = expert_layers
            .iter()
            .all(|meta| meta.gate_kind != RawExpertKind::F32);
        let vram_slots = if host.is_some() && raw_experts {
            let spare = vram_budget - vram_fixed;
            let spare = spare.saturating_sub(prefill::vram_bytes(&cfg, slot_bytes));
            (spare / slot_bytes).min(total_keys as u64) as usize
        } else {
            0
        };
        let vram = VramCache::new(
            &device,
            vram_slots,
            slot_bytes,
            limits
                .max_buffer_size
                .min(u64::from(limits.max_storage_buffer_binding_size)),
        );
        let vram_cache_bytes = vram_slots as u64 * slot_bytes;
        let awake = host
            .as_ref()
            .and_then(|_| GpuKeepAwake::new(&device, &queue));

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

        let host_slots = host.as_ref().map_or(0, |host| host.capacity() as u32);
        let host_bytes = host.as_ref().map_or(0, HostExperts::budget_bytes);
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
            if host.is_some() {
                format!("{} evaluated on the CPU or from VRAM", kinds.join("/"))
            } else {
                format!("{} streamed to the GPU", kinds.join("/"))
            }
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
            host_expert_cache_slots: host_slots,
            host_expert_cache_bytes: host_bytes,
            host_expert_cache_slot_bytes: slot_bytes,
            host_expert_cache_enabled: host.is_some(),
            vram_expert_cache_slots: vram.slots as u32,
            vram_expert_cache_bytes: vram_cache_bytes,
            configured_capacity: capacity,
            state_vram_bytes_per_slot: state_bytes_per_slot
                .saturating_add(ids_bytes)
                .saturating_add(exp_act_bytes)
                .saturating_add(readback_bytes),
            scratch_vram_bytes_per_slot: scratch_bytes_per_slot,
            vram_budget_mib,
            vram_fixed_bytes: vram_fixed,
            vram_headroom_bytes: vram_budget.saturating_sub(vram_fixed + vram_cache_bytes),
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
                if host.is_some() {
                    "routed experts that are not cached in VRAM, evaluated from the host-RAM tier"
                } else {
                    "routed-expert staging from the container into a per-layer VRAM active buffer"
                }
                .into(),
                "Engram n-gram hash row computation + host table row gather/dequantize (24 rows at layers 1 and 14), then upload".into(),
                "sampling and final logits readback".into(),
            ],
        };

        let mut shared = Self {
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
            max_topk,
            exp_tmp_off: exp_tmp_off as u32,
            readback_words,
            host,
            vram: Mutex::new(vram),
            awake,
            long_chunk: Mutex::default(),
            reads_chunks: false,
            summary,
            uniform_arena,
            uniform_stride,
            uniform_state: Mutex::new(UniformArenaState::default()),
            uniform_cv: Condvar::new(),
            bg_cache: Mutex::new(HashMap::new()),
            capacity,
            scratch_layout,
            state_layout,
        };
        shared.reads_chunks = prefill::supported(&shared);
        Ok(Arc::new(shared))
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
    fn host_stats(&self) -> Option<crate::host_experts::HostExpertStats> {
        self.host.as_ref().map(HostExperts::stats)
    }

    fn lock_vram(&self) -> std::sync::MutexGuard<'_, VramCache> {
        self.vram
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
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

    fn purge_bind_groups(&self, runner_id: u64) {
        let mut cache = self.bg_cache.lock().unwrap_or_else(|p| p.into_inner());
        cache.retain(|key, _| key[0] != runner_id as usize);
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
    state: Arc<wgpu::Buffer>,
    caches: Arc<RowCaches>,
    ids: Arc<wgpu::Buffer>,
    exp_pool: Arc<wgpu::Buffer>,
    exp_act: Arc<wgpu::Buffer>,
    readback: Arc<wgpu::Buffer>,
    raw_bg: Arc<wgpu::BindGroup>,
    /// Raw-kernel bindings per VRAM cache shard.
    cache_bgs: Arc<[Arc<wgpu::BindGroup>]>,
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
    runner_id: u64,
    scratch: &'a wgpu::Buffer,
    state: &'a wgpu::Buffer,
    ids: &'a wgpu::Buffer,
    exp_pool: &'a wgpu::Buffer,
    exp_act: &'a wgpu::Buffer,
    readback: &'a wgpu::Buffer,
    raw_bg: Arc<wgpu::BindGroup>,
    cache_bgs: Arc<[Arc<wgpu::BindGroup>]>,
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
    fn new(shared: &'a DeepSeekV41GpuShared, runner_id: u64, bufs: &'a RunnerGpuBufs) -> Self {
        let base = shared.reserve_uniform_region();
        Self {
            shared,
            runner_id,
            scratch: &bufs.scratch,
            state: &bufs.state,
            ids: &bufs.ids,
            exp_pool: &bufs.exp_pool,
            exp_act: &bufs.exp_act,
            readback: &bufs.readback,
            raw_bg: Arc::clone(&bufs.raw_bg),
            cache_bgs: Arc::clone(&bufs.cache_bgs),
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
        let mut rec = [0u32; PARAM_WORDS];
        let n = words.len().min(PARAM_WORDS);
        rec[..n].copy_from_slice(&words[..n]);
        let mut bytes = vec![0u8; stride];
        let copy = (PARAM_WORDS * 4).min(stride);
        bytes[..copy].copy_from_slice(&bytemuck::cast_slice(&rec)[..copy]);
        self.uniform.extend_from_slice(&bytes);
        Ok(slot as u32)
    }

    fn dispatch(
        &mut self,
        pipe: PipeRef,
        words: &[u32],
        weight: &wgpu::Buffer,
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
        let buffers = [
            weight,
            self.scratch,
            self.state,
            &self.shared.aux,
            self.ids,
            self.exp_pool,
            self.exp_act,
            &self.shared.dummy,
        ];
        let bg = match self.shared.bind_group_for(self.runner_id, buffers) {
            Ok(bg) => bg,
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
        bindings: Arc<wgpu::BindGroup>,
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
            bg: bindings,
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
        weight: &wgpu::Buffer,
        grid: (u32, u32, u32),
    ) -> Result<(), EngineError> {
        self.dispatch(PipeRef::Std(entry), words, weight, grid)
    }

    fn ops(
        &mut self,
        entry: &'static str,
        words: &[u32],
        grid: (u32, u32, u32),
    ) -> Result<(), EngineError> {
        let shared = self.shared;
        self.dispatch(PipeRef::Std(entry), words, &shared.dummy, grid)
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
        let (entry, (gx, gy)) = if fits_gemv4(rows, cols, [x_off, y_off]) {
            (w.kind.gemv4_entry(rows), row_grid(rows / 4))
        } else {
            (w.kind.entry(), row_grid(rows))
        };
        self.dispatch(PipeRef::Std(entry), &p, &w.buffer, (gx, gy, 1))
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

    /// Store `len` values of the scratch buffer as row `row` of a cache.
    fn store_row(
        &mut self,
        src_off: u32,
        cache: &wgpu::Buffer,
        row: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[1] = src_off;
        p[2] = 4;
        p[3] = (row * len) as u32;
        p[4] = len as u32;
        self.std("copy_f32", &p, cache, grid_div(len, 256))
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

    fn scale_f32(&mut self, off: u32, len: usize, scale: f32) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = off;
        p[1] = len as u32;
        p[2] = scale.to_bits();
        self.ops("scale_f32", &p, grid_div(len, 256))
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
        keys: &wgpu::Buffer,
        w_off: u32,
        out_off: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = n_idx as u32;
        p[1] = ih as u32;
        p[2] = id as u32;
        p[3] = q_off;
        p[4] = w_off;
        p[5] = out_off;
        let grid = row_grid(n_idx.div_ceil(8).max(1));
        self.std("indexer_scores", &p, keys, (grid.0, grid.1, 1))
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
        compressed: &wgpu::Buffer,
        sinks_off: u32,
        scale: f32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = n_heads as u32;
        p[1] = hd as u32;
        p[2] = n_refs as u32;
        p[3] = q_off;
        p[4] = out_off;
        p[5] = window_base;
        p[6] = sinks_off;
        p[7] = scale.to_bits();
        p[8] = REFS_WORD_OFF;
        self.std("sparse_attn", &p, compressed, (n_heads as u32, 1, 1))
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

    fn combine_moe(
        &mut self,
        hidden: usize,
        weights: &[f32],
        tmp_off: u32,
        shared_off: u32,
        out_off: u32,
    ) -> Result<(), EngineError> {
        let mut p = [0u32; PARAM_WORDS];
        p[0] = hidden as u32;
        p[1] = weights.len() as u32;
        p[2] = tmp_off;
        p[3] = shared_off;
        p[4] = out_off;
        for (r, w) in weights.iter().enumerate() {
            p[8 + r] = w.to_bits();
        }
        self.ops("combine_moe", &p, grid_div(hidden, 256))
    }

    /// The shared expert (always active, no routing weight).
    fn shared_expert(&mut self, layer: usize) -> Result<(), EngineError> {
        let shared = self.shared;
        let cfg = &shared.cfg;
        let sc = &shared.scratch_layout;
        let lw = &shared.layers[layer];
        let (hidden, inter) = (cfg.n_embd, cfg.moe_inter);
        let limit = cfg.swiglu_clamp_shexp[layer];
        self.gemv(lw.sh_gate, inter, hidden, 0, sc.xin, sc.gate)?;
        self.gemv(lw.sh_up, inter, hidden, 0, sc.xin, sc.up)?;
        self.silu_clamp_mul(inter, sc.gate, sc.up, sc.h, limit)?;
        self.gemv(lw.sh_down, hidden, inter, 0, sc.h, sc.a)
    }

    /// `count` experts whose slots within `bindings` are listed in the ids
    /// buffer from `ids_off`. Results are written from expert output `rank`.
    fn raw_experts(
        &mut self,
        layer: usize,
        bindings: &Arc<wgpu::BindGroup>,
        ids_off: u32,
        rank: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        let shared = self.shared;
        let cfg = &shared.cfg;
        let (hidden, inter) = (cfg.n_embd, cfg.moe_inter);
        let meta = &shared.expert_layers[layer];
        let act_off = (rank * inter) as u32;
        let params = DevParams {
            rows: inter as u32,
            cols: hidden as u32,
            in_off: shared.scratch_layout.xin,
            out_off: act_off,
            experts_off: ids_off,
            slot_words: shared.slot_words,
            layer_base_word: 0,
            mat_off_words: 0,
            row_words: meta.gate_row_words,
            topk: count as u32,
            p0: cfg.swiglu_clamp_exp[layer].to_bits(),
            p1: 0,
            p2: 0,
            p3: 0,
            p4: 0,
            p5: 0,
        };
        let groups = |rows: usize| (rows.div_ceil(8).max(1) as u32, 1, count as u32);
        self.dispatch_raw(
            meta.gate_kind,
            false,
            Arc::clone(bindings),
            &params,
            groups(inter),
        )?;
        let params = DevParams {
            rows: hidden as u32,
            cols: inter as u32,
            in_off: act_off,
            out_off: shared.exp_tmp_off + (rank * hidden) as u32,
            mat_off_words: meta.down_off_words,
            row_words: meta.down_row_words,
            p0: 0,
            ..params
        };
        self.dispatch_raw(
            meta.down_kind,
            true,
            Arc::clone(bindings),
            &params,
            groups(hidden),
        )
    }

    /// The `topk` experts staged in the active buffer.
    fn staged_experts(&mut self, layer: usize, topk: usize) -> Result<(), EngineError> {
        let shared = self.shared;
        let cfg = &shared.cfg;
        let sc = &shared.scratch_layout;
        if topk == 0 || topk > MAX_TOPK {
            return Err(gpu_err("invalid routed expert selection"));
        }
        let hidden = cfg.n_embd;
        let inter = cfg.moe_inter;
        let lim_r = cfg.swiglu_clamp_exp[layer];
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
            let exp_pool = self.exp_pool;
            self.std(
                "experts_f32_gate_up",
                &p,
                exp_pool,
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
            self.std(
                "experts_f32_down",
                &pd,
                exp_pool,
                (hidden as u32, topk as u32, 1),
            )?;
            Ok(())
        } else {
            let bindings = Arc::clone(&self.raw_bg);
            self.raw_experts(layer, &bindings, ROUTE_WORD_OFF, 0, topk)
        }
    }

    fn pending_experts(&mut self, experts: &PendingExperts) -> Result<(), EngineError> {
        if experts.staged {
            self.shared_expert(experts.layer)?;
            self.staged_experts(experts.layer, experts.weights.len())?;
        }
        self.combine_experts(&experts.weights)
    }

    /// Add the shared expert and the weighted expert outputs to the streams.
    fn combine_experts(&mut self, weights: &[f32]) -> Result<(), EngineError> {
        let shared = self.shared;
        let cfg = &shared.cfg;
        let sc = &shared.scratch_layout;
        let hidden = cfg.n_embd;
        self.combine_moe(hidden, weights, shared.exp_tmp_off, sc.a, sc.moe_y)?;
        self.hc_post(
            hidden,
            cfg.hc_mult,
            sc.stack,
            sc.moe_y,
            sc.w_ffn_post,
            sc.w_ffn_comb,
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

/// Pack a resident expert into the slot layout of the raw kernels.
fn pack_expert_view(
    dst: &mut [u8],
    meta: &ExpertLayerMeta,
    view: ExpertView<'_>,
) -> Result<(), EngineError> {
    let gate_stride = meta.gate_row_words as usize * 4;
    for (part, off, row_bytes, stride) in [
        (view.gate, 0, meta.gate_row_bytes, gate_stride),
        (
            view.up,
            meta.up_off_words as usize * 4,
            meta.gate_row_bytes,
            gate_stride,
        ),
        (
            view.down,
            meta.down_off_words as usize * 4,
            meta.down_row_bytes,
            meta.down_row_words as usize * 4,
        ),
    ] {
        let target = dst
            .get_mut(off..)
            .ok_or_else(|| gpu_err("expert slot truncated"))?;
        copy_strided_rows(target, part, part.len() / row_bytes, row_bytes, stride)?;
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
    let st = StateLayout::new(&shared.cfg)?;
    let sc = ScratchLayout::new(&shared.cfg, capacity)?;
    let exp_act_words = shared
        .max_topk
        .saturating_mul(shared.cfg.moe_inter.saturating_add(shared.cfg.n_embd));
    let bytes = buffer_size((st.total_words as u64) * 4)
        .saturating_add(caches_bytes(&shared.cfg, capacity))
        .saturating_add(buffer_size((sc.total_words as u64) * 4))
        .saturating_add(buffer_size((IDS_WORDS as u64) * 4))
        .saturating_add(buffer_size((exp_act_words as u64) * 4))
        .saturating_add(readback_size(readback_words(&shared.cfg, capacity)));
    usize::try_from(bytes).map_err(|_| gpu_err("per-slot state bytes overflow usize"))
}

/// Per-runner buffers of the CPU-evaluated experts.
#[derive(Default)]
struct HostExec {
    /// Keys the current pass evaluated on the CPU.
    computed: Vec<u32>,
    out: Vec<f32>,
    scratch: EvalScratch,
}

/// Expert outputs that the next batch adds to the residual streams.
struct PendingExperts {
    layer: usize,
    weights: Vec<f32>,
    /// The experts wait in the active buffer and still have to run.
    staged: bool,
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
    state: Arc<wgpu::Buffer>,
    /// With the Engram history.
    checkpoints: Checkpoints,
    caches: Arc<RowCaches>,
    ids: Arc<wgpu::Buffer>,
    exp_pool: Arc<wgpu::Buffer>,
    exp_act: Arc<wgpu::Buffer>,
    readback: Arc<wgpu::Buffer>,
    raw_bg: Arc<wgpu::BindGroup>,
    cache_bgs: Arc<[Arc<wgpu::BindGroup>]>,
    /// Buffers of the streaming path.
    staging: Vec<u8>,
    read_temps: Vec<u8>,
    host_exec: HostExec,
    logits: Vec<f32>,
    host_emb: Vec<f32>,
    engram_rows: Vec<u64>,
    engram_emb: Vec<f32>,
    prefill_chunk: usize,
    images: PromptImages,
    /// Where the next long prompt leaves a checkpoint.
    mark: Option<usize>,
    #[cfg(test)]
    fail_next_readback: std::cell::Cell<bool>,
}

impl InVram for DeepSeekV41GpuRunner {
    fn gpu(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.shared.device, &self.shared.queue)
    }

    fn rows(&self) -> Vec<Rows<'_>> {
        let cfg = &self.shared.cfg;
        let caches = [
            (&self.caches.compress, cfg.head_dim),
            (&self.caches.index, cfg.index_head_dim),
        ];
        let rows = caches.into_iter().flat_map(|(layers, row)| {
            let layers = layers.iter().zip(&cfg.compress_ratios);
            layers.filter_map(move |(cache, &ratio)| {
                let row = row as u64 * 4;
                Some(Rows::of_groups(cache.as_ref()?, row, ratio as usize))
            })
        });
        rows.collect()
    }

    fn state(&self, _pos: usize, _marks: Marks) -> Vec<(&wgpu::Buffer, u64)> {
        vec![(&*self.state, self.state.size())]
    }

    /// The Engram history.
    fn marks(&self) -> Marks {
        self.engram_history
    }

    fn checkpoints(&self) -> Option<&Checkpoints> {
        Some(&self.checkpoints)
    }

    fn at(&self) -> usize {
        self.pos
    }

    fn go_on(&mut self, tokens: &[u32], known: usize, marks: Marks) {
        self.checkpoints.forget_after(known);
        self.images = PromptImages::default();
        self.pos = tokens.len();
        self.tokens = tokens.to_vec();
        self.engram_history = marks;
        self.shared_topk.clear();
        self.shared_candidates.clear();
    }
}

impl Drop for DeepSeekV41GpuRunner {
    fn drop(&mut self) {
        self.shared.purge_bind_groups(self.runner_id);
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
        let caches = Arc::new(RowCaches::in_vram(device, cfg, shared.capacity));
        let ids = Arc::new(storage_buffer(
            device,
            "loki-ds41-ids",
            IDS_WORDS as u64 * 4,
        ));
        let exp_pool = Arc::new(storage_buffer(
            device,
            "loki-ds41-exp-pool",
            shared.slot_bytes * shared.max_topk as u64,
        ));
        let exp_act_words = shared
            .max_topk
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
        let cache_bgs = shared
            .lock_vram()
            .shards
            .iter()
            .map(|shard| {
                Arc::new(shared.make_raw_bind_group(
                    scratch.as_ref(),
                    ids.as_ref(),
                    shard.as_ref(),
                    exp_act.as_ref(),
                ))
            })
            .collect();
        // Fixed route slot ids [0, 1, ..., topk-1] used by the device-addressed
        // raw/F32 expert kernels (each staged expert lives in its own slot).
        let mut route_ids = vec![0u32; shared.max_topk];
        for (i, v) in route_ids.iter_mut().enumerate() {
            *v = i as u32;
        }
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
        let logits = vec![0.0f32; cfg.n_vocab];
        let host_emb = vec![0.0f32; cfg.n_embd];
        let hash_cols = cfg.engram_hash_cols();
        let engram_rows = vec![0u64; hash_cols];
        let engram_emb = vec![0.0f32; hash_cols * cfg.engram_head_dim];
        let engram_history = [pad_compressed; 3];
        let capacity = shared.capacity;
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
            state,
            checkpoints: Checkpoints::default(),
            caches,
            ids,
            exp_pool,
            exp_act,
            readback,
            raw_bg,
            cache_bgs,
            staging: Vec::new(),
            read_temps: Vec::new(),
            host_exec: HostExec::default(),
            logits,
            host_emb,
            engram_rows,
            engram_emb,
            prefill_chunk: prefill_chunk.max(1),
            images: PromptImages::default(),
            mark: None,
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

    pub fn reset(&mut self) {
        self.checkpoints.forget_after(0);
        self.pos = 0;
        self.tokens.clear();
        self.images = PromptImages::default();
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
        let mut images = self.images.clone();
        images.truncate(pos);
        let start = self.wind_back(pos);
        self.images = images;
        for (i, &token) in prefix.iter().enumerate().skip(start) {
            if let Err(error) = self.forward_inner(token, i, false) {
                self.reset();
                return Err(error);
            }
        }
        Ok(())
    }

    /// Keep a copy of the state at this position, so that [`Self::wind_back`] can
    /// return to it.
    pub fn checkpoint(&mut self) {
        let shared = &self.shared;
        let history = self.engram_history;
        self.checkpoints.save(
            &shared.device,
            &shared.queue,
            self.pos,
            &[&*self.state],
            history,
        );
    }

    /// Go back to `pos` or, if its state is gone, to the last checkpoint before
    /// it, or to the start. Returns the position reached.
    pub fn wind_back(&mut self, pos: usize) -> usize {
        if pos >= self.pos {
            return self.pos;
        }
        let shared = &self.shared;
        let restored =
            self.checkpoints
                .restore(&shared.device, &shared.queue, pos, &[&*self.state]);
        let Some((reached, history)) = restored else {
            self.reset();
            return 0;
        };
        self.pos = reached;
        self.tokens.truncate(reached);
        self.images.truncate(pos);
        self.engram_history = history;
        self.shared_topk.clear();
        self.shared_candidates.clear();
        reached
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Make room for `capacity` positions, keeping the current sequence. More
    /// positions than reserved at load time live in host memory.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity == self.capacity || capacity < self.pos {
            return Ok(());
        }
        let shared = Arc::clone(&self.shared);
        let placement = if capacity <= shared.capacity {
            Placement::Vram
        } else {
            Placement::Host
        };
        let caches = Arc::get_mut(&mut self.caches)
            .ok_or_else(|| gpu_err("the attention cache is in use"))?;
        let old = self.capacity;
        // While shrinking, some buffers may already be small.
        self.capacity = old.min(capacity);
        // Bind groups are found by the address of their buffers and keep the
        // replaced ones alive.
        shared.purge_bind_groups(self.runner_id);
        let resize = Resize::begin(&shared.device, &shared.queue);
        caches.resize(&resize, &shared.cfg, capacity, self.pos, placement)?;
        self.capacity = capacity;
        Ok(())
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

    /// Start a prompt whose image tokens take `embeds` for their embeddings and
    /// `router_bias` (`[layer, expert]`) for the choice of their experts.
    pub fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
        embeds: &[(usize, &[f32])],
        router_bias: &[f32],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != 0 || self.pos != 0 {
            return Err(EngineError::Inference(
                "deepseek_v41 images need a prompt that starts at position 0".into(),
            ));
        }
        let cfg = &self.shared.cfg;
        self.images = PromptImages::new(embeds, &[], cfg.n_embd)?.with_router_bias(
            router_bias,
            cfg.n_layer,
            cfg.n_expert,
        )?;
        self.prefill_batch(tokens, start_pos, need_last_logits)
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
        let long = tokens.len() >= prefill::MIN_TOKENS && self.reads_chunks();
        let read = long
            .then(|| self.prefill_long(tokens, need_last_logits))
            .flatten();
        match read {
            Some(result) => result?,
            None => {
                for (index, &token) in tokens.iter().enumerate() {
                    let want = need_last_logits && index + 1 == tokens.len();
                    self.forward_inner(token, start_pos + index, want)?;
                }
            }
        }
        // A cancelled prompt ends early.
        let done = need_last_logits && self.pos == end;
        Ok(done.then(|| self.logits.clone()))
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

    fn stage_experts(&mut self, layer: usize, selected: &[usize]) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let meta = &shared.expert_layers[layer];
        let slot_bytes = shared.slot_bytes as usize;
        let topk = selected.len();
        let need = topk
            .checked_mul(slot_bytes)
            .ok_or_else(|| gpu_err("expert staging size overflow"))?;
        if self.staging.len() < need {
            self.staging.resize(need, 0);
        }
        let gate_bytes = shared.gguf.tensor_bytes(&meta.gate_tensor)?;
        let down_bytes = shared.gguf.tensor_bytes(&meta.down_tensor)?;
        let mut staging = std::mem::take(&mut self.staging);
        let ranked: Vec<(usize, usize)> = selected.iter().copied().enumerate().collect();
        if !ranked.is_empty() {
            if let Some(file) = &shared.expert_file {
                let mut temps = std::mem::take(&mut self.read_temps);
                let max_slice = shared.max_expert_slice_bytes;
                if temps.len() < shared.max_topk * max_slice {
                    temps.resize(shared.max_topk * max_slice, 0);
                }
                struct ReadPtrs(*mut u8, *mut u8);
                // SAFETY: each miss rank has a distinct staging slot and a
                // distinct scratch slice (rank * max_slice) in `read_temps`.
                unsafe impl Send for ReadPtrs {}
                unsafe impl Sync for ReadPtrs {}
                let ptrs = ReadPtrs(staging.as_mut_ptr(), temps.as_mut_ptr());
                let ptr_ref = &ptrs;
                let file_ref = file.as_ref();
                let task = |rank: usize, expert: usize| -> Result<(), EngineError> {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(ptr_ref.0.add(rank * slot_bytes), slot_bytes)
                    };
                    let tmp = unsafe {
                        std::slice::from_raw_parts_mut(ptr_ref.1.add(rank * max_slice), max_slice)
                    };
                    read_expert_slice(dst, tmp, meta, expert, file_ref)
                };
                if ranked.len() > 1 {
                    use rayon::prelude::*;
                    let results: Vec<Result<(), EngineError>> = ranked
                        .par_iter()
                        .map(|&(rank, expert)| task(rank, expert))
                        .collect();
                    for res in results {
                        res?;
                    }
                } else {
                    let (rank, expert) = ranked[0];
                    task(rank, expert)?;
                }
                self.read_temps = temps;
            } else if ranked.len() > 1 {
                struct StagingPtr(*mut u8);
                // SAFETY: every (rank, expert) pair is unique and the staging
                // buffer is sized for max_topk slots, so the disjoint slices
                // created below never overlap.
                unsafe impl Send for StagingPtr {}
                unsafe impl Sync for StagingPtr {}
                let ptr = StagingPtr(staging.as_mut_ptr());
                use rayon::prelude::*;
                let ptr_ref = &ptr;
                let results: Vec<Result<(), EngineError>> = ranked
                    .par_iter()
                    .map(|&(rank, expert)| {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                ptr_ref.0.add(rank * slot_bytes),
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
                let (rank, expert) = ranked[0];
                let dst = &mut staging[rank * slot_bytes..(rank + 1) * slot_bytes];
                pack_expert_slot(dst, meta, expert, gate_bytes, down_bytes)?;
            }
            for &(rank, _) in &ranked {
                let chunk = &staging[rank * slot_bytes..(rank + 1) * slot_bytes];
                shared.queue.write_buffer(
                    self.exp_pool.as_ref(),
                    (rank * slot_bytes) as u64,
                    chunk,
                );
            }
        }
        self.staging = staging;
        Ok(())
    }

    /// Evaluate the routed experts of one layer: VRAM-cached experts on the
    /// GPU, together with the shared expert, and the others on the CPU from the
    /// host tier meanwhile. Returns the weights of the expert outputs.
    fn hybrid_experts(
        &mut self,
        host: &HostExperts,
        bufs: &RunnerGpuBufs,
        layer: usize,
        selected: &[usize],
        weights: &[f32],
        x: &[f32],
    ) -> Result<Vec<f32>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let hidden = shared.cfg.n_embd;
        let experts: Vec<u32> = selected.iter().map(|&expert| expert as u32).collect();
        host.touch(layer, &experts);
        let mut routes = Vec::with_capacity(experts.len());
        // `(shard, slot, weight)`, grouped by shard below.
        let mut cached = Vec::with_capacity(experts.len());
        {
            // Held until the submit: promotions of other runners may reuse the
            // slots afterwards.
            let vram = shared.lock_vram();
            for (&expert, &weight) in experts.iter().zip(weights) {
                let key = (layer * shared.cfg.n_expert) as u32 + expert;
                match vram.locate(key) {
                    Some((shard, slot)) => cached.push((shard, slot, weight)),
                    None => {
                        self.host_exec.computed.push(key);
                        routes.push(RoutedExpert {
                            token: 0,
                            expert,
                            weight,
                        });
                    }
                }
            }
            cached.sort_by_key(|&(shard, ..)| shard);
            let mut batch = Batch::new(&shared, self.runner_id, bufs);
            batch.shared_expert(layer)?;
            if !cached.is_empty() {
                let slots: Vec<u32> = cached.iter().map(|&(_, slot, _)| slot).collect();
                shared.queue.write_buffer(
                    bufs.ids.as_ref(),
                    u64::from(CACHED_ROUTE_WORD_OFF) * 4,
                    bytemuck::cast_slice(&slots),
                );
            }
            let mut rank = 0;
            for group in cached.chunk_by(|a, b| a.0 == b.0) {
                let bindings = Arc::clone(&batch.cache_bgs[group[0].0]);
                let ids_off = CACHED_ROUTE_WORD_OFF + rank as u32;
                batch.raw_experts(layer, &bindings, ids_off, rank, group.len())?;
                rank += group.len();
            }
            batch.submit()?;
        }
        let mut weights: Vec<f32> = cached.iter().map(|&(.., weight)| weight).collect();
        if !routes.is_empty() {
            let exec = &mut self.host_exec;
            exec.out.resize(hidden, 0.0);
            host.evaluate(layer, x, &routes, &mut exec.out, &mut exec.scratch)?;
            // The CPU sum joins the combine as one more unit-weight expert.
            shared.queue.write_buffer(
                bufs.exp_act.as_ref(),
                (u64::from(shared.exp_tmp_off) + (weights.len() * hidden) as u64) * 4,
                bytemuck::cast_slice(&exec.out),
            );
            weights.push(1.0);
        }
        Ok(weights)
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
            state: Arc::clone(&self.state),
            caches: Arc::clone(&self.caches),
            ids: Arc::clone(&self.ids),
            exp_pool: Arc::clone(&self.exp_pool),
            exp_act: Arc::clone(&self.exp_act),
            readback: Arc::clone(&self.readback),
            raw_bg: Arc::clone(&self.raw_bg),
            cache_bgs: Arc::clone(&self.cache_bgs),
        };
        if let Some(host) = &shared.host {
            host.begin_pass();
        }
        self.host_exec.computed.clear();
        let _awake = shared.awake.as_ref().map(GpuKeepAwake::hold);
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

        // Token embedding row dequantized on the host from the container mmap, or
        // the row of an image.
        let image = self.images.row(pos).is_some();
        if let Some(row) = self.images.row(pos) {
            self.host_emb.copy_from_slice(row);
        } else {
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
        }
        shared.queue.write_buffer(
            bufs.scratch.as_ref(),
            sc.xin as u64 * 4,
            bytemuck::cast_slice(&self.host_emb),
        );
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
        let mut pending: Option<PendingExperts> = None;

        for layer in 0..cfg.n_layer {
            let lw = &shared.layers[layer];
            let ratio = cfg.compress_ratios[layer] as usize;
            let is_src = cfg.is_kv_source(layer);
            let is_idx_src = cfg.is_index_source(layer);
            let owns_key = cfg.owns_index_key(layer);
            let engram_idx = cfg.engram_layer_index(layer);
            let mut batch = Batch::new(&shared, runner_id, &bufs);
            if let Some(experts) = pending.take() {
                batch.pending_experts(&experts)?;
            }
            if layer == 0 {
                batch.copy_f32(2, shared.aux_layout.identity_pre, 0, sc.pre_mix, hc as u32)?;
                batch.embed_expand(hidden, hc, sc.xin, sc.stack)?;
            }
            if let Some(li) = engram_idx {
                if let Some(table) = self.engram.as_ref().filter(|_| !image) {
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
                    let keys = bufs.caches.index[layer]
                        .as_ref()
                        .ok_or_else(|| gpu_err("missing index key cache state"))?;
                    batch.store_row(sc.idx_k, keys, (pos + 1) / ratio - 1, id)?;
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
                        batch.scale_f32(sc.idx_weights, ih, w_scale)?;
                        let keys = bufs.caches.index[owner]
                            .as_ref()
                            .ok_or_else(|| gpu_err("missing index key cache state"))?;
                        batch.indexer_scores(
                            n_idx,
                            ih,
                            id,
                            sc.idx_q,
                            keys,
                            sc.idx_weights,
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
                    let rows = bufs.caches.compress[layer]
                        .as_ref()
                        .ok_or_else(|| gpu_err("missing compressed kv cache state"))?;
                    batch.store_row(sc.latent, rows, (pos + 1) / ratio - 1, hd)?;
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
                for &idx in &self.shared_topk {
                    if idx < 0 {
                        continue;
                    }
                    let iu = idx as usize;
                    if iu < window {
                        continue;
                    }
                    let t = iu - window;
                    if t < count {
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
            let compressed = src_for_layer
                .filter(|_| ratio > 0)
                .and_then(|src| bufs.caches.compress[src].as_ref())
                .unwrap_or(&shared.dummy);
            let window_base = st.window_base + ((layer * window * hd) as u32);
            batch.sparse_attn(
                cfg.n_head,
                hd,
                refs.len(),
                sc.q,
                sc.attn_out,
                window_base,
                compressed,
                lw.sinks,
                (hd as f32).sqrt().recip(),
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
            if shared.host.is_some() {
                batch.copy_to_readback(sc.xin, n_expert as u32, hidden as u32);
            }
            batch.submit()?;
            let inputs = if shared.host.is_some() { hidden } else { 0 };
            let routed = self.read_f32(&bufs.readback, n_expert + inputs)?;
            let (router, x) = routed.split_at(n_expert);
            let mut scores = vec![0.0f32; n_expert];
            sqrt_softplus_scores(router, &mut scores);
            let (values, bias_start) = if image {
                (self.images.router_bias(), layer * n_expert)
            } else {
                (&shared.aux_layout.values[..], lw.router_bias as usize)
            };
            let bias = values
                .get(bias_start..bias_start + n_expert)
                .ok_or_else(|| gpu_err("router bias slice out of range"))?;
            let selected = select_experts(&scores, bias, cfg.n_expert_used);
            let weights = route_weights(&scores, &selected, cfg.routed_scale);
            let (weights, staged) = if let Some(host) = &shared.host {
                let weights = self.hybrid_experts(host, &bufs, layer, &selected, &weights, x)?;
                (weights, false)
            } else {
                self.stage_experts(layer, &selected)?;
                (weights, true)
            };
            pending = Some(PendingExperts {
                layer,
                weights,
                staged,
            });
        }

        let mut batch = Batch::new(&shared, runner_id, &bufs);
        if let Some(experts) = pending.take() {
            batch.pending_experts(&experts)?;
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
        if let Some(host) = &shared.host {
            host.promote(
                &self.host_exec.computed,
                &mut CachedExperts {
                    shared: &shared,
                    cache: &mut shared.lock_vram(),
                },
            )?;
        }
        if !cfg.engram_layers.is_empty() && max_ngram > 1 {
            let hist = self.engram_history;
            self.engram_history = if image {
                // No n-gram reaches over an image.
                [self.pad_compressed; 3]
            } else {
                [c_new, hist[0], hist[1]]
            };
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

    pub(super) fn small_config() -> DeepSeekV41Config {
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
            state: Arc::clone(&r.state),
            caches: Arc::clone(&r.caches),
            ids: Arc::clone(&r.ids),
            exp_pool: Arc::clone(&r.exp_pool),
            exp_act: Arc::clone(&r.exp_act),
            readback: Arc::clone(&r.readback),
            raw_bg: Arc::clone(&r.raw_bg),
            cache_bgs: Arc::clone(&r.cache_bgs),
        }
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
                container_path: None,
                low_memory: false,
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
                container_path: None,
                low_memory: false,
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
        let key_words = n_idx * id;
        let scratch_buf =
            storage_buffer(device, "test-indexer-scratch", (scratch_words * 4) as u64);
        let key_buf = storage_buffer(device, "test-indexer-keys", (key_words * 4) as u64);
        let dummy_buf = storage_buffer(device, "test-indexer-dummy", 16);
        let mut scratch_init = vec![0.0f32; scratch_words];
        for v in &mut scratch_init[q_off..q_off + ih * id] {
            *v = 1.0;
        }
        for v in &mut scratch_init[w_off..w_off + ih] {
            *v = 2.0;
        }
        write_f32(&shared, &scratch_buf, 0, &scratch_init);
        let key_init = vec![1.0f32; key_words];
        write_f32(&shared, &key_buf, 0, &key_init);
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
        p[4] = w_off as u32;
        p[5] = out_off as u32;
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
                    resource: key_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scratch_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dummy_buf.as_entire_binding(),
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
    fn gpu_quantized_fixture_matches_cpu_with_and_without_host_tier() {
        if !gpu_available() {
            eprintln!("skipping gpu_quantized_fixture_matches_cpu_with_and_without_host_tier: no GPU adapter");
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
                container_path: None,
                low_memory: false,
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
                container_path: None,
                low_memory: false,
            },
        )
        .expect("gpu shared quant nocache");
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
        // Relative to the largest logit: the fixture's reach ~364, where one
        // f32 step is 3e-5, and the two backends differ by 1 to 4 steps.
        let relative =
            |diff: f32, logits: &[f32]| diff / logits.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let mut max_diff = 0.0f32;
        for (i, &tok) in prompt.iter().enumerate() {
            let lc = cpu.forward_token(tok, i).unwrap().to_vec();
            let lg = gpu.forward_token(tok, i).unwrap().to_vec();
            let lgn = gpu_nc.forward_token(tok, i).unwrap().to_vec();
            // The tier evaluates experts on the CPU until they are promoted to
            // VRAM: equal to streaming up to rounding.
            let tier_diff = lg
                .iter()
                .zip(lgn.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(tier_diff < 1e-4, "host tier diff {tier_diff} at {i}");
            let diff = lc
                .iter()
                .zip(lg.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_diff = max_diff.max(relative(diff, &lc));
            assert!(lc.iter().all(|v| v.is_finite()) && lg.iter().all(|v| v.is_finite()));
            assert_eq!(argmax(&lc), argmax(&lg), "quant argmax mismatch at {i}");
        }
        assert!(
            max_diff < 1e-6,
            "quant max relative logit diff {max_diff} (measured 2.6e-7)"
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
            max_diff = max_diff.max(relative(diff, &lc));
            assert_eq!(
                argmax(&lc),
                argmax(&lg),
                "quant decode argmax mismatch {step}"
            );
            tok = argmax(cpu.logits());
        }
        assert!(
            max_diff < 1e-6,
            "quant decode max relative logit diff {max_diff} (measured 3.4e-7)"
        );
        // Experts were served from RAM and the used ones promoted to VRAM.
        let stats = shared.host_stats().unwrap();
        assert!(stats.hits > 0, "host tier had no hits: {stats:?}");
        assert!(shared.summary().vram_expert_cache_slots > 0);
        assert!(!shared.lock_vram().map.is_empty(), "nothing was promoted");
        assert!(shared_nocache.host_stats().is_none());
        assert_eq!(shared_nocache.summary().vram_expert_cache_slots, 0);
        // Rewind replay parity.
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
        let diff = relative(diff, &lc);
        assert!(diff < 1e-5, "quant rewind relative diff {diff}");
    }

    /// Another turn of a conversation continues from the last checkpoint that it
    /// shares with the previous one.
    #[test]
    fn gpu_checkpoints_continue_like_a_fresh_runner() {
        if !gpu_available() {
            eprintln!("skipping gpu_checkpoints_continue_like_a_fresh_runner: no GPU adapter");
            return;
        }
        let gguf = Arc::new(tiny_gguf());
        let cfg = small_config();
        let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
        let runner = |capacity| {
            // Experts always run on the GPU, so not a bit may change.
            let options = DeepSeekV41GpuOptions {
                host_expert_cache_mib: Some(0),
                ..DeepSeekV41GpuOptions::default()
            };
            DeepSeekV41GpuShared::new(Arc::clone(&gguf), cfg.clone(), capacity, 1, options)
                .unwrap()
                .create_runner(Some(Arc::clone(&table)), 4)
                .unwrap()
        };
        let vocab = cfg.n_vocab as u32;
        let mut text: Vec<u32> = (0..40).map(|i| (i * 23 + 5) % vocab).collect();
        let mut fresh = runner(44);
        let mut runner = runner(24);
        for pos in 0..40 {
            if [10, 20, 30].contains(&pos) {
                runner.checkpoint();
            }
            if pos == 24 {
                // The checkpoints survive the move to larger buffers.
                runner.resize(44).unwrap();
            }
            runner.forward_token(text[pos], pos).unwrap();
        }
        for (pos, reached) in [(35, 30), (29, 20), (12, 10), (9, 0)] {
            assert_eq!(runner.wind_back(pos), reached);
            assert_eq!(runner.position(), reached);
            for token in &mut text[reached..] {
                *token = (*token + 1) % vocab;
            }
            fresh.reset();
            for (pos, &token) in text.iter().enumerate() {
                let want = fresh.forward_token(token, pos).unwrap();
                if pos >= reached {
                    let got = runner.forward_token(token, pos).unwrap();
                    assert_eq!(got, want, "from {reached}, position {pos}");
                }
            }
        }
    }

    /// A context that grows with the sequence gives the logits of a roomy one and
    /// gives its memory back.
    #[test]
    fn context_grows_with_the_sequence() {
        const LENGTH: usize = 40;
        let gguf = Arc::new(tiny_gguf());
        let cfg = small_config();
        let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
        let text: Vec<u32> = (0..LENGTH)
            .map(|i| ((i * 23 + 5) % cfg.n_vocab) as u32)
            .collect();
        macro_rules! check {
            ($name:literal, $new:expr) => {
                let mut reference = $new(48);
                let mut runner = $new(4);
                let small = runner.kv_bytes();
                // The second round starts over in the buffers of the first.
                for round in 0..2 {
                    reference.reset();
                    for (start, end, capacity) in [(0, 3, 4), (3, 4, 7), (4, 19, 19), (19, 40, 45)]
                    {
                        runner.resize(capacity).unwrap();
                        assert_eq!((runner.capacity(), runner.position()), (capacity, start));
                        for pos in start..end {
                            let want = reference.forward_token(text[pos], pos).unwrap();
                            let got = runner.forward_token(text[pos], pos).unwrap();
                            assert_eq!(got, want, "{} round {round} pos {pos}", $name);
                        }
                        // Smaller than the sequence is not possible.
                        runner.resize(end - 1).unwrap();
                        assert_eq!(runner.capacity(), capacity);
                    }
                    assert!(runner.kv_bytes() > small);
                    runner.reset();
                    runner.resize(4).unwrap();
                    assert_eq!(runner.kv_bytes(), small);
                }
            };
        }
        check!("cpu", |capacity| DeepSeekV41Runner::new(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            Some(Arc::clone(&table)),
            4
        )
        .unwrap());
        if !gpu_available() {
            eprintln!("skipping the GPU part of context_grows_with_the_sequence: no GPU adapter");
            return;
        }
        check!("gpu", |capacity| {
            // Experts always run on the GPU, so not a bit may change.
            let options = DeepSeekV41GpuOptions {
                host_expert_cache_mib: Some(0),
                ..DeepSeekV41GpuOptions::default()
            };
            DeepSeekV41GpuShared::new(Arc::clone(&gguf), cfg.clone(), capacity, 1, options)
                .unwrap()
                .create_runner(Some(Arc::clone(&table)), 4)
                .unwrap()
        });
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
                container_path: None,
                low_memory: false,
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
            container_path: None,
            low_memory: false,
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
        let shared0 =
            DeepSeekV41GpuShared::new(Arc::clone(&gguf), cfg.clone(), 16, 1, opts(None, Some(0)))
                .expect("zero host cache");
        let summary0 = shared0.summary().clone();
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
            opts(Some(below_mib), Some(0)),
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
            opts(Some(exact_mib), Some(0)),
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
        // Which limit is met first depends on the GPU.
        assert!(
            err.contains("buffer") || err.contains("VRAM budget"),
            "{err}"
        );
        let err = match DeepSeekV41GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            1,
            opts(None, Some(MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB + 1)),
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
    fn gpu_image_rows_match_the_cpu_runner() {
        if !gpu_available() {
            eprintln!("skipping gpu_image_rows_match_the_cpu_runner: no GPU adapter");
            return;
        }
        let gguf = Arc::new(tiny_gguf());
        let cfg = small_config();
        let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
        let options = DeepSeekV41GpuOptions {
            host_expert_cache_mib: Some(0),
            ..DeepSeekV41GpuOptions::default()
        };
        let shared =
            DeepSeekV41GpuShared::new(Arc::clone(&gguf), cfg.clone(), 16, 1, options).unwrap();
        let mut gpu = shared.create_runner(Some(Arc::clone(&table)), 4).unwrap();
        let mut cpu = DeepSeekV41Runner::new(gguf, cfg.clone(), 16, Some(table), 4).unwrap();
        let rows: Vec<Vec<f32>> = (0..2)
            .map(|r| {
                (0..cfg.n_embd)
                    .map(|i| ((i * 7 + r * 3) as f32).sin() * 0.3)
                    .collect()
            })
            .collect();
        let rows = [(2, &rows[0][..]), (3, &rows[1][..])];
        let near = |a: &[f32], b: &[f32]| {
            let off = a.iter().zip(b).map(|(a, b)| (a - b).abs());
            off.fold(0.0f32, f32::max) < 1e-4
        };
        let prompt = [3u32, 7, 11, 11, 5, 9];
        let mut seen: Vec<Vec<f32>> = Vec::new();
        for favored in 0..2 {
            let bias: Vec<f32> = (0..cfg.n_layer * cfg.n_expert)
                .map(|i| if i % 2 == favored { 1e3 } else { 0.0 })
                .collect();
            cpu.reset();
            gpu.reset();
            let want = cpu.prefill_with_images(&prompt, 0, true, &rows, &bias);
            let want = want.unwrap().unwrap();
            let got = gpu.prefill_with_images(&prompt, 0, true, &rows, &bias);
            assert!(near(&got.unwrap().unwrap(), &want), "bias {favored}");
            gpu.rewind(4).unwrap();
            assert_eq!(gpu.engram_history, [gpu.pad_compressed; 3]);
            gpu.prefill_batch(&prompt[4..5], 4, false).unwrap();
            assert!(near(gpu.forward_token(prompt[5], 5).unwrap(), &want));
            assert!(seen.iter().all(|other| !near(other, &want)));
            seen.push(want);
        }
        // The rows are gone after a reset.
        gpu.reset();
        cpu.reset();
        let want = cpu.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        let got = gpu.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        assert!(near(&got, &want));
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
                container_path: None,
                low_memory: false,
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
        // Per-slot state accounting is for the queried capacity, not for the
        // configured one.
        let st16 = StateLayout::new(&cfg).unwrap();
        let sc16 = ScratchLayout::new(&cfg, 16).unwrap();
        let exp_act_words = cfg
            .n_expert_used
            .min(cfg.n_expert)
            .saturating_mul(cfg.moe_inter.saturating_add(cfg.n_embd));
        let rb16 = readback_words(&cfg, 16);
        let expected16 = buffer_size((st16.total_words as u64) * 4)
            + caches_bytes(&cfg, 16)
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
