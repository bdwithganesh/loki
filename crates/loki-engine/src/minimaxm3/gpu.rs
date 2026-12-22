//! wgpu/WGSL GPU/hybrid execution for MiniMax-M3.1-Flash (`minimaxm31_sakura`).
//!
//! Coverage (honest GPU/hybrid split, see `docs/MINIMAX_M3_GPU.md`):
//! - On the GPU: token embedding raw lookup, RMSNorm, dense raw-Q3_K/Q4_K/
//!   Q5_K/Q6_K/F32 GEMVs, partial NeoX RoPE, f16 K/V + f32 indexer-key state
//!   writes, MSA indexer block scoring + top-k block selection + forced local
//!   block + sparse GQA attention, SwiGLU-OAI, F32 router GEMV + GPU router
//!   selection (sigmoid + bias top-k, unbiased normalized weights), rank-batched
//!   raw Q3_K/Q4_K/Q5_K/Q6_K/F32 routed-expert gate/up + down GEMVs, shared
//!   expert, weighted combine and output norm + untied Q6_K head.
//! - On the CPU (host orchestrated): compact top-k router id/weight readback
//!   (2*top_k words per MoE layer) that drives expert staging, host-RAM expert
//!   LRU lookup and GGUF mmap reads, VRAM expert-cache LRU metadata, and the
//!   200,064-way logits readback for sampling.
//! - Memory tiers: VRAM holds the dense matrices of the GPU prefix (all 60
//!   layers + embedding + head by default), per-slot f16 K/V + f32 indexer
//!   state and a bounded routed-expert LRU cache; host RAM holds a bounded
//!   raw-expert LRU cache (default `min(32 GiB, physical RAM / 3)`); cold
//!   expert misses read the sharded GGUF mmap directly (NVMe/OS page cache).
//! - Layer-prefix hybrid: `--gpu-layers N` (1..=n_layer) executes layers
//!   `0..N` on the GPU and hands the residual stream to the CPU tail (existing
//!   CPU layer math) for layers `N..n_layer` plus the output head.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use loki_gguf::{GgmlType, GgufFile};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::config::{KvCacheType, MoeFastPath};
use crate::gpu::create_gpu_device;
use crate::host_cache::{host_budget_bytes_from_mib, try_alloc_packed, HostCache, HostCacheStats};
use crate::minimaxm3::config::{MinimaxM3Config, MAX_EXPERT_CACHE_MIB};
use crate::minimaxm3::ops::rope_inv_freq;
use crate::minimaxm3::runner::{MinimaxM3Model, MinimaxM3TailRunner};
use crate::minimaxm3::MinimaxM3GpuSummary;
use crate::planner::{budget_bytes_from_mib, MIB, VRAM_HEADROOM_PERCENT};
use crate::EngineError;

/// Default VRAM budget (MiB) when `--vram-budget-mib` is not given.
pub const DEFAULT_MINIMAX_M3_VRAM_BUDGET_MIB: u64 = 12_288;
/// Automatic host-RAM expert cache cap (32 GiB); effective default is
/// `min(this, physical RAM / 3)`.
pub const DEFAULT_HOST_EXPERT_CACHE_MIB: u64 = 32_768;
/// Host-cache fallback when physical RAM cannot be queried.
pub const FALLBACK_HOST_EXPERT_CACHE_MIB: u64 = 8_192;
/// Expert-cache shard target (bytes), matching the other wgpu runners.
const CHUNK_TARGET_BYTES: u64 = 256 * 1024 * 1024;
/// Uniform slots reserved per batch (each slot is `uniform_stride` bytes).
const BATCH_UNIFORM_SLOTS: usize = 192;
/// Uniform arena bytes per model (wrapped after a device wait).
const UNIFORM_ARENA_BYTES: u64 = 32 * 1024 * 1024;
/// Process-unique GPU runner ids for bind-group cache keys.
static NEXT_RUNNER_ID: AtomicU64 = AtomicU64::new(1);
/// Params word count (32 words = 128 bytes; struct adds no padding).
const PARAMS_WORDS: usize = 32;

fn gpu_err(msg: impl Into<String>) -> EngineError {
    EngineError::Inference(format!("minimaxm3 gpu: {}", msg.into()))
}

fn align4_u64(n: u64) -> u64 {
    (n + 3) & !3
}

fn align4_usize(n: usize) -> usize {
    (n + 3) & !3
}

/// True when at least one non-CPU wgpu adapter matches `LOKI_GPU_ADAPTER`.
pub fn gpu_available() -> bool {
    let needle = std::env::var("LOKI_GPU_ADAPTER")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    crate::gpu::list_adapters()
        .iter()
        .any(|a| needle.is_empty() || a.name.to_ascii_lowercase().contains(&needle))
}

fn physical_memory_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: `status` is a properly initialized, correctly sized
        // MEMORYSTATUSEX buffer owned for the duration of the call.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 && status.ull_total_phys > 0 {
            return Some(status.ull_total_phys);
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return kb.checked_mul(1024);
            }
        }
        None
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Default host expert-cache budget in MiB: `min(32 GiB, physical RAM / 3)`
/// with an 8 GiB fallback when physical RAM cannot be queried.
pub fn default_host_expert_cache_mib() -> u64 {
    match physical_memory_bytes() {
        Some(bytes) if bytes > 0 => ((bytes / 3) / MIB).clamp(1, DEFAULT_HOST_EXPERT_CACHE_MIB),
        _ => FALLBACK_HOST_EXPERT_CACHE_MIB,
    }
}

/// Optional tuning knobs for the GPU/hybrid runner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinimaxM3GpuOptions {
    pub vram_budget_mib: Option<u64>,
    /// VRAM routed-expert LRU budget in MiB (`None` auto-fills leftover VRAM,
    /// `Some(0)` disables the VRAM cache and streams every expert).
    pub expert_cache_mib: Option<u64>,
    /// Host-RAM routed-expert LRU budget in MiB (`None` uses
    /// `min(32 GiB, physical RAM / 3)`; `Some(0)` disables the host heap tier).
    pub host_expert_cache_mib: Option<u64>,
    /// `Auto` enables parallel host staging; `Off` serializes staging. Both
    /// produce identical tokens.
    pub fast_path: MoeFastPath,
    /// Test/tuning cap on VRAM expert-cache slots.
    pub max_cache_slots: Option<u32>,
    /// Test/tuning cap on slots per cache shard.
    pub shard_slot_limit: Option<u32>,
}

impl Default for MinimaxM3GpuOptions {
    fn default() -> Self {
        Self {
            vram_budget_mib: None,
            expert_cache_mib: None,
            host_expert_cache_mib: None,
            fast_path: MoeFastPath::Auto,
            max_cache_slots: None,
            shard_slot_limit: None,
        }
    }
}

/// Static GPU/hybrid layout summary reported in `ModelInfo.minimaxm3.gpu`.
// The summary type lives in `minimaxm3::mod` so it is available without the
// `gpu` feature; it is re-exported above.

/// Runtime counter snapshot for the GPU/hybrid expert tiers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinimaxM3GpuStats {
    pub vram_hits: u64,
    pub vram_misses: u64,
    pub vram_evictions: u64,
    pub vram_uploads: u64,
    pub vram_uploaded_bytes: u64,
    pub host: HostCacheStats,
}

// ---------------------------------------------------------------------------
// Uniform parameter block (must match `Params` in minimax3_gpu.wgsl)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    rows: u32,
    cols: u32,
    pos: u32,
    layer: u32,
    n_a: u32,
    n_b: u32,
    n_c: u32,
    n_d: u32,
    off_a: u32,
    off_b: u32,
    off_c: u32,
    off_d: u32,
    off_e: u32,
    off_f: u32,
    off_g: u32,
    off_h: u32,
    f_a: f32,
    f_b: f32,
    f_c: f32,
    f_d: f32,
    k_a: u32,
    k_b: u32,
    k_c: u32,
    k_d: u32,
    k_e: u32,
    k_f: u32,
    k_g: u32,
    k_h: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

impl Params {
    fn zero() -> Self {
        Self::zeroed()
    }
}

const _: () = assert!(std::mem::size_of::<Params>() == PARAMS_WORDS * 4);

// ---------------------------------------------------------------------------
// Raw tensor kinds and geometry validation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuKind {
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    F32,
}

impl GpuKind {
    fn from_type(ty: GgmlType, name: &str) -> Result<Self, EngineError> {
        match ty {
            GgmlType::Q3_K => Ok(GpuKind::Q3K),
            GgmlType::Q4_K => Ok(GpuKind::Q4K),
            GgmlType::Q5_K => Ok(GpuKind::Q5K),
            GgmlType::Q6_K => Ok(GpuKind::Q6K),
            GgmlType::F32 => Ok(GpuKind::F32),
            other => Err(EngineError::UnsupportedFeature(format!(
                "minimaxm3 gpu: tensor '{name}' uses {other:?}; the GPU kernels support raw Q3_K/Q4_K/Q5_K/Q6_K and F32"
            ))),
        }
    }

    fn block_bytes(self) -> usize {
        match self {
            GpuKind::Q3K => 110,
            GpuKind::Q4K => 144,
            GpuKind::Q5K => 176,
            GpuKind::Q6K => 210,
            GpuKind::F32 => 0,
        }
    }

    fn row_bytes(self, cols: usize, name: &str) -> Result<usize, EngineError> {
        match self {
            GpuKind::F32 => cols.checked_mul(4).ok_or_else(|| {
                EngineError::Inference(format!("minimaxm3 gpu: row bytes overflow for '{name}'"))
            }),
            other => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(EngineError::UnsupportedFeature(format!(
                        "minimaxm3 gpu: tensor '{name}' has {cols} columns; {other:?} rows must be a multiple of 256 values"
                    )));
                }
                Ok(cols / 256 * other.block_bytes())
            }
        }
    }

    fn gemv_entry(self) -> &'static str {
        match self {
            GpuKind::Q3K => "gemv_q3k",
            GpuKind::Q4K => "gemv_q4k",
            GpuKind::Q5K => "gemv_q5k",
            GpuKind::Q6K => "gemv_q6k",
            GpuKind::F32 => "gemv_f32",
        }
    }

    fn embed_entry(self) -> &'static str {
        match self {
            GpuKind::Q3K => "embed_q3k",
            GpuKind::Q4K => "embed_q4k",
            GpuKind::Q5K => "embed_q5k",
            GpuKind::Q6K => "embed_q6k",
            GpuKind::F32 => "embed_f32",
        }
    }

    fn expert_gate_up_entry(self) -> &'static str {
        match self {
            GpuKind::Q3K => "experts_gate_up_q3k",
            GpuKind::Q4K => "experts_gate_up_q4k",
            GpuKind::Q5K => "experts_gate_up_q5k",
            GpuKind::Q6K => "experts_gate_up_q6k",
            GpuKind::F32 => "experts_gate_up_f32",
        }
    }

    fn expert_down_entry(self) -> &'static str {
        match self {
            GpuKind::Q3K => "experts_down_q3k",
            GpuKind::Q4K => "experts_down_q4k",
            GpuKind::Q5K => "experts_down_q5k",
            GpuKind::Q6K => "experts_down_q6k",
            GpuKind::F32 => "experts_down_f32",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct MatInfo {
    off: u32,
    rows: usize,
    cols: usize,
    kind: GpuKind,
}

#[derive(Debug, Clone, Copy)]
struct ExpertTensorInfo {
    kind: GpuKind,
    per_expert_bytes: usize,
    total_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
struct ExpertLayout {
    gate: ExpertTensorInfo,
    up: ExpertTensorInfo,
    down: ExpertTensorInfo,
    gate_off: u32,
    up_off: u32,
    down_off: u32,
    layer_slot_bytes: usize,
}

#[derive(Debug, Clone)]
struct DenseMlp {
    gate: MatInfo,
    up: MatInfo,
    down: MatInfo,
}

#[derive(Debug, Clone)]
struct MoeW {
    router: MatInfo,
    shexp_gate: MatInfo,
    shexp_up: MatInfo,
    shexp_down: MatInfo,
    experts: ExpertLayout,
}

#[derive(Debug, Clone, Copy)]
struct LayerAux {
    attn_norm: u32,
    ffn_norm: u32,
    q_norm: u32,
    k_norm: u32,
    idx_q_norm: u32,
    idx_k_norm: u32,
    router_bias: Option<u32>,
}

#[derive(Debug)]
struct LayerW {
    buf: wgpu::Buffer,
    attn_q: MatInfo,
    attn_k: MatInfo,
    attn_v: MatInfo,
    attn_out: MatInfo,
    idx_q: MatInfo,
    idx_k: MatInfo,
    dense: Option<DenseMlp>,
    moe: Option<MoeW>,
    aux: LayerAux,
}

struct HeadW {
    buf: wgpu::Buffer,
    mat: MatInfo,
}

fn read_vec_f32(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>, EngineError> {
    let values = gguf.tensor_f32(name)?;
    if values.len() != expected {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

/// Byte size of one layer's dense (non-routed-expert) matrix tensors, each
/// padded to 4-byte alignment exactly as the upload builder lays them out.
fn layer_matrix_names(cfg: &MinimaxM3Config, layer: usize) -> Vec<String> {
    let p = |s: &str| format!("blk.{layer}.{s}");
    let mut names = vec![
        p("attn_q.weight"),
        p("attn_k.weight"),
        p("attn_v.weight"),
        p("attn_output.weight"),
        p("indexer.q_proj.weight"),
        p("indexer.k_proj.weight"),
    ];
    if cfg.is_dense_layer(layer) {
        names.push(p("ffn_gate.weight"));
        names.push(p("ffn_up.weight"));
        names.push(p("ffn_down.weight"));
    } else {
        names.push(p("ffn_gate_inp.weight"));
        names.push(p("ffn_gate_shexp.weight"));
        names.push(p("ffn_up_shexp.weight"));
        names.push(p("ffn_down_shexp.weight"));
    }
    names
}

fn layer_matrix_bytes(
    gguf: &GgufFile,
    cfg: &MinimaxM3Config,
    layer: usize,
) -> Result<u64, EngineError> {
    let mut total = 0u64;
    for name in layer_matrix_names(cfg, layer) {
        let info = gguf
            .tensor(&name)
            .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
        let kind = GpuKind::from_type(info.ty, &name)?;
        let cols = info.ne(0) as usize;
        let _ = kind.row_bytes(cols, &name)?;
        total = total
            .checked_add(align4_u64(info.byte_len))
            .ok_or_else(|| gpu_err("layer weight bytes overflow"))?;
    }
    Ok(total)
}

/// Number of aux f32 words for one layer (norms + router selection bias).
fn layer_aux_floats(cfg: &MinimaxM3Config, layer: usize) -> usize {
    let mut n = 2 * cfg.n_embd + 4 * cfg.head_dim;
    // Indexer norms use the indexer head dim; q_norm/k_norm use head_dim.
    n -= 2 * cfg.head_dim;
    n += 2 * cfg.indexer_head_dim;
    if !cfg.is_dense_layer(layer) {
        n += cfg.n_expert;
    }
    n
}

fn aux_total_floats(cfg: &MinimaxM3Config, gpu_layers: usize, full: bool) -> u64 {
    let mut total = 0u64;
    for layer in 0..gpu_layers.min(cfg.n_layer) {
        total += layer_aux_floats(cfg, layer) as u64;
    }
    // inv_freq (rope_dim / 2)
    total += (cfg.rope_dim / 2) as u64;
    if full {
        total += cfg.n_embd as u64;
    }
    total
}

/// Per-layer single-slot state bytes: K f16 + V f16 + indexer key f32.
fn state_layer_bytes(cfg: &MinimaxM3Config, capacity: usize) -> Result<usize, EngineError> {
    let kv = capacity
        .checked_mul(cfg.kv_dim())
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| gpu_err("state size overflow"))?;
    let idx = capacity
        .checked_mul(cfg.indexer_head_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| gpu_err("state size overflow"))?;
    kv.checked_mul(2)
        .and_then(|v| v.checked_add(idx))
        .ok_or_else(|| gpu_err("state size overflow"))
}

fn kv_region_bytes(cfg: &MinimaxM3Config, capacity: usize) -> Result<usize, EngineError> {
    capacity
        .checked_mul(cfg.kv_dim())
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| gpu_err("KV state size overflow"))
}

/// Scratch buffer layout (word offsets into one runner scratch buffer).
#[derive(Debug, Clone, Copy)]
struct ScratchLayout {
    x: u32,
    hn: u32,
    q_raw: u32,
    q_norm: u32,
    k_raw: u32,
    k_norm: u32,
    v_raw: u32,
    iq_raw: u32,
    iq: u32,
    ik_raw: u32,
    ik: u32,
    attn_out: u32,
    ao: u32,
    h2: u32,
    gate: u32,
    up: u32,
    proj_out: u32,
    router: u32,
    route_ids: u32,
    route_weights: u32,
    route_probs: u32,
    route_scores: u32,
    shared_out: u32,
    moe_act: u32,
    moe_tmp: u32,
    block_scores: u32,
    sel: u32,
    sel_scratch: u32,
    attn_scores: u32,
    normed: u32,
    logits: u32,
    total_words: u64,
    max_blocks: usize,
    max_att: usize,
}

impl ScratchLayout {
    fn byte(&self, word: u32) -> u32 {
        word.saturating_mul(4)
    }
}

fn build_scratch_layout(
    cfg: &MinimaxM3Config,
    capacity: usize,
) -> Result<ScratchLayout, EngineError> {
    let hidden = cfg.n_embd;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let idx_q_dim = cfg.indexer_q_dim();
    let idim = cfg.indexer_head_dim;
    let ff_max = cfg.n_ff.max(cfg.n_ff_expert);
    let topk = cfg.n_expert_used.max(1);
    let idx_topk = cfg.indexer_top_k.max(1);
    let max_blocks = capacity.div_ceil(cfg.indexer_block_size).max(1);
    let max_att = idx_topk.saturating_mul(cfg.indexer_block_size);
    let mut cur = 0u64;
    let mut push = |words: u64| -> Result<u32, EngineError> {
        let off = u32::try_from(cur).map_err(|_| gpu_err("scratch layout exceeds u32 words"))?;
        cur = cur
            .checked_add(words)
            .ok_or_else(|| gpu_err("scratch layout overflow"))?;
        Ok(off)
    };
    let words = |n: usize| n as u64;
    let x = push(words(hidden))?;
    let hn = push(words(hidden))?;
    let q_raw = push(words(q_dim))?;
    let q_norm = push(words(q_dim))?;
    let k_raw = push(words(kv_dim))?;
    let k_norm = push(words(kv_dim))?;
    let v_raw = push(words(kv_dim))?;
    let iq_raw = push(words(idx_q_dim))?;
    let iq = push(words(idx_q_dim))?;
    let ik_raw = push(words(idim))?;
    let ik = push(words(idim))?;
    let attn_out = push(words(q_dim))?;
    let ao = push(words(hidden))?;
    let h2 = push(words(hidden))?;
    let gate = push(words(ff_max))?;
    let up = push(words(ff_max))?;
    let proj_out = push(words(hidden))?;
    let router = push(words(cfg.n_expert))?;
    let route_ids = push(words(topk))?;
    let route_weights = push(words(topk))?;
    let route_probs = push(words(topk))?;
    let route_scores = push(words(topk))?;
    let shared_out = push(words(hidden))?;
    let moe_act = push(words(topk.saturating_mul(cfg.n_ff_expert)))?;
    let moe_tmp = push(words(topk.saturating_mul(hidden)))?;
    let block_scores = push(words(cfg.indexer_heads.saturating_mul(max_blocks)))?;
    let sel = push(words(
        cfg.indexer_heads
            .saturating_add(cfg.indexer_heads.saturating_mul(idx_topk)),
    ))?;
    let sel_scratch = push(words(cfg.indexer_heads.saturating_mul(idx_topk)))?;
    let attn_scores = push(words(cfg.n_head.saturating_mul(max_att)))?;
    let normed = push(words(hidden))?;
    let logits = push(words(cfg.n_vocab))?;
    // Pad to a 4-word multiple; +1 word tail so unaligned raw reads at the
    // very end of scratch never touch out-of-range storage.
    let total_words = cur
        .checked_add(4)
        .ok_or_else(|| gpu_err("scratch layout overflow"))?;
    Ok(ScratchLayout {
        x,
        hn,
        q_raw,
        q_norm,
        k_raw,
        k_norm,
        v_raw,
        iq_raw,
        iq,
        ik_raw,
        ik,
        attn_out,
        ao,
        h2,
        gate,
        up,
        proj_out,
        router,
        route_ids,
        route_weights,
        route_probs,
        route_scores,
        shared_out,
        moe_act,
        moe_tmp,
        block_scores,
        sel,
        sel_scratch,
        attn_scores,
        normed,
        logits,
        total_words,
        max_blocks,
        max_att,
    })
}

/// Validate the GPU-supported subset of the architecture and tensor layout.
pub fn validate_minimaxm3_gpu_geometry(
    gguf: &GgufFile,
    cfg: &MinimaxM3Config,
) -> Result<(), EngineError> {
    if cfg.n_layer == 0 || cfg.n_embd == 0 || cfg.n_vocab == 0 {
        return Err(gpu_err("zero model dimension"));
    }
    if cfg.head_dim % 2 != 0 || cfg.indexer_head_dim % 2 != 0 {
        return Err(EngineError::UnsupportedFeature(
            "minimaxm3 gpu: head_dim and indexer_head_dim must be even for f16 K/V packing".into(),
        ));
    }
    if cfg.rope_dim == 0 || cfg.rope_dim % 2 != 0 {
        return Err(EngineError::UnsupportedFeature(
            "minimaxm3 gpu: rope_dim must be a positive even value".into(),
        ));
    }
    if cfg.indexer_top_k == 0 || cfg.indexer_block_size == 0 {
        return Err(gpu_err("indexer top_k/block_size must be positive"));
    }
    // Validate every tensor the GPU may execute (all layers are validated so
    // prefix planning and auto layers report unsupported types consistently).
    for layer in 0..cfg.n_layer {
        for name in layer_matrix_names(cfg, layer) {
            let info = gguf
                .tensor(&name)
                .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
            let kind = GpuKind::from_type(info.ty, &name)?;
            let cols = info.ne(0) as usize;
            let rows = info.ne(1) as usize;
            let rb = kind.row_bytes(cols, &name)?;
            let expected = rows
                .checked_mul(rb)
                .ok_or_else(|| gpu_err(format!("tensor '{name}' byte size overflow")))?;
            if info.byte_len as usize != expected {
                return Err(EngineError::Inference(format!(
                    "minimaxm3 gpu: tensor '{name}' has {} bytes, expected {expected} for {rows}x{cols}",
                    info.byte_len
                )));
            }
        }
    }
    for name in ["token_embd.weight", "output.weight"] {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let kind = GpuKind::from_type(info.ty, name)?;
        let cols = info.ne(0) as usize;
        let rows = info.ne(1) as usize;
        let rb = kind.row_bytes(cols, name)?;
        let expected = rows
            .checked_mul(rb)
            .ok_or_else(|| gpu_err(format!("tensor '{name}' byte size overflow")))?;
        if info.byte_len as usize != expected {
            return Err(EngineError::Inference(format!(
                "minimaxm3 gpu: tensor '{name}' has {} bytes, expected {expected} for {rows}x{cols}",
                info.byte_len
            )));
        }
    }
    for layer in cfg.leading_dense_blocks..cfg.n_layer {
        expert_layout_for_layer(gguf, cfg, layer)?;
    }
    Ok(())
}

fn expert_layout_for_layer(
    gguf: &GgufFile,
    cfg: &MinimaxM3Config,
    layer: usize,
) -> Result<ExpertLayout, EngineError> {
    let base = format!("blk.{layer}.");
    let build = |name: String,
                 rows_per_expert: usize,
                 cols: usize|
     -> Result<ExpertTensorInfo, EngineError> {
        let info = gguf
            .tensor(&name)
            .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
        let kind = GpuKind::from_type(info.ty, &name)?;
        if info.ne(0) as usize != cols || info.ne(1) as usize != rows_per_expert {
            return Err(EngineError::TensorShape {
                name: name.clone(),
                actual: info
                    .dims
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join("x"),
                expected: format!("{cols}x{rows_per_expert}x{}", cfg.n_expert),
            });
        }
        let rb = kind.row_bytes(cols, &name)?;
        let per = rows_per_expert
            .checked_mul(rb)
            .ok_or_else(|| gpu_err(format!("expert slice overflow for '{name}'")))?;
        let expected_total = per
            .checked_mul(cfg.n_expert)
            .ok_or_else(|| gpu_err(format!("expert byte size overflow for '{name}'")))?;
        if info.byte_len as usize != expected_total {
            return Err(EngineError::Inference(format!(
                "minimaxm3 gpu: expert tensor '{name}' has {} bytes, expected {expected_total}",
                info.byte_len
            )));
        }
        if per == 0 || per % 4 != 0 {
            return Err(EngineError::UnsupportedFeature(format!(
                "minimaxm3 gpu: expert tensor '{name}' slice stride {per} bytes is not 4-byte aligned; GPU staging requires word-aligned expert slices"
            )));
        }
        Ok(ExpertTensorInfo {
            kind,
            per_expert_bytes: per,
            total_bytes: info.byte_len,
        })
    };
    let gate = build(
        format!("{base}ffn_gate_exps.weight"),
        cfg.n_ff_expert,
        cfg.n_embd,
    )?;
    let up = build(
        format!("{base}ffn_up_exps.weight"),
        cfg.n_ff_expert,
        cfg.n_embd,
    )?;
    let down = build(
        format!("{base}ffn_down_exps.weight"),
        cfg.n_embd,
        cfg.n_ff_expert,
    )?;
    let gate_pad = align4_usize(gate.per_expert_bytes) as u32;
    let up_off = gate_pad;
    let up_pad = align4_usize(up.per_expert_bytes);
    let down_off = up_off
        .checked_add(up_pad as u32)
        .ok_or_else(|| gpu_err("expert slot offset overflow"))?;
    let layer_slot_bytes = (down_off as usize)
        .checked_add(align4_usize(down.per_expert_bytes))
        .ok_or_else(|| gpu_err("expert slot size overflow"))?;
    Ok(ExpertLayout {
        gate,
        up,
        down,
        gate_off: 0,
        up_off,
        down_off,
        layer_slot_bytes,
    })
}

// ---------------------------------------------------------------------------
// Budget / footprint planning
// ---------------------------------------------------------------------------

fn usable_bytes(budget_bytes: u64) -> u64 {
    budget_bytes
        .saturating_mul(100 - VRAM_HEADROOM_PERCENT)
        .saturating_div(100)
}

#[derive(Debug, Clone, Copy)]
struct Footprint {
    dense_weight_bytes: u64,
    kv_gpu_per_slot: u64,
    scratch_per_slot: u64,
    active_per_slot: u64,
    readback_per_slot: u64,
    uniform_bytes: u64,
    slot_bytes: u64,
    moe_layers: usize,
}

impl Footprint {
    fn fixed_bytes(&self, slots: usize) -> u64 {
        self.dense_weight_bytes
            .saturating_add(self.uniform_bytes)
            .saturating_add(
                self.kv_gpu_per_slot
                    .saturating_add(self.scratch_per_slot)
                    .saturating_add(self.active_per_slot)
                    .saturating_add(self.readback_per_slot)
                    .saturating_mul(slots as u64),
            )
    }
}

fn compute_footprint(
    gguf: &GgufFile,
    cfg: &MinimaxM3Config,
    capacity: usize,
    _slots: usize,
    gpu_layers: usize,
) -> Result<Footprint, EngineError> {
    if gpu_layers == 0 || gpu_layers > cfg.n_layer {
        return Err(gpu_err(format!(
            "GPU layer count {gpu_layers} is outside 1..={}",
            cfg.n_layer
        )));
    }
    let full = gpu_layers == cfg.n_layer;
    let embed = gguf
        .tensor("token_embd.weight")
        .ok_or_else(|| EngineError::MissingTensor("token_embd.weight".into()))?;
    let head = gguf
        .tensor("output.weight")
        .ok_or_else(|| EngineError::MissingTensor("output.weight".into()))?;
    let mut dense = align4_u64(embed.byte_len) + 4;
    if full {
        dense = dense
            .checked_add(align4_u64(head.byte_len))
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| gpu_err("dense weight bytes overflow"))?;
    }
    let mut moe_layers = 0usize;
    let mut slot_bytes = 0u64;
    let mut total_expert_bytes = 0u64;
    for layer in 0..gpu_layers {
        dense = dense
            .checked_add(layer_matrix_bytes(gguf, cfg, layer)?)
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| gpu_err("dense weight bytes overflow"))?;
        if !cfg.is_dense_layer(layer) {
            moe_layers += 1;
            let el = expert_layout_for_layer(gguf, cfg, layer)?;
            slot_bytes = slot_bytes.max(el.layer_slot_bytes as u64);
            total_expert_bytes = total_expert_bytes
                .checked_add(el.gate.total_bytes)
                .and_then(|v| v.checked_add(el.up.total_bytes))
                .and_then(|v| v.checked_add(el.down.total_bytes))
                .ok_or_else(|| gpu_err("expert byte total overflow"))?;
        }
    }
    let aux_bytes = aux_total_floats(cfg, gpu_layers, full)
        .checked_mul(4)
        .ok_or_else(|| gpu_err("aux bytes overflow"))?;
    dense = dense
        .checked_add(aux_bytes)
        .ok_or_else(|| gpu_err("dense weight bytes overflow"))?;
    let state_layer = state_layer_bytes(cfg, capacity)? as u64;
    let kv_gpu_per_slot = state_layer
        .checked_mul(gpu_layers as u64)
        .ok_or_else(|| gpu_err("GPU KV bytes overflow"))?;
    let so = build_scratch_layout(cfg, capacity)?;
    let scratch_per_slot = so
        .total_words
        .checked_mul(4)
        .ok_or_else(|| gpu_err("scratch bytes overflow"))?;
    let topk = cfg.n_expert_used.max(1) as u64;
    let active_per_slot = if moe_layers > 0 {
        topk.checked_mul(slot_bytes)
            .ok_or_else(|| gpu_err("active expert bytes overflow"))?
    } else {
        0
    };
    let route_rb = (2 * topk * 4).max(16);
    let logits_rb = (cfg.n_vocab as u64)
        .checked_mul(4)
        .ok_or_else(|| gpu_err("logits readback bytes overflow"))?;
    let hidden_rb = if full {
        0
    } else {
        (cfg.n_embd as u64)
            .checked_mul(4)
            .ok_or_else(|| gpu_err("hidden readback bytes overflow"))?
    };
    let readback_per_slot = align4_u64(route_rb + logits_rb + hidden_rb + 64);
    let _ = total_expert_bytes;
    Ok(Footprint {
        dense_weight_bytes: dense,
        kv_gpu_per_slot,
        scratch_per_slot,
        active_per_slot,
        readback_per_slot,
        uniform_bytes: UNIFORM_ARENA_BYTES,
        slot_bytes,
        moe_layers,
    })
}

fn resolved_host_cache_mib(options: &MinimaxM3GpuOptions) -> Result<u64, EngineError> {
    match options.host_expert_cache_mib {
        Some(mib) => {
            if mib > crate::minimaxm3::MAX_HOST_EXPERT_CACHE_MIB {
                return Err(EngineError::UnsupportedFeature(format!(
                    "minimaxm3 gpu: host expert cache budget {mib} MiB exceeds the supported maximum {} MiB",
                    crate::minimaxm3::MAX_HOST_EXPERT_CACHE_MIB
                )));
            }
            host_budget_bytes_from_mib(mib)
                .map_err(|e| EngineError::Inference(format!("minimaxm3 gpu: {e}")))?;
            Ok(mib)
        }
        None => Ok(default_host_expert_cache_mib()),
    }
}

fn resolve_cache_bytes(
    gguf: &GgufFile,
    cfg: &MinimaxM3Config,
    capacity: usize,
    slots: usize,
    gpu_layers: usize,
    budget_mib: u64,
    options: &MinimaxM3GpuOptions,
) -> Result<(Footprint, u64, u32, u64), EngineError> {
    let fp = compute_footprint(gguf, cfg, capacity, slots, gpu_layers)?;
    let budget_bytes = budget_bytes_from_mib(budget_mib)?;
    let usable = usable_bytes(budget_bytes);
    let fixed = fp.fixed_bytes(slots);
    if fixed > usable {
        return Err(EngineError::UnsupportedFeature(format!(
            "minimaxm3 gpu: {} GPU layer(s) need {} MiB (weights {} MiB, KV {} MiB x {slots} slots, scratch {} MiB, active experts {} MiB, uniform arena {} MiB) before the expert cache, exceeding the usable {} MiB of the {} MiB VRAM budget (10% headroom); lower --ctx-size/--gpu-layers/--max-slots or raise --vram-budget-mib",
            gpu_layers,
            fixed.div_ceil(MIB),
            fp.dense_weight_bytes.div_ceil(MIB),
            fp.kv_gpu_per_slot / MIB,
            fp.scratch_per_slot.div_ceil(MIB),
            fp.active_per_slot.div_ceil(MIB),
            fp.uniform_bytes / MIB,
            usable / MIB,
            budget_mib,
        )));
    }
    if gpu_layers < cfg.n_layer {
        // Hidden readback is only needed for hybrid; already counted in fp.
    }
    let total_keys = (fp.moe_layers as u64).saturating_mul(cfg.n_expert as u64);
    let (cache_slots, cache_bytes) = match options.expert_cache_mib {
        Some(mib) if mib > 0 => {
            if mib > MAX_EXPERT_CACHE_MIB {
                return Err(EngineError::UnsupportedFeature(format!(
                    "minimaxm3 gpu: VRAM expert cache budget {mib} MiB exceeds the supported maximum {MAX_EXPERT_CACHE_MIB} MiB"
                )));
            }
            let bytes = mib
                .checked_mul(MIB)
                .ok_or_else(|| gpu_err("VRAM expert cache budget overflow"))?;
            if fp.moe_layers == 0 || fp.slot_bytes == 0 {
                return Err(EngineError::UnsupportedFeature(
                    "minimaxm3 gpu: --moe-expert-cache-mib requests a VRAM routed-expert cache but the GPU prefix has no MoE layers (increase --gpu-layers or pass 0)".into(),
                ));
            }
            if bytes < fp.slot_bytes {
                return Err(EngineError::UnsupportedFeature(format!(
                    "minimaxm3 gpu: VRAM expert cache budget {mib} MiB is smaller than one routed expert slot ({:.2} MiB); increase --moe-expert-cache-mib or pass 0 to disable the VRAM cache",
                    fp.slot_bytes as f64 / MIB as f64
                )));
            }
            if fixed.saturating_add(bytes) > usable {
                return Err(EngineError::UnsupportedFeature(format!(
                    "minimaxm3 gpu: explicit VRAM expert cache {} MiB plus fixed allocations {} MiB exceeds the usable {} MiB of the {} MiB VRAM budget (10% headroom); lower --moe-expert-cache-mib or raise --vram-budget-mib",
                    mib,
                    fixed.div_ceil(MIB),
                    usable / MIB,
                    budget_mib
                )));
            }
            let slots = (bytes / fp.slot_bytes).min(total_keys.max(1));
            let slots = match options.max_cache_slots {
                Some(cap) => slots.min(cap as u64),
                None => slots,
            };
            if slots == 0 {
                return Err(EngineError::UnsupportedFeature(
                    "minimaxm3 gpu: VRAM expert cache resolved to zero slots".into(),
                ));
            }
            (slots, slots * fp.slot_bytes)
        }
        Some(0) => (0, 0),
        Some(_) => unreachable!(),
        None => {
            if fp.moe_layers == 0 || fp.slot_bytes == 0 {
                (0, 0)
            } else {
                let leftover = usable - fixed;
                let mut slots = (leftover / fp.slot_bytes).min(total_keys.max(1));
                if let Some(cap) = options.max_cache_slots {
                    slots = slots.min(cap as u64);
                }
                (slots, slots * fp.slot_bytes)
            }
        }
    };
    let slots_u32 = u32::try_from(cache_slots)
        .map_err(|_| gpu_err("VRAM expert cache slot count exceeds u32"))?;
    Ok((fp, cache_bytes, slots_u32, fp.slot_bytes))
}

/// Pick the largest GPU layer prefix fitting the budget (0 none). Pure
/// planning helper used by `--gpu-layers auto` and tests.
pub fn plan_minimaxm3_gpu_layers(
    gguf: &GgufFile,
    cfg: &MinimaxM3Config,
    capacity: usize,
    slots: usize,
    budget_mib: u64,
    options: &MinimaxM3GpuOptions,
) -> Result<usize, EngineError> {
    let budget_bytes = budget_bytes_from_mib(budget_mib)?;
    let usable = usable_bytes(budget_bytes);
    let mut last_err: Option<EngineError> = None;
    for n in (1..=cfg.n_layer).rev() {
        match compute_footprint(gguf, cfg, capacity, slots, n) {
            Ok(fp) => {
                let fixed = fp.fixed_bytes(slots);
                if fixed > usable {
                    continue;
                }
                match options.expert_cache_mib {
                    Some(mib) if mib > 0 => {
                        let bytes = mib
                            .checked_mul(MIB)
                            .ok_or_else(|| gpu_err("VRAM expert cache budget overflow"))?;
                        if fp.moe_layers == 0 || fp.slot_bytes == 0 {
                            last_err = Some(EngineError::UnsupportedFeature(
                                "minimaxm3 gpu: --moe-expert-cache-mib requests a VRAM routed-expert cache but the GPU prefix has no MoE layers".into(),
                            ));
                            continue;
                        }
                        if bytes < fp.slot_bytes || fixed.saturating_add(bytes) > usable {
                            last_err = Some(EngineError::UnsupportedFeature(format!(
                                "minimaxm3 gpu: explicit VRAM expert cache {mib} MiB does not fit with {n} GPU layer(s) within the {} MiB VRAM budget (usable {} MiB, fixed {} MiB, one slot {} bytes); lower --moe-expert-cache-mib/--gpu-layers or raise --vram-budget-mib",
                                budget_mib,
                                usable / MIB,
                                fixed / MIB,
                                fp.slot_bytes
                            )));
                            continue;
                        }
                    }
                    Some(0) | None => {}
                    Some(_) => unreachable!(),
                }
                return Ok(n);
            }
            Err(e) => last_err = Some(e),
        }
    }
    if let Some(e) = last_err {
        if options.expert_cache_mib.is_some() {
            return Err(e);
        }
    }
    Ok(0)
}

// ---------------------------------------------------------------------------
// Expert cache (VRAM LRU) and host cache helpers
// ---------------------------------------------------------------------------

struct ExpertCache {
    slot_bytes: u64,
    shard_offsets: Vec<u32>,
    shard_bufs: Vec<wgpu::Buffer>,
    slots: Vec<Option<u32>>,
    key_map: HashMap<u32, u32>,
    last_used: Vec<u64>,
    clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    uploads: u64,
    uploaded_bytes: u64,
}

impl ExpertCache {
    fn new(
        device: &wgpu::Device,
        slot_bytes: u64,
        capacity_slots: u32,
        shard_slot_limit: Option<u32>,
        max_binding: u64,
    ) -> Result<Self, EngineError> {
        if capacity_slots == 0 || slot_bytes == 0 {
            return Ok(Self {
                slot_bytes,
                shard_offsets: Vec::new(),
                shard_bufs: Vec::new(),
                slots: Vec::new(),
                key_map: HashMap::new(),
                last_used: Vec::new(),
                clock: 1,
                hits: 0,
                misses: 0,
                evictions: 0,
                uploads: 0,
                uploaded_bytes: 0,
            });
        }
        if slot_bytes > max_binding {
            return Err(EngineError::UnsupportedFeature(format!(
                "minimaxm3 gpu: one routed expert slot is {slot_bytes} bytes, above the device storage/buffer limit {max_binding} bytes"
            )));
        }
        let target = CHUNK_TARGET_BYTES.min(max_binding);
        let mut per_shard = (target / slot_bytes).max(1) as u32;
        if let Some(limit) = shard_slot_limit {
            if limit == 0 {
                return Err(gpu_err("shard_slot_limit must be positive"));
            }
            per_shard = per_shard.min(limit);
        }
        let mut shard_slots = Vec::new();
        let mut remaining = capacity_slots;
        while remaining > 0 {
            let take = remaining.min(per_shard);
            shard_slots.push(take);
            remaining -= take;
        }
        let mut shard_offsets = Vec::with_capacity(shard_slots.len());
        let mut shard_bufs = Vec::with_capacity(shard_slots.len());
        let mut acc = 0u32;
        for &count in &shard_slots {
            shard_offsets.push(acc);
            acc = acc.saturating_add(count);
            let bytes = (count as u64) * slot_bytes;
            if bytes > max_binding {
                return Err(EngineError::UnsupportedFeature(format!(
                    "minimaxm3 gpu: expert cache shard needs {bytes} bytes, above the device limit {max_binding} bytes"
                )));
            }
            shard_bufs.push(storage_buffer(
                device,
                "loki-minimax3-expert-cache",
                bytes,
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            ));
        }
        let total = acc as usize;
        Ok(Self {
            slot_bytes,
            shard_offsets,
            shard_bufs,
            slots: vec![None; total],
            key_map: HashMap::new(),
            last_used: vec![0; total],
            clock: 1,
            hits: 0,
            misses: 0,
            evictions: 0,
            uploads: 0,
            uploaded_bytes: 0,
        })
    }

    fn location(&self, global: u32) -> (usize, u64) {
        let mut shard = 0usize;
        for (i, &off) in self.shard_offsets.iter().enumerate() {
            if global >= off {
                shard = i;
            } else {
                break;
            }
        }
        let local = global - self.shard_offsets[shard];
        (shard, local as u64 * self.slot_bytes)
    }

    /// Hit path: refresh recency and count a cache hit.
    fn touch_hit(&mut self, key: u32) -> Option<u32> {
        if let Some(&slot) = self.key_map.get(&key) {
            self.last_used[slot as usize] = self.clock;
            self.clock = self.clock.wrapping_add(1);
            self.hits += 1;
            return Some(slot);
        }
        None
    }

    /// Miss path: publish a new key (evicting LRU when full) and return its
    /// global slot, or `None` when the cache is disabled.
    fn commit_miss(&mut self, key: u32) -> Option<u32> {
        self.misses += 1;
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

    fn on_upload(&mut self, bytes: u64) {
        self.uploads += 1;
        self.uploaded_bytes += bytes;
    }

    fn invalidate(&mut self) {
        for slot in self.slots.iter_mut() {
            *slot = None;
        }
        self.key_map.clear();
    }
}

fn storage_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    extra: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
    })
}

fn weight_buffer(
    device: &wgpu::Device,
    _queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
) -> wgpu::Buffer {
    // Pad by 4 bytes so unaligned raw word reads at the end never exceed the
    // buffer; wgpu storage buffer sizes are multiples of 4.
    let size = align4_u64(bytes.len() as u64) + 4;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    {
        let mut view = buf.slice(..).get_mapped_range_mut();
        let dst: &mut [u8] = &mut view;
        dst[..bytes.len()].copy_from_slice(bytes);
        for b in &mut dst[bytes.len()..] {
            *b = 0;
        }
    }
    buf.unmap();
    buf
}

fn expert_slice<'a>(
    name: &str,
    bytes: &'a [u8],
    info: ExpertTensorInfo,
    expert: usize,
) -> Result<&'a [u8], EngineError> {
    let start = expert
        .checked_mul(info.per_expert_bytes)
        .ok_or_else(|| gpu_err(format!("expert slice overflow for '{name}'")))?;
    let end = start
        .checked_add(info.per_expert_bytes)
        .ok_or_else(|| gpu_err(format!("expert slice overflow for '{name}'")))?;
    bytes.get(start..end).ok_or_else(|| {
        EngineError::Inference(format!(
            "minimaxm3 gpu: tensor '{name}' is {} bytes, expert {expert} slice {start}..{end} is out of range",
            bytes.len()
        ))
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

/// Map a `MAP_WRITE` staging buffer for a fresh host write, polling until the
/// asynchronous map callback has completed.
fn map_write_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<(), EngineError> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Write, move |res| {
            let _ = tx.send(res);
        });
    for _ in 0..100_000 {
        let _ = device.poll(wgpu::Maintain::Wait);
        match rx.try_recv() {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(e)) => {
                return Err(gpu_err(format!("expert staging map failed: {e}")));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => continue,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
        }
    }
    Err(gpu_err("expert staging map callback failed"))
}

// ---------------------------------------------------------------------------
// Shared GPU model state
// ---------------------------------------------------------------------------

pub struct MinimaxM3GpuShared {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    cfg: MinimaxM3Config,
    gguf: Arc<GgufFile>,
    gpu_layers: usize,
    capacity: usize,
    bgl: wgpu::BindGroupLayout,
    _layout: wgpu::PipelineLayout,
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
    dummy: wgpu::Buffer,
    aux: wgpu::Buffer,
    embed: HeadW,
    output: Option<HeadW>,
    layers: Vec<LayerW>,
    inv_freq_off: u32,
    output_norm_off: u32,
    slot_bytes: u64,
    active_bytes_per_runner: u64,
    state_bytes_per_layer: u64,
    kv_region_bytes: u64,
    scratch_layout: ScratchLayout,
    host_cache: HostCache,
    fast_path: MoeFastPath,
    cache: Mutex<ExpertCache>,
    cpu_model: Option<Arc<MinimaxM3Model>>,
    uniform_arena: wgpu::Buffer,
    uniform_stride: u64,
    uniform_cursor: Mutex<u64>,
    bg_cache: Mutex<HashMap<[usize; 9], Arc<wgpu::BindGroup>>>,
    summary_base: MinimaxM3GpuSummary,
    debug_fail_staging: std::sync::atomic::AtomicBool,
}

const ALL_ENTRIES: &[&str] = &[
    "gemv_q3k",
    "gemv_q4k",
    "gemv_q5k",
    "gemv_q6k",
    "gemv_f32",
    "embed_q3k",
    "embed_q4k",
    "embed_q5k",
    "embed_q6k",
    "embed_f32",
    "experts_gate_up_q3k",
    "experts_gate_up_q4k",
    "experts_gate_up_q5k",
    "experts_gate_up_q6k",
    "experts_gate_up_f32",
    "experts_down_q3k",
    "experts_down_q4k",
    "experts_down_q5k",
    "experts_down_q6k",
    "experts_down_f32",
    "rmsnorm_rows",
    "swiglu_oai",
    "add_inplace",
    "copy_words",
    "rope_f32",
    "kv_store_f16",
    "indexer_scores",
    "indexer_select",
    "msa_attention_scores",
    "msa_attention_values",
    "moe_route",
    "combine_moe",
];

fn check_buffer_limit(
    what: &str,
    bytes: u64,
    max_buffer: u64,
    max_binding: u64,
) -> Result<(), EngineError> {
    let limit = max_buffer.min(max_binding);
    if bytes > limit {
        return Err(EngineError::UnsupportedFeature(format!(
            "minimaxm3 gpu: {what} needs {bytes} bytes, above the device storage buffer limit {limit} bytes (max_buffer_size {max_buffer}, max_storage_buffer_binding_size {max_binding})"
        )));
    }
    Ok(())
}

impl MinimaxM3GpuShared {
    /// Load the GPU-prefix dense weights into VRAM, build pipelines and
    /// allocate the routed-expert cache. `gpu_layers` is in `1..=cfg.n_layer`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: MinimaxM3Config,
        capacity: usize,
        slots: usize,
        gpu_layers: usize,
        options: MinimaxM3GpuOptions,
    ) -> Result<Arc<Self>, EngineError> {
        cfg.validate_capacity(capacity)?;
        if slots == 0 {
            return Err(gpu_err("at least one engine slot is required"));
        }
        validate_minimaxm3_gpu_geometry(&gguf, &cfg)?;
        let budget_mib = options
            .vram_budget_mib
            .unwrap_or(DEFAULT_MINIMAX_M3_VRAM_BUDGET_MIB);
        let (fp, cache_bytes, cache_slots, slot_bytes) = resolve_cache_bytes(
            &gguf, &cfg, capacity, slots, gpu_layers, budget_mib, &options,
        )?;
        let host_mib = resolved_host_cache_mib(&options)?;
        let host_budget_bytes = host_budget_bytes_from_mib(host_mib)
            .map_err(|e| EngineError::Inference(format!("minimaxm3 gpu: {e}")))?;
        let total_keys = (fp.moe_layers as u64).saturating_mul(cfg.n_expert as u64);
        let host_capacity_slots = if slot_bytes > 0 && host_budget_bytes > 0 {
            let cap = (host_budget_bytes / slot_bytes).min(total_keys.max(1));
            u32::try_from(cap).unwrap_or(u32::MAX)
        } else {
            0
        };
        if options.host_expert_cache_mib.is_some() && host_mib > 0 {
            if fp.moe_layers == 0 || slot_bytes == 0 {
                return Err(EngineError::UnsupportedFeature(
                    "minimaxm3 gpu: --moe-host-cache-mib requests a host routed-expert cache but the GPU prefix has no MoE layers (increase --gpu-layers or pass 0)".into(),
                ));
            }
            if host_capacity_slots == 0 {
                return Err(EngineError::UnsupportedFeature(format!(
                    "minimaxm3 gpu: host expert cache budget {host_mib} MiB is smaller than one routed expert slot ({:.2} MiB); increase --moe-host-cache-mib or pass 0 to disable the host tier",
                    slot_bytes as f64 / MIB as f64
                )));
            }
        }
        let cpu_tail_cache_mib = if gpu_layers < cfg.n_layer {
            host_mib.min(MAX_EXPERT_CACHE_MIB)
        } else {
            0
        };
        let cpu_model = if gpu_layers < cfg.n_layer {
            Some(Arc::new(MinimaxM3Model::new(
                Arc::clone(&gguf),
                cfg.clone(),
                cpu_tail_cache_mib,
            )?))
        } else {
            None
        };

        let (adapter_info, device, queue) =
            create_gpu_device().map_err(|e| gpu_err(format!("failed to initialize: {e}")))?;
        let adapter = format!(
            "{} ({}, {})",
            adapter_info.name, adapter_info.backend, adapter_info.device_type
        );
        let limits = device.limits();
        let max_buffer = limits.max_buffer_size;
        let max_binding = max_buffer.min(limits.max_storage_buffer_binding_size as u64);
        let full = gpu_layers == cfg.n_layer;

        // Check all planned allocations against device limits before creating.
        check_buffer_limit(
            "GPU KV/indexer state per layer per slot",
            fp.kv_gpu_per_slot / gpu_layers.max(1) as u64,
            max_buffer,
            max_binding,
        )?;
        check_buffer_limit(
            "runner scratch",
            fp.scratch_per_slot,
            max_buffer,
            max_binding,
        )?;
        if fp.active_per_slot > 0 {
            check_buffer_limit(
                "active routed-expert buffer",
                fp.active_per_slot,
                max_buffer,
                max_binding,
            )?;
        }

        // Uniform arena stride aligned to the device's dynamic offset.
        let align = limits.min_uniform_buffer_offset_alignment as u64;
        let uniform_stride = align
            .max(PARAMS_WORDS as u64 * 4)
            .next_multiple_of(align.max(16));
        let uniform_bytes = UNIFORM_ARENA_BYTES
            .checked_mul(1)
            .ok_or_else(|| gpu_err("uniform arena size overflow"))?;
        check_buffer_limit("uniform arena", uniform_bytes, max_buffer, u64::MAX)?;

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-minimax3-bgl"),
            entries: &{
                let mut entries = Vec::with_capacity(9);
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(PARAMS_WORDS as u64 * 4),
                    },
                    count: None,
                });
                for i in 0..8u32 {
                    entries.push(wgpu::BindGroupLayoutEntry {
                        binding: i + 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    });
                }
                entries
            },
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-minimax3-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-minimax3-gpu"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/minimax3_gpu.wgsl").into()),
        });
        let mut pipes = HashMap::new();
        for &entry in ALL_ENTRIES {
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: entry,
                compilation_options: Default::default(),
            });
            pipes.insert(entry, pipe);
        }
        let dummy = storage_buffer(
            &device,
            "loki-minimax3-dummy",
            16,
            wgpu::BufferUsages::COPY_SRC,
        );
        let uniform_arena = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-minimax3-uniform"),
            size: uniform_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Build auxiliary f32 table (norms, biases, inv_freq, output norm).
        let hidden = cfg.n_embd;
        let mut aux_bytes = Vec::new();
        let mut push_f32 = |values: &[f32]| -> u32 {
            let off = aux_bytes.len() as u32;
            for v in values {
                aux_bytes.extend_from_slice(&v.to_le_bytes());
            }
            off
        };
        let mut layer_aux = Vec::with_capacity(gpu_layers);
        for layer in 0..gpu_layers {
            let base = format!("blk.{layer}.");
            let attn_norm = push_f32(&read_vec_f32(
                &gguf,
                &format!("{base}attn_norm.weight"),
                hidden,
            )?);
            let ffn_norm = push_f32(&read_vec_f32(
                &gguf,
                &format!("{base}ffn_norm.weight"),
                hidden,
            )?);
            let q_norm = push_f32(&read_vec_f32(
                &gguf,
                &format!("{base}attn_q_norm.weight"),
                cfg.head_dim,
            )?);
            let k_norm = push_f32(&read_vec_f32(
                &gguf,
                &format!("{base}attn_k_norm.weight"),
                cfg.head_dim,
            )?);
            let idx_q_norm = push_f32(&read_vec_f32(
                &gguf,
                &format!("{base}indexer.q_norm.weight"),
                cfg.indexer_head_dim,
            )?);
            let idx_k_norm = push_f32(&read_vec_f32(
                &gguf,
                &format!("{base}indexer.k_norm.weight"),
                cfg.indexer_head_dim,
            )?);
            let router_bias = if cfg.is_dense_layer(layer) {
                None
            } else {
                Some(push_f32(&read_vec_f32(
                    &gguf,
                    &format!("{base}exp_probs_b.bias"),
                    cfg.n_expert,
                )?))
            };
            layer_aux.push(LayerAux {
                attn_norm,
                ffn_norm,
                q_norm,
                k_norm,
                idx_q_norm,
                idx_k_norm,
                router_bias,
            });
        }
        let inv_freq = rope_inv_freq(cfg.rope_theta, cfg.rope_dim);
        let inv_freq_off = push_f32(&inv_freq);
        let output_norm_off = if full {
            push_f32(&read_vec_f32(&gguf, "output_norm.weight", hidden)?)
        } else {
            0
        };
        let aux = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-minimax3-aux"),
            contents: &aux_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        check_buffer_limit(
            "aux buffer",
            aux_bytes.len() as u64,
            max_buffer,
            max_binding,
        )?;

        // Build layer weight buffers.
        let mut layers = Vec::with_capacity(gpu_layers);
        let mut dense_uploaded = 0u64;
        for layer in 0..gpu_layers {
            let base = format!("blk.{layer}.");
            let mut bytes: Vec<u8> = Vec::new();
            let mut push_mat =
                |name: &str, exp_rows: usize, exp_cols: usize| -> Result<MatInfo, EngineError> {
                    let full_name = format!("{base}{name}");
                    let info = gguf
                        .tensor(&full_name)
                        .ok_or_else(|| EngineError::MissingTensor(full_name.clone()))?;
                    let kind = GpuKind::from_type(info.ty, &full_name)?;
                    let cols = info.ne(0) as usize;
                    let rows = info.ne(1) as usize;
                    if rows != exp_rows || cols != exp_cols {
                        return Err(EngineError::TensorShape {
                            name: full_name.clone(),
                            actual: info
                                .dims
                                .iter()
                                .map(|d| d.to_string())
                                .collect::<Vec<_>>()
                                .join("x"),
                            expected: format!("{exp_cols}x{exp_rows}"),
                        });
                    }
                    let rb = kind.row_bytes(cols, &full_name)?;
                    let raw = gguf.tensor_bytes(&full_name)?;
                    let expected = rows.checked_mul(rb).ok_or_else(|| {
                        gpu_err(format!("tensor '{full_name}' byte size overflow"))
                    })?;
                    if raw.len() != expected {
                        return Err(EngineError::Inference(format!(
                            "minimaxm3 gpu: tensor '{full_name}' has {} bytes, expected {expected}",
                            raw.len()
                        )));
                    }
                    while bytes.len() % 4 != 0 {
                        bytes.push(0);
                    }
                    let off = u32::try_from(bytes.len())
                        .map_err(|_| gpu_err(format!("layer {layer} weights exceed 4 GiB")))?;
                    bytes.extend_from_slice(raw);
                    Ok(MatInfo {
                        off,
                        rows,
                        cols,
                        kind,
                    })
                };
            let q_dim = cfg.q_dim();
            let kv_dim = cfg.kv_dim();
            let idx_q_dim = cfg.indexer_q_dim();
            let attn_q = push_mat("attn_q.weight", q_dim, hidden)?;
            let attn_k = push_mat("attn_k.weight", kv_dim, hidden)?;
            let attn_v = push_mat("attn_v.weight", kv_dim, hidden)?;
            let attn_out = push_mat("attn_output.weight", hidden, q_dim)?;
            let idx_q = push_mat("indexer.q_proj.weight", idx_q_dim, hidden)?;
            let idx_k = push_mat("indexer.k_proj.weight", cfg.indexer_head_dim, hidden)?;
            let (dense, moe) = if cfg.is_dense_layer(layer) {
                let gate = push_mat("ffn_gate.weight", cfg.n_ff, hidden)?;
                let up = push_mat("ffn_up.weight", cfg.n_ff, hidden)?;
                let down = push_mat("ffn_down.weight", hidden, cfg.n_ff)?;
                (Some(DenseMlp { gate, up, down }), None)
            } else {
                let router = push_mat("ffn_gate_inp.weight", cfg.n_expert, hidden)?;
                let shexp_gate = push_mat("ffn_gate_shexp.weight", cfg.n_ff_expert, hidden)?;
                let shexp_up = push_mat("ffn_up_shexp.weight", cfg.n_ff_expert, hidden)?;
                let shexp_down = push_mat("ffn_down_shexp.weight", hidden, cfg.n_ff_expert)?;
                let experts = expert_layout_for_layer(&gguf, &cfg, layer)?;
                (
                    None,
                    Some(MoeW {
                        router,
                        shexp_gate,
                        shexp_up,
                        shexp_down,
                        experts,
                    }),
                )
            };
            while bytes.len() % 4 != 0 {
                bytes.push(0);
            }
            if bytes.len() as u64 > max_binding {
                return Err(EngineError::UnsupportedFeature(format!(
                    "minimaxm3 gpu: layer {layer} dense weights need {} bytes, above the device storage buffer limit {max_binding} bytes",
                    bytes.len()
                )));
            }
            dense_uploaded += bytes.len() as u64 + 4;
            let buf = weight_buffer(
                &device,
                &queue,
                &format!("loki-minimax3-layer-{layer}"),
                &bytes,
            );
            layers.push(LayerW {
                buf,
                attn_q,
                attn_k,
                attn_v,
                attn_out,
                idx_q,
                idx_k,
                dense,
                moe,
                aux: layer_aux[layer],
            });
        }
        // Token embedding buffer.
        let embed_info = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::MissingTensor("token_embd.weight".into()))?;
        let embed_kind = GpuKind::from_type(embed_info.ty, "token_embd.weight")?;
        let embed_cols = embed_info.ne(0) as usize;
        let embed_rows = embed_info.ne(1) as usize;
        let embed_raw = gguf.tensor_bytes("token_embd.weight")?;
        let embed_buf = weight_buffer(&device, &queue, "loki-minimax3-embed", embed_raw);
        dense_uploaded += align4_u64(embed_raw.len() as u64) + 4;
        let embed = HeadW {
            buf: embed_buf,
            mat: MatInfo {
                off: 0,
                rows: embed_rows,
                cols: embed_cols,
                kind: embed_kind,
            },
        };
        let output = if full {
            let info = gguf
                .tensor("output.weight")
                .ok_or_else(|| EngineError::MissingTensor("output.weight".into()))?;
            let kind = GpuKind::from_type(info.ty, "output.weight")?;
            let cols = info.ne(0) as usize;
            let rows = info.ne(1) as usize;
            let raw = gguf.tensor_bytes("output.weight")?;
            let buf = weight_buffer(&device, &queue, "loki-minimax3-output", raw);
            dense_uploaded += align4_u64(raw.len() as u64) + 4;
            Some(HeadW {
                buf,
                mat: MatInfo {
                    off: 0,
                    rows,
                    cols,
                    kind,
                },
            })
        } else {
            None
        };
        dense_uploaded += aux_bytes.len() as u64;
        if dense_uploaded != fp.dense_weight_bytes {
            return Err(gpu_err(format!(
                "internal dense byte accounting mismatch: uploaded {dense_uploaded}, planned {}",
                fp.dense_weight_bytes
            )));
        }
        let scratch_layout = build_scratch_layout(&cfg, capacity)?;
        let state_bytes_per_layer = state_layer_bytes(&cfg, capacity)? as u64;
        let kv_region_bytes = kv_region_bytes(&cfg, capacity)? as u64;
        // Expert cache.
        let cache = ExpertCache::new(
            &device,
            slot_bytes,
            cache_slots,
            options.shard_slot_limit,
            max_buffer.min(limits.max_storage_buffer_binding_size as u64),
        )?;
        let shard_count = cache.shard_bufs.len() as u32;
        let host_cache = HostCache::with_recycle(host_budget_bytes, 8);
        // Flush any queued work before the first forward pass and surface
        // load-time errors immediately.
        queue.submit(None);
        let _ = device.poll(wgpu::Maintain::Wait);
        let oom_error = pollster::block_on(device.pop_error_scope());
        let validation_error = pollster::block_on(device.pop_error_scope());
        if let Some(error) = validation_error {
            return Err(gpu_err(format!(
                "wgpu validation error while creating GPU resources: {error}"
            )));
        }
        if let Some(error) = oom_error {
            return Err(EngineError::UnsupportedFeature(format!(
                "minimaxm3 gpu: GPU VRAM allocation failed while loading ({}); lower --ctx-size/--gpu-layers/--moe-expert-cache-mib or use --device cpu",
                error
            )));
        }
        let backend = if full { "gpu" } else { "hybrid" };
        let expert_format =
            "raw GGUF Q3_K/Q4_K/Q5_K/Q6_K/F32 (routed experts streamed from host/NVMe)".to_string();
        let summary = MinimaxM3GpuSummary {
            backend: backend.to_string(),
            adapter: adapter.clone(),
            gpu_layers,
            cpu_layers: cfg.n_layer - gpu_layers,
            slots,
            kv_bytes_gpu: fp.kv_gpu_per_slot as usize,
            kv_bytes_gpu_total: (fp.kv_gpu_per_slot as usize).saturating_mul(slots),
            kv_bytes_cpu: if full {
                0
            } else {
                state_layer_bytes(&cfg, capacity)?.saturating_mul(cfg.n_layer - gpu_layers)
            },
            dense_weight_bytes: fp.dense_weight_bytes,
            expert_format,
            expert_cache_slots: cache_slots,
            expert_cache_slot_bytes: slot_bytes,
            expert_cache_bytes: cache_bytes,
            expert_cache_shards: shard_count,
            host_expert_cache_slots: host_capacity_slots,
            host_expert_cache_mib: host_mib,
            host_expert_cache_slot_bytes: slot_bytes,
            vram_budget_mib: budget_mib,
            fast_path: options.fast_path.as_str().to_string(),
            prefill_chunk: 1,
        };
        let shared = Arc::new(Self {
            device,
            queue,
            cfg,
            gguf,
            gpu_layers,
            capacity,
            bgl,
            _layout: layout,
            pipes,
            dummy,
            aux,
            embed,
            output,
            layers,
            inv_freq_off,
            output_norm_off,
            slot_bytes,
            active_bytes_per_runner: fp.active_per_slot,
            state_bytes_per_layer,
            kv_region_bytes,
            scratch_layout,
            host_cache,
            fast_path: options.fast_path,
            cache: Mutex::new(cache),
            cpu_model,
            uniform_arena,
            uniform_stride,
            uniform_cursor: Mutex::new(0),
            bg_cache: Mutex::new(HashMap::new()),
            summary_base: summary,
            debug_fail_staging: std::sync::atomic::AtomicBool::new(false),
        });
        Ok(shared)
    }

    pub fn config(&self) -> &MinimaxM3Config {
        &self.cfg
    }

    pub fn summary(&self) -> MinimaxM3GpuSummary {
        self.summary_base.clone()
    }

    pub fn gpu_layers(&self) -> usize {
        self.gpu_layers
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Human-readable backend label for `ModelInfo.backend`.
    pub fn label(&self) -> String {
        let s = &self.summary_base;
        let mut out = if s.backend == "gpu" {
            format!(
                "gpu (minimaxm3: {}; {}/{} layers, kv f16+f32, dense {:.2} GiB",
                s.adapter,
                s.gpu_layers,
                self.cfg.n_layer,
                s.dense_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            )
        } else {
            format!(
                "hybrid (minimaxm3: {}; {} GPU prefix layers + {} CPU tail layers, kv f16+f32, dense {:.2} GiB",
                s.adapter,
                s.gpu_layers,
                s.cpu_layers,
                s.dense_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            )
        };
        if s.expert_cache_slots > 0 {
            out.push_str(&format!(
                ", expert cache {} slots/{:.2} GiB ({} shards)",
                s.expert_cache_slots,
                s.expert_cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                s.expert_cache_shards
            ));
        } else if s.expert_cache_slot_bytes > 0 {
            out.push_str(", expert cache disabled (streaming)");
        }
        if s.host_expert_cache_slots > 0 {
            out.push_str(&format!(
                ", host cache {} slots/{} MiB",
                s.host_expert_cache_slots, s.host_expert_cache_mib
            ));
        } else if s.expert_cache_slot_bytes > 0 {
            out.push_str(", host cache disabled");
        }
        out.push_str(&format!(
            ", vram budget {} MiB, fast path {})",
            s.vram_budget_mib, s.fast_path
        ));
        out
    }

    pub fn stats(&self) -> MinimaxM3GpuStats {
        let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        MinimaxM3GpuStats {
            vram_hits: cache.hits,
            vram_misses: cache.misses,
            vram_evictions: cache.evictions,
            vram_uploads: cache.uploads,
            vram_uploaded_bytes: cache.uploaded_bytes,
            host: self.host_cache.stats(),
        }
    }

    pub fn host_cache_stats(&self) -> HostCacheStats {
        self.host_cache.stats()
    }

    fn reserve_uniform_region(&self) -> u64 {
        let reserve = self.uniform_stride * BATCH_UNIFORM_SLOTS as u64;
        let arena_size = self.uniform_arena.size();
        {
            let mut cur = self
                .uniform_cursor
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if *cur + reserve <= arena_size {
                let base = *cur;
                *cur += reserve;
                return base;
            }
        }
        let _ = self.device.poll(wgpu::Maintain::Wait);
        let mut cur = self
            .uniform_cursor
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if *cur + reserve > arena_size {
            *cur = 0;
        }
        let base = *cur;
        *cur += reserve;
        base
    }

    fn bind_group_for(&self, gpu_id: u64, buffers: [&wgpu::Buffer; 8]) -> Arc<wgpu::BindGroup> {
        let key: [usize; 9] = [
            gpu_id as usize,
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
            return Arc::clone(bg);
        }
        let mut entries: Vec<wgpu::BindGroupEntry> = Vec::with_capacity(9);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.uniform_arena,
                offset: 0,
                size: std::num::NonZeroU64::new(self.uniform_stride),
            }),
        });
        for (i, buf) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: buf.as_entire_binding(),
            });
        }
        let bg = Arc::new(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-minimax3-bg"),
            layout: &self.bgl,
            entries: &entries,
        }));
        cache.insert(key, Arc::clone(&bg));
        bg
    }

    /// Return the packed host bytes for `(layer, expert)`: host LRU hit, or
    /// read the three GGUF mmap slices (parallel when fast path is Auto),
    /// pack them into one slot buffer and insert it into the host cache.
    fn load_expert_slot(&self, layer: usize, expert: usize) -> Result<Arc<Vec<u8>>, EngineError> {
        if self.debug_fail_staging.swap(false, Ordering::SeqCst) {
            return Err(gpu_err("injected expert staging failure"));
        }
        if layer >= self.cfg.n_layer || expert >= self.cfg.n_expert {
            return Err(gpu_err(format!(
                "expert key out of range: layer {layer}, expert {expert}"
            )));
        }
        let key = (layer as u64) * (self.cfg.n_expert as u64) + expert as u64;
        if let Some(bytes) = self.host_cache.get(key) {
            return Ok(bytes);
        }
        let moe = self.layers[layer]
            .moe
            .as_ref()
            .ok_or_else(|| gpu_err(format!("layer {layer} has no routed experts")))?;
        let el = moe.experts;
        let base = format!("blk.{layer}.");
        let gate_name = format!("{base}ffn_gate_exps.weight");
        let up_name = format!("{base}ffn_up_exps.weight");
        let down_name = format!("{base}ffn_down_exps.weight");
        let gate_all = self.gguf.tensor_bytes(&gate_name)?;
        let up_all = self.gguf.tensor_bytes(&up_name)?;
        let down_all = self.gguf.tensor_bytes(&down_name)?;
        let gate = expert_slice(&gate_name, gate_all, el.gate, expert)?;
        let up = expert_slice(&up_name, up_all, el.up, expert)?;
        let down = expert_slice(&down_name, down_all, el.down, expert)?;
        let total = el.layer_slot_bytes;
        let gate_off = el.gate_off as usize;
        let up_off = el.up_off as usize;
        let down_off = el.down_off as usize;
        if gate_off != 0
            || up_off < gate.len()
            || down_off < up_off + up.len()
            || down_off + down.len() > total
        {
            return Err(gpu_err("expert slot layout mismatch"));
        }
        let mut packed = match self.host_cache.take_buffer(total) {
            Some(reused) => reused,
            None => try_alloc_packed(total, "minimax3 expert slot")
                .map_err(|e| EngineError::Inference(format!("minimaxm3 gpu: {e}")))?,
        };
        if packed.capacity() < total {
            packed
                .try_reserve_exact(total - packed.len())
                .map_err(|_| {
                    EngineError::Inference(format!(
                        "minimaxm3 gpu: host cache allocation failed for expert slot ({total} bytes)"
                    ))
                })?;
        }
        // Single-pass packing without a zero-fill pass: extend_from_slice copies
        // directly into reserved memory in slot layout order.
        packed.extend_from_slice(gate);
        while packed.len() < up_off {
            packed.push(0);
        }
        packed.extend_from_slice(up);
        while packed.len() < down_off {
            packed.push(0);
        }
        packed.extend_from_slice(down);
        while packed.len() < total {
            packed.push(0);
        }
        debug_assert_eq!(packed.len(), total);
        let arc = Arc::new(packed);
        let _ = self.host_cache.insert_shared(key, Arc::clone(&arc));
        Ok(arc)
    }

    /// Test hook: make the next expert staging read fail cleanly.
    #[doc(hidden)]
    pub fn debug_arm_staging_failure(&self) {
        self.debug_fail_staging.store(true, Ordering::SeqCst);
    }

    /// Allocate one sequence-slot runner sharing this model's weights/cache.
    pub fn create_runner(
        self: &Arc<Self>,
        capacity: usize,
    ) -> Result<MinimaxM3GpuRunner, EngineError> {
        if capacity == 0 || capacity != self.capacity {
            return Err(gpu_err(format!(
                "runner capacity {capacity} must equal the shared model capacity {} (construct a new shared model for a different capacity)",
                self.capacity
            )));
        }
        let limits = self.device.limits();
        let max_buffer = limits.max_buffer_size;
        let max_binding = max_buffer.min(limits.max_storage_buffer_binding_size as u64);
        let so = self.scratch_layout;
        let scratch_bytes = so.total_words * 4;
        check_buffer_limit("runner scratch", scratch_bytes, max_buffer, max_binding)?;
        let state_bytes = self.state_bytes_per_layer + 4;
        check_buffer_limit(
            "layer KV/indexer state",
            state_bytes,
            max_buffer,
            max_binding,
        )?;
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let scratch = storage_buffer(
            &self.device,
            "loki-minimax3-scratch",
            scratch_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        let mut state = Vec::with_capacity(self.gpu_layers);
        for _ in 0..self.gpu_layers {
            state.push(storage_buffer(
                &self.device,
                "loki-minimax3-state",
                state_bytes,
                wgpu::BufferUsages::COPY_SRC,
            ));
        }
        let active = storage_buffer(
            &self.device,
            "loki-minimax3-active-experts",
            self.active_bytes_per_runner.max(16),
            wgpu::BufferUsages::COPY_SRC,
        );
        // Persistent host-visible staging buffer for routed-expert uploads.
        // Reusing one mapped buffer per runner avoids per-write staging buffer
        // allocation/flush and keeps GPU copies in command order with the
        // expert kernels; only buffer ranges for actual cache misses are
        // written and copied.
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-minimax3-expert-staging"),
            size: self.active_bytes_per_runner.max(16),
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        check_buffer_limit(
            "runner expert staging",
            self.active_bytes_per_runner.max(16),
            max_buffer,
            max_binding,
        )?;
        let topk = self.cfg.n_expert_used.max(1);
        let route_rb = readback_buffer(&self.device, "loki-minimax3-route-rb", 2 * topk);
        let logits_rb = readback_buffer(&self.device, "loki-minimax3-logits-rb", self.cfg.n_vocab);
        let hidden_rb = if self.gpu_layers < self.cfg.n_layer {
            readback_buffer(&self.device, "loki-minimax3-hidden-rb", self.cfg.n_embd)
        } else {
            readback_buffer(&self.device, "loki-minimax3-hidden-rb-unused", 1)
        };
        let _ = self.device.poll(wgpu::Maintain::Wait);
        let oom_error = pollster::block_on(self.device.pop_error_scope());
        let validation_error = pollster::block_on(self.device.pop_error_scope());
        if let Some(error) = validation_error {
            return Err(gpu_err(format!(
                "wgpu validation error while allocating runner state: {error}"
            )));
        }
        if let Some(error) = oom_error {
            return Err(EngineError::UnsupportedFeature(format!(
                "minimaxm3 gpu: GPU VRAM allocation failed while creating runner state ({error}); lower --ctx-size/--max-slots or use --device cpu"
            )));
        }
        let tail = if let Some(cpu_model) = &self.cpu_model {
            Some(MinimaxM3TailRunner::new(
                Arc::clone(cpu_model),
                self.gpu_layers,
                self.capacity,
            )?)
        } else {
            None
        };
        let logits = vec![0.0f32; self.cfg.n_vocab];
        Ok(MinimaxM3GpuRunner {
            gpu_id: NEXT_RUNNER_ID.fetch_add(1, Ordering::Relaxed),
            shared: Arc::clone(self),
            capacity,
            pos: 0,
            logits,
            tail,
            scratch,
            state,
            active,
            staging,
            route_rb,
            logits_rb,
            hidden_rb,
            debug_fail_router_readback: false,
            debug_fail_hidden_readback: false,
        })
    }
}

// ---------------------------------------------------------------------------
// Batched command recording with a shared dynamic-uniform arena
// ---------------------------------------------------------------------------

struct Batch<'a> {
    shared: &'a MinimaxM3GpuShared,
    gpu_id: u64,
    base: u64,
    uniform: Vec<u8>,
    encoder: wgpu::CommandEncoder,
    dispatches: usize,
    error: Option<String>,
}

impl<'a> Batch<'a> {
    fn new(shared: &'a MinimaxM3GpuShared, gpu_id: u64) -> Self {
        let base = shared.reserve_uniform_region();
        Self {
            shared,
            gpu_id,
            base,
            uniform: Vec::new(),
            encoder: shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-minimax3"),
                }),
            dispatches: 0,
            error: None,
        }
    }

    fn dispatch(
        &mut self,
        entry: &'static str,
        params: &Params,
        buffers: [&wgpu::Buffer; 8],
        grid: (u32, u32, u32),
    ) {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return;
        }
        if self.error.is_some() {
            return;
        }
        let stride = self.shared.uniform_stride as usize;
        let slot = self.uniform.len();
        if slot + stride > BATCH_UNIFORM_SLOTS * stride {
            self.error = Some(format!(
                "minimax3 gpu: batch dispatch budget exceeded at '{entry}' ({} dispatches; max {BATCH_UNIFORM_SLOTS})",
                self.dispatches
            ));
            return;
        }
        self.uniform.extend_from_slice(bytemuck::bytes_of(params));
        self.uniform.resize(slot + stride, 0);
        let bg = self.shared.bind_group_for(self.gpu_id, buffers);
        let offset = (self.base + slot as u64) as u32;
        let pipeline = self
            .shared
            .pipes
            .get(entry)
            .unwrap_or_else(|| panic!("minimax3 gpu: missing pipeline '{entry}'"));
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-minimax3"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg.as_ref(), &[offset]);
            pass.dispatch_workgroups(grid.0, grid.1, grid.2);
        }
        self.dispatches += 1;
    }

    /// Buffer copy recorded in command order (after earlier dispatches and
    /// before later ones within this batch).
    fn copy_buffer(
        &mut self,
        src: &wgpu::Buffer,
        src_off: u64,
        dst: &wgpu::Buffer,
        dst_off: u64,
        size: u64,
    ) {
        if size > 0 {
            self.encoder
                .copy_buffer_to_buffer(src, src_off, dst, dst_off, size);
        }
    }

    fn copy_buffer_pre(
        &mut self,
        src: &wgpu::Buffer,
        src_off: u64,
        dst: &wgpu::Buffer,
        dst_off: u64,
        size: u64,
    ) {
        self.copy_buffer(src, src_off, dst, dst_off, size);
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv(
        &mut self,
        kind: GpuKind,
        weight: &wgpu::Buffer,
        w_off: u32,
        rows: usize,
        cols: usize,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
    ) {
        let mut p = Params::zero();
        p.rows = rows as u32;
        p.cols = cols as u32;
        p.off_a = w_off;
        p.off_b = x_off;
        p.off_c = y_off;
        let d = &self.shared.dummy;
        let gx = rows.min(65535) as u32;
        let gy = rows.div_ceil(65535) as u32;
        self.dispatch(
            kind.gemv_entry(),
            &p,
            [weight, x_buf, y_buf, d, d, d, d, d],
            (gx, gy, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn embed(
        &mut self,
        kind: GpuKind,
        weight: &wgpu::Buffer,
        w_off: u32,
        token: u32,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        hidden: usize,
    ) {
        let mut p = Params::zero();
        p.cols = hidden as u32;
        p.off_a = w_off;
        p.off_b = x_off;
        p.k_a = token;
        let d = &self.shared.dummy;
        let grid = match kind {
            GpuKind::F32 => ((hidden.div_ceil(256)) as u32, 1, 1),
            _ => ((hidden / 256) as u32, 1, 1),
        };
        self.dispatch(
            kind.embed_entry(),
            &p,
            [weight, x_buf, d, d, d, d, d, d],
            grid,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_rows(
        &mut self,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        aux_buf: &wgpu::Buffer,
        w_off: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        rows: usize,
        cols: usize,
        eps: f32,
    ) {
        let mut p = Params::zero();
        p.rows = rows as u32;
        p.cols = cols as u32;
        p.off_a = x_off;
        p.off_b = w_off;
        p.off_c = y_off;
        p.f_a = eps;
        let d = &self.shared.dummy;
        self.dispatch(
            "rmsnorm_rows",
            &p,
            [d, x_buf, y_buf, aux_buf, d, d, d, d],
            (rows as u32, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn swiglu(
        &mut self,
        gate_buf: &wgpu::Buffer,
        gate_off: u32,
        up_buf: &wgpu::Buffer,
        up_off: u32,
        out_buf: &wgpu::Buffer,
        out_off: u32,
        count: usize,
    ) {
        let mut p = Params::zero();
        p.cols = count as u32;
        p.off_a = gate_off;
        p.off_b = up_off;
        p.off_c = out_off;
        let d = &self.shared.dummy;
        self.dispatch(
            "swiglu_oai",
            &p,
            [d, gate_buf, up_buf, out_buf, d, d, d, d],
            (count.div_ceil(256) as u32, 1, 1),
        );
    }

    fn add_inplace(
        &mut self,
        dst_buf: &wgpu::Buffer,
        dst_off: u32,
        src_buf: &wgpu::Buffer,
        src_off: u32,
        count: usize,
    ) {
        let mut p = Params::zero();
        p.cols = count as u32;
        p.off_a = dst_off;
        p.off_b = src_off;
        let d = &self.shared.dummy;
        self.dispatch(
            "add_inplace",
            &p,
            [dst_buf, src_buf, d, d, d, d, d, d],
            (count.div_ceil(256) as u32, 1, 1),
        );
    }

    fn copy_words_kernel(
        &mut self,
        dst_buf: &wgpu::Buffer,
        dst_off: u32,
        src_buf: &wgpu::Buffer,
        src_off: u32,
        words: usize,
    ) {
        let mut p = Params::zero();
        p.cols = words as u32;
        p.off_a = dst_off;
        p.off_b = src_off;
        let d = &self.shared.dummy;
        self.dispatch(
            "copy_words",
            &p,
            [dst_buf, src_buf, d, d, d, d, d, d],
            (words.div_ceil(256) as u32, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_f32(
        &mut self,
        data_buf: &wgpu::Buffer,
        data_off: u32,
        aux_buf: &wgpu::Buffer,
        inv_off: u32,
        rows: usize,
        cols: usize,
        rope_dim: usize,
        pos: usize,
    ) {
        let mut p = Params::zero();
        p.rows = rows as u32;
        p.cols = cols as u32;
        p.pos = pos as u32;
        p.off_a = data_off;
        p.off_b = inv_off;
        p.k_a = rope_dim as u32;
        let d = &self.shared.dummy;
        let total = rows.saturating_mul(rope_dim / 2);
        self.dispatch(
            "rope_f32",
            &p,
            [d, data_buf, d, aux_buf, d, d, d, d],
            (total.div_ceil(64) as u32, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn kv_store_f16(
        &mut self,
        state_buf: &wgpu::Buffer,
        k_base: u32,
        v_base: u32,
        k_buf: &wgpu::Buffer,
        k_off: u32,
        v_buf: &wgpu::Buffer,
        v_off: u32,
        kv_dim: usize,
        pos: usize,
    ) {
        let mut p = Params::zero();
        p.cols = kv_dim as u32;
        p.pos = pos as u32;
        p.off_a = k_base;
        p.off_b = v_base;
        p.off_c = k_off;
        p.off_d = v_off;
        let d = &self.shared.dummy;
        self.dispatch(
            "kv_store_f16",
            &p,
            [state_buf, k_buf, v_buf, d, d, d, d, d],
            ((kv_dim / 2).div_ceil(256) as u32, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer_scores(
        &mut self,
        state_buf: &wgpu::Buffer,
        idx_base: u32,
        iq_buf: &wgpu::Buffer,
        iq_off: u32,
        out_buf: &wgpu::Buffer,
        out_off: u32,
        heads: usize,
        idim: usize,
        max_blocks: usize,
        block_size: usize,
        num_blocks: usize,
        pos: usize,
    ) {
        let mut p = Params::zero();
        p.rows = heads as u32;
        p.cols = idim as u32;
        p.pos = pos as u32;
        p.off_a = idx_base;
        p.off_b = iq_off;
        p.off_c = out_off;
        p.k_a = max_blocks as u32;
        p.k_b = block_size as u32;
        p.n_a = num_blocks as u32;
        let d = &self.shared.dummy;
        self.dispatch(
            "indexer_scores",
            &p,
            [state_buf, iq_buf, out_buf, d, d, d, d, d],
            (num_blocks as u32, heads as u32, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer_select(
        &mut self,
        scores_buf: &wgpu::Buffer,
        scores_off: u32,
        sel_buf: &wgpu::Buffer,
        sel_off: u32,
        scratch_buf: &wgpu::Buffer,
        scratch_off: u32,
        heads: usize,
        topk: usize,
        stride: usize,
        num_blocks: usize,
        local_blocks: usize,
        q_block: usize,
    ) {
        let mut p = Params::zero();
        p.rows = heads as u32;
        p.off_a = scores_off;
        p.off_b = sel_off;
        p.off_c = scratch_off;
        p.k_a = topk as u32;
        p.k_b = stride as u32;
        p.n_a = num_blocks as u32;
        p.n_b = local_blocks as u32;
        p.k_c = q_block as u32;
        let d = &self.shared.dummy;
        self.dispatch(
            "indexer_select",
            &p,
            [scores_buf, sel_buf, scratch_buf, d, d, d, d, d],
            (heads as u32, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn msa_attention(
        &mut self,
        state_buf: &wgpu::Buffer,
        k_base: u32,
        v_base: u32,
        q_buf: &wgpu::Buffer,
        q_off: u32,
        sel_buf: &wgpu::Buffer,
        sel_off: u32,
        scores_buf: &wgpu::Buffer,
        scores_off: u32,
        out_buf: &wgpu::Buffer,
        out_off: u32,
        n_head: usize,
        hd: usize,
        n_kv: usize,
        block_size: usize,
        topk: usize,
        max_att: usize,
        pos: usize,
        scale: f32,
    ) {
        let mut p = Params::zero();
        p.rows = n_head as u32;
        p.cols = hd as u32;
        p.pos = pos as u32;
        p.off_a = k_base;
        p.off_b = v_base;
        p.off_c = sel_off;
        p.off_d = q_off;
        p.off_e = scores_off;
        p.off_f = out_off;
        p.f_a = scale;
        p.k_a = n_kv as u32;
        p.k_b = block_size as u32;
        p.k_c = topk as u32;
        p.k_d = max_att as u32;
        let d = &self.shared.dummy;
        let bufs = [state_buf, q_buf, sel_buf, scores_buf, out_buf, d, d, d];
        self.dispatch("msa_attention_scores", &p, bufs, (n_head as u32, 1, 1));
        self.dispatch("msa_attention_values", &p, bufs, (n_head as u32, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route(
        &mut self,
        logits_buf: &wgpu::Buffer,
        logits_off: u32,
        bias_buf: &wgpu::Buffer,
        bias_off: u32,
        out_buf: &wgpu::Buffer,
        ids_off: u32,
        weights_off: u32,
        scratch_buf: &wgpu::Buffer,
        probs_off: u32,
        scores_off: u32,
        n_expert: usize,
        topk: usize,
        scale: f32,
    ) {
        let mut p = Params::zero();
        p.cols = n_expert as u32;
        p.off_a = logits_off;
        p.off_b = bias_off;
        p.off_c = ids_off;
        p.off_d = weights_off;
        p.off_e = probs_off;
        p.off_f = scores_off;
        p.f_a = scale;
        p.k_a = topk as u32;
        let d = &self.shared.dummy;
        self.dispatch(
            "moe_route",
            &p,
            [logits_buf, bias_buf, out_buf, scratch_buf, d, d, d, d],
            (1, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn experts_gate_up(
        &mut self,
        kind: GpuKind,
        active_buf: &wgpu::Buffer,
        slot_bytes: u32,
        gate_off: u32,
        up_off: u32,
        rows: usize,
        cols: usize,
        ranks: usize,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        out_buf: &wgpu::Buffer,
        out_off: u32,
    ) {
        let mut p = Params::zero();
        p.rows = rows as u32;
        p.cols = cols as u32;
        p.n_a = ranks as u32;
        p.n_b = slot_bytes;
        p.off_a = gate_off;
        p.off_b = up_off;
        p.off_c = x_off;
        p.off_d = out_off;
        p.k_a = ranks as u32;
        let d = &self.shared.dummy;
        self.dispatch(
            kind.expert_gate_up_entry(),
            &p,
            [active_buf, x_buf, out_buf, d, d, d, d, d],
            (rows as u32, ranks as u32, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn experts_down(
        &mut self,
        kind: GpuKind,
        active_buf: &wgpu::Buffer,
        slot_bytes: u32,
        down_off: u32,
        rows: usize,
        cols: usize,
        ranks: usize,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        out_buf: &wgpu::Buffer,
        out_off: u32,
    ) {
        let mut p = Params::zero();
        p.rows = rows as u32;
        p.cols = cols as u32;
        p.n_a = ranks as u32;
        p.n_b = slot_bytes;
        p.off_a = down_off;
        p.off_b = x_off;
        p.off_c = out_off;
        p.k_a = ranks as u32;
        let d = &self.shared.dummy;
        self.dispatch(
            kind.expert_down_entry(),
            &p,
            [active_buf, x_buf, out_buf, d, d, d, d, d],
            (rows as u32, ranks as u32, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn combine_moe(
        &mut self,
        down_buf: &wgpu::Buffer,
        down_off: u32,
        weights_buf: &wgpu::Buffer,
        weights_off: u32,
        shared_buf: &wgpu::Buffer,
        shared_off: u32,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        hidden: usize,
        ranks: usize,
    ) {
        let mut p = Params::zero();
        p.cols = hidden as u32;
        p.off_a = down_off;
        p.off_b = weights_off;
        p.off_c = shared_off;
        p.off_d = x_off;
        p.k_a = ranks as u32;
        let d = &self.shared.dummy;
        self.dispatch(
            "combine_moe",
            &p,
            [down_buf, weights_buf, shared_buf, x_buf, d, d, d, d],
            (hidden.div_ceil(256) as u32, 1, 1),
        );
    }

    fn submit(&mut self) -> Result<(), EngineError> {
        if let Some(error) = self.error.take() {
            self.uniform.clear();
            self.dispatches = 0;
            self.encoder =
                self.shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-minimax3"),
                    });
            self.base = self.shared.reserve_uniform_region();
            return Err(EngineError::Inference(error));
        }
        if !self.uniform.is_empty() {
            self.shared
                .queue
                .write_buffer(&self.shared.uniform_arena, self.base, &self.uniform);
        }
        let encoder = std::mem::replace(
            &mut self.encoder,
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-minimax3"),
                }),
        );
        let cm = encoder.finish();
        self.shared.queue.submit(Some(cm));
        self.uniform.clear();
        self.dispatches = 0;
        self.base = self.shared.reserve_uniform_region();
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Sequence-slot runner
// ---------------------------------------------------------------------------

pub struct MinimaxM3GpuRunner {
    gpu_id: u64,
    shared: Arc<MinimaxM3GpuShared>,
    capacity: usize,
    pos: usize,
    logits: Vec<f32>,
    tail: Option<MinimaxM3TailRunner>,
    scratch: wgpu::Buffer,
    state: Vec<wgpu::Buffer>,
    active: wgpu::Buffer,
    staging: wgpu::Buffer,
    route_rb: wgpu::Buffer,
    logits_rb: wgpu::Buffer,
    hidden_rb: wgpu::Buffer,
    debug_fail_router_readback: bool,
    debug_fail_hidden_readback: bool,
}

impl Drop for MinimaxM3GpuRunner {
    fn drop(&mut self) {
        if let Ok(mut cache) = self.shared.bg_cache.lock() {
            cache.retain(|key, _| key[0] != self.gpu_id as usize);
        }
    }
}

impl MinimaxM3GpuRunner {
    pub fn config(&self) -> &MinimaxM3Config {
        self.shared.config()
    }

    pub fn summary(&self) -> MinimaxM3GpuSummary {
        self.shared.summary()
    }

    pub fn label(&self) -> String {
        self.shared.label()
    }

    pub fn gpu_layers(&self) -> usize {
        self.shared.gpu_layers
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F16
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f16+f32"
    }

    /// Total per-slot state bytes (GPU layers + CPU tail layers).
    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        state_layer_bytes(&self.shared.cfg, capacity)
            .map(|per_layer| per_layer.saturating_mul(self.shared.cfg.n_layer))
            .unwrap_or(usize::MAX)
    }

    pub fn kv_bytes(&self) -> usize {
        self.state_bytes_at(self.capacity)
    }

    pub fn kv_bytes_gpu(&self) -> usize {
        state_layer_bytes(&self.shared.cfg, self.capacity)
            .map(|per_layer| per_layer.saturating_mul(self.shared.gpu_layers))
            .unwrap_or(usize::MAX)
    }

    pub fn kv_bytes_cpu(&self) -> usize {
        let full = self.shared.cfg.n_layer;
        state_layer_bytes(&self.shared.cfg, self.capacity)
            .map(|per_layer| per_layer.saturating_mul(full - self.shared.gpu_layers))
            .unwrap_or(usize::MAX)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn expert_cache_stats(&self) -> MinimaxM3GpuStats {
        self.shared.stats()
    }

    /// Test hooks: inject clean failures at the router/hidden readbacks.
    #[doc(hidden)]
    pub fn debug_arm_readback_failure(&mut self) {
        self.debug_fail_router_readback = true;
    }

    #[doc(hidden)]
    pub fn debug_arm_hidden_readback_failure(&mut self) {
        self.debug_fail_hidden_readback = true;
    }

    #[doc(hidden)]
    pub fn debug_arm_staging_failure(&self) {
        self.shared.debug_arm_staging_failure();
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        if let Some(tail) = &mut self.tail {
            tail.reset();
        }
    }

    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Inference(format!(
                "minimaxm3 gpu rewind position {pos} exceeds current position {}",
                self.pos
            )));
        }
        if let Some(tail) = &mut self.tail {
            if tail.position() < pos {
                return Err(EngineError::Inference(format!(
                    "minimaxm3 hybrid tail is at position {} but rewind requested {pos}",
                    tail.position()
                )));
            }
            tail.rewind(pos)?;
        }
        self.pos = pos;
        Ok(())
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if token as usize >= self.shared.cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "minimaxm3 gpu position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        self.forward_one(token, pos, true)?;
        Ok(&self.logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "minimaxm3 gpu position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(EngineError::Inference(
                    "minimaxm3 gpu prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("minimaxm3 gpu position overflow".into()))?;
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
        for (i, &token) in tokens.iter().enumerate() {
            let want = need_last_logits && i + 1 == tokens.len();
            if let Err(err) = self.forward_one(token, start_pos + i, want) {
                // Roll both tiers back to the start of the failed prefill call.
                self.pos = start_pos;
                if let Some(tail) = &mut self.tail {
                    let _ = tail.rewind(start_pos);
                }
                return Err(err);
            }
        }
        if need_last_logits {
            Ok(Some(self.logits.clone()))
        } else {
            Ok(None)
        }
    }

    fn read_f32_from_rb(
        &self,
        rb: &wgpu::Buffer,
        count: usize,
        what: &str,
    ) -> Result<Vec<f32>, EngineError> {
        let len = count
            .checked_mul(4)
            .ok_or_else(|| gpu_err("readback size overflow"))?;
        let bytes = crate::gpu_headless::read_mapped_buffer(&self.shared.device, rb, len)
            .map_err(|e| gpu_err(format!("{what} readback failed: {e}")))?;
        let mut out = vec![0.0f32; count];
        for (i, slot) in out.iter_mut().enumerate() {
            let b = &bytes[i * 4..i * 4 + 4];
            *slot = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        Ok(out)
    }

    fn forward_one(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let hidden = cfg.n_embd;
        let kv_dim = cfg.kv_dim();
        let idim = cfg.indexer_head_dim;
        let hd = cfg.head_dim;
        let hd_f = hd as f32;
        let eps = cfg.rms_eps;
        let rope_dim = cfg.rope_dim;
        let so = shared.scratch_layout;
        let topk = cfg.n_expert_used.max(1);
        let head_scale = 1.0 / hd_f.sqrt();
        let n_blocks = pos / cfg.indexer_block_size + 1;
        let q_block = pos / cfg.indexer_block_size;
        let x_off = so.byte(so.x);
        let hn_off = so.byte(so.hn);
        let q_raw_off = so.byte(so.q_raw);
        let q_norm_off = so.byte(so.q_norm);
        let k_raw_off = so.byte(so.k_raw);
        let k_norm_off = so.byte(so.k_norm);
        let v_raw_off = so.byte(so.v_raw);
        let iq_raw_off = so.byte(so.iq_raw);
        let iq_off = so.byte(so.iq);
        let ik_raw_off = so.byte(so.ik_raw);
        let ik_off = so.byte(so.ik);
        let attn_out_off = so.byte(so.attn_out);
        let ao_off = so.byte(so.ao);
        let h2_off = so.byte(so.h2);
        let gate_off_b = so.byte(so.gate);
        let up_off_b = so.byte(so.up);
        let proj_out_off = so.byte(so.proj_out);
        let router_off = so.byte(so.router);
        let route_ids_off = so.byte(so.route_ids);
        let route_weights_off = so.byte(so.route_weights);
        let route_probs_off = so.byte(so.route_probs);
        let route_scores_off = so.byte(so.route_scores);
        let shared_out_off = so.byte(so.shared_out);
        let moe_act_off = so.byte(so.moe_act);
        let moe_tmp_off = so.byte(so.moe_tmp);
        let block_scores_off = so.byte(so.block_scores);
        let sel_off = so.byte(so.sel);
        let sel_scratch_off = so.byte(so.sel_scratch);
        let attn_scores_off = so.byte(so.attn_scores);
        let normed_off = so.byte(so.normed);
        let logits_off = so.byte(so.logits);

        let mut batch = Batch::new(&shared, self.gpu_id);
        // 1. Token embedding row.
        batch.embed(
            shared.embed.mat.kind,
            &shared.embed.buf,
            shared.embed.mat.off,
            token,
            &self.scratch,
            x_off,
            hidden,
        );

        for layer in 0..shared.gpu_layers {
            let lw = &shared.layers[layer];
            let state = &self.state[layer];
            let k_base = 0u32;
            let v_base = shared.kv_region_bytes as u32;
            let idx_base = (shared.kv_region_bytes as u32).saturating_mul(2);
            // Attention norm + projections.
            batch.rmsnorm_rows(
                &self.scratch,
                x_off,
                &shared.aux,
                lw.aux.attn_norm,
                &self.scratch,
                hn_off,
                1,
                hidden,
                eps,
            );
            batch.gemv(
                lw.attn_q.kind,
                &lw.buf,
                lw.attn_q.off,
                lw.attn_q.rows,
                lw.attn_q.cols,
                &self.scratch,
                hn_off,
                &self.scratch,
                q_raw_off,
            );
            batch.gemv(
                lw.attn_k.kind,
                &lw.buf,
                lw.attn_k.off,
                lw.attn_k.rows,
                lw.attn_k.cols,
                &self.scratch,
                hn_off,
                &self.scratch,
                k_raw_off,
            );
            batch.gemv(
                lw.attn_v.kind,
                &lw.buf,
                lw.attn_v.off,
                lw.attn_v.rows,
                lw.attn_v.cols,
                &self.scratch,
                hn_off,
                &self.scratch,
                v_raw_off,
            );
            batch.gemv(
                lw.idx_q.kind,
                &lw.buf,
                lw.idx_q.off,
                lw.idx_q.rows,
                lw.idx_q.cols,
                &self.scratch,
                hn_off,
                &self.scratch,
                iq_raw_off,
            );
            batch.gemv(
                lw.idx_k.kind,
                &lw.buf,
                lw.idx_k.off,
                lw.idx_k.rows,
                lw.idx_k.cols,
                &self.scratch,
                hn_off,
                &self.scratch,
                ik_raw_off,
            );
            // Per-head norms + partial RoPE.
            batch.rmsnorm_rows(
                &self.scratch,
                q_raw_off,
                &shared.aux,
                lw.aux.q_norm,
                &self.scratch,
                q_norm_off,
                cfg.n_head,
                hd,
                eps,
            );
            batch.rope_f32(
                &self.scratch,
                q_norm_off,
                &shared.aux,
                shared.inv_freq_off,
                cfg.n_head,
                hd,
                rope_dim,
                pos,
            );
            batch.rmsnorm_rows(
                &self.scratch,
                k_raw_off,
                &shared.aux,
                lw.aux.k_norm,
                &self.scratch,
                k_norm_off,
                cfg.n_head_kv,
                hd,
                eps,
            );
            batch.rope_f32(
                &self.scratch,
                k_norm_off,
                &shared.aux,
                shared.inv_freq_off,
                cfg.n_head_kv,
                hd,
                rope_dim,
                pos,
            );
            batch.rmsnorm_rows(
                &self.scratch,
                iq_raw_off,
                &shared.aux,
                lw.aux.idx_q_norm,
                &self.scratch,
                iq_off,
                cfg.indexer_heads,
                idim,
                eps,
            );
            batch.rope_f32(
                &self.scratch,
                iq_off,
                &shared.aux,
                shared.inv_freq_off,
                cfg.indexer_heads,
                idim,
                rope_dim,
                pos,
            );
            batch.rmsnorm_rows(
                &self.scratch,
                ik_raw_off,
                &shared.aux,
                lw.aux.idx_k_norm,
                &self.scratch,
                ik_off,
                1,
                idim,
                eps,
            );
            batch.rope_f32(
                &self.scratch,
                ik_off,
                &shared.aux,
                shared.inv_freq_off,
                1,
                idim,
                rope_dim,
                pos,
            );
            // Store indexer key and f16 K/V state at pos.
            let idx_word_off = idx_base + (pos * idim * 4) as u32;
            batch.copy_words_kernel(state, idx_word_off, &self.scratch, ik_off, idim);
            batch.kv_store_f16(
                state,
                k_base,
                v_base,
                &self.scratch,
                k_norm_off,
                &self.scratch,
                v_raw_off,
                kv_dim,
                pos,
            );
            // MSA indexer scoring/selection + sparse attention.
            batch.indexer_scores(
                state,
                idx_base,
                &self.scratch,
                iq_off,
                &self.scratch,
                block_scores_off,
                cfg.indexer_heads,
                idim,
                so.max_blocks,
                cfg.indexer_block_size,
                n_blocks,
                pos,
            );
            batch.indexer_select(
                &self.scratch,
                block_scores_off,
                &self.scratch,
                sel_off,
                &self.scratch,
                sel_scratch_off,
                cfg.indexer_heads,
                cfg.indexer_top_k,
                so.max_blocks,
                n_blocks,
                cfg.indexer_local_blocks,
                q_block,
            );
            batch.msa_attention(
                state,
                k_base,
                v_base,
                &self.scratch,
                q_norm_off,
                &self.scratch,
                sel_off,
                &self.scratch,
                attn_scores_off,
                &self.scratch,
                attn_out_off,
                cfg.n_head,
                hd,
                cfg.n_head_kv,
                cfg.indexer_block_size,
                cfg.indexer_top_k,
                so.max_att,
                pos,
                head_scale,
            );
            batch.gemv(
                lw.attn_out.kind,
                &lw.buf,
                lw.attn_out.off,
                lw.attn_out.rows,
                lw.attn_out.cols,
                &self.scratch,
                attn_out_off,
                &self.scratch,
                ao_off,
            );
            batch.add_inplace(&self.scratch, x_off, &self.scratch, ao_off, hidden);
            // FFN norm.
            batch.rmsnorm_rows(
                &self.scratch,
                x_off,
                &shared.aux,
                lw.aux.ffn_norm,
                &self.scratch,
                h2_off,
                1,
                hidden,
                eps,
            );
            if let Some(dense) = &lw.dense {
                batch.gemv(
                    dense.gate.kind,
                    &lw.buf,
                    dense.gate.off,
                    dense.gate.rows,
                    dense.gate.cols,
                    &self.scratch,
                    h2_off,
                    &self.scratch,
                    gate_off_b,
                );
                batch.gemv(
                    dense.up.kind,
                    &lw.buf,
                    dense.up.off,
                    dense.up.rows,
                    dense.up.cols,
                    &self.scratch,
                    h2_off,
                    &self.scratch,
                    up_off_b,
                );
                batch.swiglu(
                    &self.scratch,
                    gate_off_b,
                    &self.scratch,
                    up_off_b,
                    &self.scratch,
                    gate_off_b,
                    cfg.n_ff,
                );
                batch.gemv(
                    dense.down.kind,
                    &lw.buf,
                    dense.down.off,
                    dense.down.rows,
                    dense.down.cols,
                    &self.scratch,
                    gate_off_b,
                    &self.scratch,
                    proj_out_off,
                );
                batch.add_inplace(&self.scratch, x_off, &self.scratch, proj_out_off, hidden);
            } else if let Some(moe) = &lw.moe {
                // Router logits + shared expert (independent of routing).
                batch.gemv(
                    moe.router.kind,
                    &lw.buf,
                    moe.router.off,
                    moe.router.rows,
                    moe.router.cols,
                    &self.scratch,
                    h2_off,
                    &self.scratch,
                    router_off,
                );
                batch.gemv(
                    moe.shexp_gate.kind,
                    &lw.buf,
                    moe.shexp_gate.off,
                    moe.shexp_gate.rows,
                    moe.shexp_gate.cols,
                    &self.scratch,
                    h2_off,
                    &self.scratch,
                    gate_off_b,
                );
                batch.gemv(
                    moe.shexp_up.kind,
                    &lw.buf,
                    moe.shexp_up.off,
                    moe.shexp_up.rows,
                    moe.shexp_up.cols,
                    &self.scratch,
                    h2_off,
                    &self.scratch,
                    up_off_b,
                );
                batch.swiglu(
                    &self.scratch,
                    gate_off_b,
                    &self.scratch,
                    up_off_b,
                    &self.scratch,
                    gate_off_b,
                    cfg.n_ff_expert,
                );
                batch.gemv(
                    moe.shexp_down.kind,
                    &lw.buf,
                    moe.shexp_down.off,
                    moe.shexp_down.rows,
                    moe.shexp_down.cols,
                    &self.scratch,
                    gate_off_b,
                    &self.scratch,
                    shared_out_off,
                );
                let bias_off = lw.aux.router_bias.ok_or_else(|| {
                    gpu_err(format!("layer {layer} has no router selection bias"))
                })?;
                batch.moe_route(
                    &self.scratch,
                    router_off,
                    &shared.aux,
                    bias_off,
                    &self.scratch,
                    route_ids_off,
                    route_weights_off,
                    &self.scratch,
                    route_probs_off,
                    route_scores_off,
                    cfg.n_expert,
                    topk,
                    cfg.expert_weights_scale,
                );
                let route_bytes = (topk * 4) as u64;
                batch.copy_buffer(
                    &self.scratch,
                    route_ids_off as u64,
                    &self.route_rb,
                    0,
                    route_bytes,
                );
                batch.copy_buffer(
                    &self.scratch,
                    route_weights_off as u64,
                    &self.route_rb,
                    route_bytes,
                    route_bytes,
                );
                batch.submit()?;
                if self.debug_fail_router_readback {
                    self.debug_fail_router_readback = false;
                    return Err(gpu_err("injected router readback failure"));
                }
                let rb_len = topk * 8;
                let bytes =
                    crate::gpu_headless::read_mapped_buffer(&shared.device, &self.route_rb, rb_len)
                        .map_err(|e| gpu_err(format!("router readback failed: {e}")))?;
                let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(topk);
                for r in 0..topk {
                    let b = &bytes[r * 4..r * 4 + 4];
                    let id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    let wb = &bytes[topk * 4 + r * 4..topk * 4 + r * 4 + 4];
                    let w = f32::from_le_bytes([wb[0], wb[1], wb[2], wb[3]]);
                    pairs.push((id, w));
                }
                pairs.sort_by_key(|&(id, _)| id);
                // Reject impossible routes defensively.
                for &(id, _) in &pairs {
                    if id as usize >= cfg.n_expert {
                        return Err(gpu_err(format!(
                            "router returned out-of-range expert id {id}"
                        )));
                    }
                }
                let sorted_w: Vec<f32> = pairs.iter().map(|&(_, w)| w).collect();
                shared.queue.write_buffer(
                    &self.scratch,
                    route_weights_off as u64,
                    bytemuck::cast_slice(&sorted_w),
                );
                let all_cached = pairs.iter().all(|&(id, _)| {
                    shared
                        .host_cache
                        .contains((layer as u64) * (cfg.n_expert as u64) + id as u64)
                });
                let host_slots: Vec<Arc<Vec<u8>>> =
                    if shared.fast_path == MoeFastPath::Auto && pairs.len() > 1 && !all_cached {
                        use rayon::prelude::*;
                        pairs
                            .par_iter()
                            .map(|&(id, _)| shared.load_expert_slot(layer, id as usize))
                            .collect::<Result<Vec<_>, EngineError>>()?
                    } else {
                        let mut slots = Vec::with_capacity(topk);
                        for &(id, _) in &pairs {
                            slots.push(shared.load_expert_slot(layer, id as usize)?);
                        }
                        slots
                    };
                let el = moe.experts;
                {
                    let mut cache = shared.cache.lock().unwrap_or_else(|p| p.into_inner());
                    let ranks = pairs.len();
                    let copy_len = el.layer_slot_bytes as u64;
                    let mut hit_globals: Vec<Option<u32>> = Vec::with_capacity(ranks);
                    let mut any_miss = false;
                    for &(id, _) in &pairs {
                        let key = (layer as u32) * (cfg.n_expert as u32) + id;
                        let hit = cache.touch_hit(key);
                        if hit.is_none() {
                            any_miss = true;
                        }
                        hit_globals.push(hit);
                    }
                    if any_miss {
                        map_write_buffer(&shared.device, &self.staging)?;
                        let copy_result: Result<(), EngineError> = {
                            let mut view = self.staging.slice(..).get_mapped_range_mut();
                            let bytes: &mut [u8] = &mut view;
                            let slot_stride = shared.slot_bytes as usize;
                            let len = copy_len as usize;
                            let bad = if shared.fast_path == MoeFastPath::Auto && ranks > 1 {
                                use rayon::prelude::*;
                                let mut bad = false;
                                let slot_slices: Vec<&mut [u8]> =
                                    bytes.chunks_mut(slot_stride).take(ranks).collect();
                                if slot_slices
                                    .into_par_iter()
                                    .enumerate()
                                    .try_for_each(|(rank, dst)| -> Result<(), ()> {
                                        if hit_globals[rank].is_some() {
                                            return Ok(());
                                        }
                                        if dst.len() < len || host_slots[rank].len() != len {
                                            return Err(());
                                        }
                                        dst[..len].copy_from_slice(&host_slots[rank]);
                                        Ok(())
                                    })
                                    .is_err()
                                {
                                    bad = true;
                                }
                                bad
                            } else {
                                let mut bad = false;
                                for (rank, hit) in hit_globals.iter().enumerate() {
                                    if hit.is_some() {
                                        continue;
                                    }
                                    let off = rank * slot_stride;
                                    if off
                                        .checked_add(len)
                                        .map(|end| end > bytes.len())
                                        .unwrap_or(true)
                                        || host_slots[rank].len() != len
                                    {
                                        bad = true;
                                        break;
                                    }
                                    bytes[off..off + len].copy_from_slice(&host_slots[rank]);
                                }
                                bad
                            };
                            if bad {
                                Err(gpu_err("expert staging slice mismatch"))
                            } else {
                                Ok(())
                            }
                        };
                        self.staging.unmap();
                        copy_result?;
                    }
                    let mut ebatch = Batch::new(&shared, self.gpu_id);
                    // Copy cache hits into active first, before any miss may
                    // evict and overwrite an older shard slot in this batch.
                    for (rank, &hit) in hit_globals.iter().enumerate() {
                        if let Some(global) = hit {
                            let (shard, soff) = cache.location(global);
                            let shard_buf = &cache.shard_bufs[shard];
                            let rank_off = rank as u64 * shared.slot_bytes;
                            ebatch.copy_buffer_pre(
                                shard_buf,
                                soff,
                                &self.active,
                                rank_off,
                                copy_len,
                            );
                        }
                    }
                    for (rank, &(id, _)) in pairs.iter().enumerate() {
                        if hit_globals[rank].is_some() {
                            continue;
                        }
                        let key = (layer as u32) * (cfg.n_expert as u32) + id;
                        let rank_off = rank as u64 * shared.slot_bytes;
                        ebatch.copy_buffer_pre(
                            &self.staging,
                            rank_off,
                            &self.active,
                            rank_off,
                            copy_len,
                        );
                        if let Some(global) = cache.commit_miss(key) {
                            let (shard, soff) = cache.location(global);
                            let shard_buf = &cache.shard_bufs[shard];
                            ebatch.copy_buffer_pre(
                                &self.active,
                                rank_off,
                                shard_buf,
                                soff,
                                copy_len,
                            );
                        }
                        cache.on_upload(copy_len);
                    }
                    ebatch.experts_gate_up(
                        el.gate.kind,
                        &self.active,
                        shared.slot_bytes as u32,
                        el.gate_off,
                        el.up_off,
                        cfg.n_ff_expert,
                        hidden,
                        ranks,
                        &self.scratch,
                        h2_off,
                        &self.scratch,
                        moe_act_off,
                    );
                    ebatch.experts_down(
                        el.down.kind,
                        &self.active,
                        shared.slot_bytes as u32,
                        el.down_off,
                        hidden,
                        cfg.n_ff_expert,
                        ranks,
                        &self.scratch,
                        moe_act_off,
                        &self.scratch,
                        moe_tmp_off,
                    );
                    ebatch.combine_moe(
                        &self.scratch,
                        moe_tmp_off,
                        &self.scratch,
                        route_weights_off,
                        &self.scratch,
                        shared_out_off,
                        &self.scratch,
                        x_off,
                        hidden,
                        ranks,
                    );
                    let submit_res = ebatch.submit();
                    if submit_res.is_err() {
                        cache.invalidate();
                    }
                    submit_res?;
                }
            } else {
                return Err(gpu_err(format!(
                    "layer {layer} has neither dense MLP nor MoE weights"
                )));
            }
        }

        if let Some(tail) = self.tail.as_mut() {
            // Hybrid: hand the residual stream to the CPU tail.
            let hidden_bytes = (hidden * 4) as u64;
            batch.copy_buffer(
                &self.scratch,
                x_off as u64,
                &self.hidden_rb,
                0,
                hidden_bytes,
            );
            batch.submit()?;
            if self.debug_fail_hidden_readback {
                self.debug_fail_hidden_readback = false;
                return Err(gpu_err("injected hidden readback failure"));
            }
            let bytes = crate::gpu_headless::read_mapped_buffer(
                &shared.device,
                &self.hidden_rb,
                hidden_bytes as usize,
            )
            .map_err(|e| gpu_err(format!("hidden readback failed: {e}")))?;
            if bytes.len() != hidden_bytes as usize {
                return Err(gpu_err("hidden readback size mismatch"));
            }
            let mut hidden_vec = vec![0.0f32; hidden];
            for (i, slot) in hidden_vec.iter_mut().enumerate() {
                let b = &bytes[i * 4..i * 4 + 4];
                *slot = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            let tail_logits = {
                let out = tail.forward_from_hidden(&hidden_vec, pos, need_logits)?;
                out.map(|s| s.to_vec())
            };
            if let Some(l) = tail_logits {
                if l.len() != self.logits.len() {
                    return Err(gpu_err("tail logits size mismatch"));
                }
                self.logits.copy_from_slice(&l);
            }
            self.pos = pos + 1;
            return Ok(());
        }

        // Full GPU: optional output norm + untied head.
        if need_logits {
            batch.rmsnorm_rows(
                &self.scratch,
                x_off,
                &shared.aux,
                shared.output_norm_off,
                &self.scratch,
                normed_off,
                1,
                hidden,
                eps,
            );
            let head = shared
                .output
                .as_ref()
                .ok_or_else(|| gpu_err("full GPU runner is missing the output head"))?;
            batch.gemv(
                head.mat.kind,
                &head.buf,
                head.mat.off,
                head.mat.rows,
                head.mat.cols,
                &self.scratch,
                normed_off,
                &self.scratch,
                logits_off,
            );
            let n_vocab = cfg.n_vocab;
            let logits_bytes = (n_vocab * 4) as u64;
            batch.copy_buffer(
                &self.scratch,
                logits_off as u64,
                &self.logits_rb,
                0,
                logits_bytes,
            );
            batch.submit()?;
            let logits = self.read_f32_from_rb(&self.logits_rb, n_vocab, "logits")?;
            self.logits.copy_from_slice(&logits);
        } else {
            batch.submit()?;
        }
        self.pos = pos + 1;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Unit tests for pure planning/layout helpers
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_layout_matches_shader_word_count() {
        assert_eq!(std::mem::size_of::<Params>(), 128);
        assert_eq!(PARAMS_WORDS, 32);
    }

    #[test]
    fn default_host_cache_budget_is_reasonable() {
        let mib = default_host_expert_cache_mib();
        assert!(mib >= 1 && mib <= DEFAULT_HOST_EXPERT_CACHE_MIB);
    }

    #[test]
    fn scratch_layout_is_word_aligned_and_non_overlapping() {
        let cfg = crate::minimaxm3::config::tests::synthetic_config();
        let so = build_scratch_layout(&cfg, 64).unwrap();
        let mut spans = vec![
            (so.x, cfg.n_embd),
            (so.hn, cfg.n_embd),
            (so.q_raw, cfg.q_dim()),
            (so.q_norm, cfg.q_dim()),
            (so.k_raw, cfg.kv_dim()),
            (so.k_norm, cfg.kv_dim()),
            (so.v_raw, cfg.kv_dim()),
            (so.iq_raw, cfg.indexer_q_dim()),
            (so.iq, cfg.indexer_q_dim()),
            (so.ik_raw, cfg.indexer_head_dim),
            (so.ik, cfg.indexer_head_dim),
            (so.attn_out, cfg.q_dim()),
            (so.ao, cfg.n_embd),
            (so.h2, cfg.n_embd),
            (so.router, cfg.n_expert),
            (so.shared_out, cfg.n_embd),
            (so.normed, cfg.n_embd),
            (so.logits, cfg.n_vocab),
        ];
        spans.sort_by_key(|&(off, _)| off);
        for w in spans.windows(2) {
            assert!(w[0].0 + w[0].1 as u32 <= w[1].0, "overlap {w:?}");
        }
        assert_eq!(so.max_blocks, 64usize.div_ceil(cfg.indexer_block_size));
        assert!(so.total_words >= so.logits as u64 + cfg.n_vocab as u64);
    }

    struct TestGpu {
        hg: crate::gpu_headless::HeadlessGpu,
        bgl: wgpu::BindGroupLayout,
        pipes: HashMap<&'static str, wgpu::ComputePipeline>,
        dummy: wgpu::Buffer,
        arena: wgpu::Buffer,
        stride: u64,
    }

    fn align_up(n: u64, a: u64) -> u64 {
        if n == 0 {
            0
        } else {
            n.div_ceil(a) * a
        }
    }

    impl TestGpu {
        fn new() -> Option<Self> {
            let hg = crate::gpu_headless::open()?;
            let device = &hg.device;
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test-bgl"),
                entries: &{
                    let mut entries = Vec::new();
                    entries.push(wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(128),
                        },
                        count: None,
                    });
                    for i in 0..8u32 {
                        entries.push(wgpu::BindGroupLayoutEntry {
                            binding: i + 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        });
                    }
                    entries
                },
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("test-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test-shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("../shaders/minimax3_gpu.wgsl").into(),
                ),
            });
            let mut pipes = HashMap::new();
            for &entry in ALL_ENTRIES {
                let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: entry,
                    compilation_options: Default::default(),
                });
                pipes.insert(entry, pipe);
            }
            let dummy = storage_buffer(device, "test-dummy", 16, wgpu::BufferUsages::COPY_SRC);
            let stride = align_up(
                std::cmp::max(
                    128,
                    device.limits().min_uniform_buffer_offset_alignment as u64,
                ),
                16,
            );
            let arena = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test-arena"),
                size: stride * 4,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let _ = layout;
            Some(Self {
                hg,
                bgl,
                pipes,
                dummy,
                arena,
                stride,
            })
        }

        fn buf(&self, bytes: &[u8]) -> wgpu::Buffer {
            let size = align_up(std::cmp::max(16, bytes.len() as u64), 4);
            let mut data = vec![0u8; size as usize];
            data[..bytes.len()].copy_from_slice(bytes);
            self.hg
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("test-buf"),
                    contents: &data,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                })
        }

        fn run(
            &self,
            entry: &'static str,
            p: &Params,
            bufs: [&wgpu::Buffer; 8],
            grid: (u32, u32, u32),
        ) {
            let mut uniform = vec![0u8; self.stride as usize];
            uniform[..std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(p));
            self.hg.queue.write_buffer(&self.arena, 0, &uniform);
            let mut entries = Vec::with_capacity(9);
            entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.arena,
                    offset: 0,
                    size: std::num::NonZeroU64::new(self.stride),
                }),
            });
            for (i, b) in bufs.iter().enumerate() {
                entries.push(wgpu::BindGroupEntry {
                    binding: i as u32 + 1,
                    resource: b.as_entire_binding(),
                });
            }
            let bg = self
                .hg
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("test-bg"),
                    layout: &self.bgl,
                    entries: &entries,
                });
            let mut enc = self
                .hg
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("test"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("test"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(self.pipes.get(entry).unwrap());
                pass.set_bind_group(0, &bg, &[0]);
                pass.dispatch_workgroups(grid.0, grid.1, grid.2);
            }
            self.hg.queue.submit(Some(enc.finish()));
            let _ = self.hg.device.poll(wgpu::Maintain::Wait);
        }

        fn read_bytes(&self, buf: &wgpu::Buffer, len: usize) -> Vec<u8> {
            let rb = readback_buffer(&self.hg.device, "test-rb", len.div_ceil(4).max(1));
            let mut enc = self
                .hg
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("test-rb"),
                });
            enc.copy_buffer_to_buffer(buf, 0, &rb, 0, len as u64);
            self.hg.queue.submit(Some(enc.finish()));
            let bytes = crate::gpu_headless::read_mapped_buffer(&self.hg.device, &rb, len).unwrap();
            bytes
        }

        fn read_f32(&self, buf: &wgpu::Buffer, count: usize) -> Vec<f32> {
            let bytes = self.read_bytes(buf, count * 4);
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        }

        fn read_u32(&self, buf: &wgpu::Buffer, count: usize) -> Vec<u32> {
            let bytes = self.read_bytes(buf, count * 4);
            bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        }
    }

    fn check_close(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what} len");
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            let d = (a - e).abs();
            assert!(d <= tol, "{what}[{i}]: {a} vs {e} (diff {d} > {tol})");
        }
    }

    #[test]
    fn f32_forward_kernels_match_cpu_ops() {
        let Some(t) = TestGpu::new() else {
            eprintln!("skipping f32_forward_kernels_match_cpu_ops: no GPU adapter");
            return;
        };
        let d = &t.dummy;
        // gemv_f32: 3 x 5 row-major weight.
        let w = [
            1.0f32, -2.0, 0.5, 3.0, -1.0, //
            0.25, 0.5, -0.75, 1.5, 2.0, //
            -1.0, 1.0, 2.0, -2.0, 0.5,
        ];
        let x = [0.5f32, -1.0, 2.0, 0.25, 1.5];
        let wb = t.buf(bytemuck::cast_slice(&w));
        let xb = t.buf(bytemuck::cast_slice(&x));
        let yb = t.buf(&vec![0u8; 3 * 4]);
        let mut p = Params::zero();
        p.rows = 3;
        p.cols = 5;
        p.off_b = 0;
        p.off_c = 0;
        t.run("gemv_f32", &p, [&wb, &xb, &yb, d, d, d, d, d], (3, 1, 1));
        let got = t.read_f32(&yb, 3);
        let mut expect = vec![0.0f32; 3];
        for r in 0..3 {
            for c in 0..5 {
                expect[r] += w[r * 5 + c] * x[c];
            }
        }
        check_close(&got, &expect, 1e-5, "gemv_f32");

        // rmsnorm_rows: 2 rows x 4, broadcast weight.
        let xn = [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 0.25, -0.75];
        let nw = [1.0f32, 1.5, 0.5, 2.0];
        let nxb = t.buf(bytemuck::cast_slice(&xn));
        let nwb = t.buf(bytemuck::cast_slice(&nw));
        let nyb = t.buf(&vec![0u8; 8 * 4]);
        let mut p = Params::zero();
        p.rows = 2;
        p.cols = 4;
        p.off_b = 0;
        p.off_c = 0;
        p.f_a = 1e-6;
        t.run(
            "rmsnorm_rows",
            &p,
            [d, &nxb, &nyb, &nwb, d, d, d, d],
            (2, 1, 1),
        );
        let got = t.read_f32(&nyb, 8);
        let mut expect = vec![0.0f32; 8];
        for r in 0..2 {
            let mut sum = 0.0f32;
            for c in 0..4 {
                sum += xn[r * 4 + c] * xn[r * 4 + c];
            }
            let scale = 1.0 / (sum / 4.0 + 1e-6f32).sqrt();
            for c in 0..4 {
                expect[r * 4 + c] = xn[r * 4 + c] * scale * nw[c];
            }
        }
        check_close(&got, &expect, 1e-5, "rmsnorm");

        // embed_f32 row 2 of a 4x3 table.
        let table = [
            0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0,
        ];
        let tb = t.buf(bytemuck::cast_slice(&table));
        let eb = t.buf(&vec![0u8; 3 * 4]);
        let mut p = Params::zero();
        p.cols = 3;
        p.off_b = 0;
        p.k_a = 2;
        t.run("embed_f32", &p, [&tb, &eb, d, d, d, d, d, d], (1, 1, 1));
        check_close(&t.read_f32(&eb, 3), &[6.0, 7.0, 8.0], 1e-6, "embed_f32");

        // rope_f32: 2 heads of dim 6, rope dim 4 at pos 3.
        let inv = crate::minimaxm3::ops::rope_inv_freq(1e7, 4);
        let invb = t.buf(bytemuck::cast_slice(&inv));
        let mut data = [
            0.1f32, -0.2, 0.3, 0.4, 0.5, -0.6, 1.1, 0.7, -0.8, 0.9, -1.0, 0.2,
        ];
        let db = t.buf(bytemuck::cast_slice(&data));
        let mut p = Params::zero();
        p.rows = 2;
        p.cols = 6;
        p.pos = 3;
        p.off_b = 0;
        p.k_a = 4;
        t.run(
            "rope_f32",
            &p,
            [d, &db, d, &invb, d, d, d, d],
            (((2 * 2usize).div_ceil(64)) as u32, 1, 1),
        );
        let got = t.read_f32(&db, 12);
        crate::minimaxm3::ops::partial_rope_inplace(&mut data, 3, 4, 6, &inv);
        check_close(&got, &data, 1e-5, "rope_f32");

        // kv_store_f16: kv_dim 4 at pos 2 in a 4-position state.
        let k = [1.0f32, -2.0, 0.5, 3.0];
        let v = [-1.5f32, 2.5, 0.25, -0.75];
        let capacity = 4usize;
        let kv_bytes = capacity * 4 * 2;
        let state_len = kv_bytes * 2;
        let state = t.buf(&vec![0u8; state_len]);
        let kb = t.buf(bytemuck::cast_slice(&k));
        let vb = t.buf(bytemuck::cast_slice(&v));
        let mut p = Params::zero();
        p.cols = 4;
        p.pos = 2;
        p.off_a = 0;
        p.off_b = kv_bytes as u32;
        p.off_c = 0;
        p.off_d = 0;
        t.run(
            "kv_store_f16",
            &p,
            [&state, &kb, &vb, d, d, d, d, d],
            (1, 1, 1),
        );
        let raw = t.read_bytes(&state, state_len);
        let u16_at = |off: usize| u16::from_le_bytes([raw[off], raw[off + 1]]);
        for i in 0..4 {
            let kf = half::f16::from_bits(u16_at(2 * 4 * 2 + i * 2)).to_f32();
            let vf = half::f16::from_bits(u16_at(kv_bytes + 2 * 4 * 2 + i * 2)).to_f32();
            assert!((kf - k[i]).abs() < 1e-3, "k[{i}] {kf} vs {}", k[i]);
            assert!((vf - v[i]).abs() < 1e-3, "v[{i}] {vf} vs {}", v[i]);
        }
    }

    #[test]
    fn msa_route_expert_kernels_match_cpu_ops() {
        let Some(t) = TestGpu::new() else {
            eprintln!("skipping msa_route_expert_kernels_match_cpu_ops: no GPU adapter");
            return;
        };
        let d = &t.dummy;
        let cfg = crate::minimaxm3::config::tests::synthetic_config();
        let idim = cfg.indexer_head_dim;
        let heads = cfg.indexer_heads;
        let block_size = cfg.indexer_block_size;
        let topk = cfg.indexer_top_k;
        let local = cfg.indexer_local_blocks;
        let capacity = 32usize;
        let max_blocks = capacity.div_ceil(block_size);

        // ---- indexer scores + selection (including ties/local/tails) ----
        for &(positions, seed) in &[(19usize, 7u64), (6usize, 11)] {
            let iq: Vec<f32> = (0..cfg.indexer_q_dim())
                .map(|i| (((i * 7 + seed as usize) % 11) as f32) / 11.0 - 0.5)
                .collect();
            let mut idx_k = vec![0.0f32; capacity * idim];
            for tp in 0..positions {
                for dd in 0..idim {
                    idx_k[tp * idim + dd] =
                        (((tp * 13 + dd * 3 + seed as usize) % 17) as f32) / 17.0 - 0.5;
                }
            }
            let state = t.buf(bytemuck::cast_slice(&idx_k));
            let iqb = t.buf(bytemuck::cast_slice(&iq));
            let scores = t.buf(&vec![0u8; heads * max_blocks * 4]);
            let sel_bytes = (heads + heads * topk) * 4;
            let sel = t.buf(&vec![0u8; sel_bytes]);
            let scratch = t.buf(&vec![0u8; heads * topk * 4]);
            let pos = positions - 1;
            let nblocks = pos / block_size + 1;
            let mut p = Params::zero();
            p.rows = heads as u32;
            p.cols = idim as u32;
            p.pos = pos as u32;
            p.off_a = 0;
            p.off_b = 0;
            p.off_c = 0;
            p.k_a = max_blocks as u32;
            p.k_b = block_size as u32;
            p.n_a = nblocks as u32;
            t.run(
                "indexer_scores",
                &p,
                [&state, &iqb, &scores, d, d, d, d, d],
                (nblocks as u32, heads as u32, 1),
            );
            let mut p = Params::zero();
            p.rows = heads as u32;
            p.off_a = 0;
            p.off_b = 0;
            p.off_c = 0;
            p.k_a = topk as u32;
            p.k_b = max_blocks as u32;
            p.n_a = nblocks as u32;
            p.n_b = local as u32;
            p.k_c = (pos / block_size) as u32;
            t.run(
                "indexer_select",
                &p,
                [&scores, &sel, &scratch, d, d, d, d, d],
                (heads as u32, 1, 1),
            );
            let counts = t.read_u32(&sel, heads);
            let blocks = t.read_u32(&sel, heads + heads * topk);
            let mut cpu_out = vec![Vec::new(); heads];
            crate::minimaxm3::ops::select_blocks(
                &iq,
                &idx_k[..positions * idim],
                pos,
                &cfg,
                &mut cpu_out,
            )
            .unwrap();
            for h in 0..heads {
                assert_eq!(
                    counts[h] as usize,
                    cpu_out[h].len(),
                    "count head {h} pos {pos}"
                );
                let got: Vec<usize> = blocks[heads + h * topk..heads + h * topk + cpu_out[h].len()]
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                assert_eq!(got, cpu_out[h], "blocks head {h} pos {pos}");
            }
        }

        // ---- MSA attention vs CPU (dense selected blocks, pos 9) ----
        let hd = cfg.head_dim;
        let n_head = cfg.n_head;
        let n_kv = cfg.n_head_kv;
        let positions = 10usize;
        let mut kv_state = crate::minimaxm3::state::MsaLayerState::new(&cfg, capacity).unwrap();
        let mut state_bytes_buf = vec![0u8; 2 * capacity * cfg.kv_dim() * 2 + 8];
        let kv_region = capacity * cfg.kv_dim() * 2;
        for tp in 0..positions {
            for h in 0..n_kv {
                let kv: Vec<f32> = (0..hd)
                    .map(|dd| (((tp * 5 + h * 3 + dd) % 13) as f32) * 0.05 - 0.3)
                    .collect();
                let vv: Vec<f32> = (0..hd)
                    .map(|dd| (((tp * 7 + h * 2 + dd * 3) % 17) as f32) * 0.04 - 0.3)
                    .collect();
                kv_state.store_k(tp, h, &kv, &cfg);
                kv_state.store_v(tp, h, &vv, &cfg);
                for dd in 0..hd {
                    let kf = half::f16::from_f32(kv[dd]).to_bits().to_le_bytes();
                    let vf = half::f16::from_f32(vv[dd]).to_bits().to_le_bytes();
                    let koff = ((tp * cfg.kv_dim() + h * hd + dd) * 2) as usize;
                    let voff = kv_region + koff;
                    state_bytes_buf[koff] = kf[0];
                    state_bytes_buf[koff + 1] = kf[1];
                    state_bytes_buf[voff] = vf[0];
                    state_bytes_buf[voff + 1] = vf[1];
                }
            }
        }
        let state = t.buf(&state_bytes_buf);
        let q: Vec<f32> = (0..cfg.q_dim())
            .map(|i| (((i * 3 + 1) % 19) as f32) * 0.05 - 0.45)
            .collect();
        let qb = t.buf(bytemuck::cast_slice(&q));
        let pos = positions - 1;
        let nblocks = pos / block_size + 1;
        let cpu_blocks: Vec<Vec<usize>> = vec![(0..nblocks).rev().take(topk).collect(); n_kv];
        let cpu_blocks: Vec<Vec<usize>> = cpu_blocks
            .into_iter()
            .map(|mut v| {
                v.sort_unstable();
                v
            })
            .collect();
        let mut sel_words = Vec::new();
        sel_words.resize(n_kv + n_kv * topk, 0u32);
        for h in 0..n_kv {
            sel_words[h] = cpu_blocks[h].len() as u32;
            for (i, &b) in cpu_blocks[h].iter().enumerate() {
                sel_words[n_kv + h * topk + i] = b as u32;
            }
        }
        let selb = t.buf(bytemuck::cast_slice(&sel_words));
        let max_att = topk * block_size;
        let score_buf = t.buf(&vec![0u8; n_head * max_att * 4]);
        let outb = t.buf(&vec![0u8; cfg.q_dim() * 4]);
        let mut p = Params::zero();
        p.rows = n_head as u32;
        p.cols = hd as u32;
        p.pos = pos as u32;
        p.off_a = 0;
        p.off_b = kv_region as u32;
        p.off_c = 0;
        p.off_d = 0;
        p.off_e = 0;
        p.off_f = 0;
        p.f_a = 1.0 / (hd as f32).sqrt();
        p.k_a = n_kv as u32;
        p.k_b = block_size as u32;
        p.k_c = topk as u32;
        p.k_d = max_att as u32;
        let bufs = [&state, &qb, &selb, &score_buf, &outb, d, d, d];
        t.run("msa_attention_scores", &p, bufs, (n_head as u32, 1, 1));
        t.run("msa_attention_values", &p, bufs, (n_head as u32, 1, 1));
        let got = t.read_f32(&outb, cfg.q_dim());
        let mut expect = vec![0.0f32; cfg.q_dim()];
        crate::minimaxm3::ops::msa_attention(&q, pos, &kv_state, &cpu_blocks, &cfg, &mut expect)
            .unwrap();
        check_close(&got, &expect, 1e-4, "msa_attention");

        // ---- moe_route vs CPU route_moe (ties, bias, clamp) ----
        let cases: Vec<(Vec<f32>, Vec<f32>)> = vec![
            (vec![1.0, 2.0, -1.0, 0.5], vec![0.0, 0.0, 0.0, 0.0]),
            (vec![2.0, 0.0, 0.0, 0.0], vec![0.0, 5.0, 0.0, 0.0]),
            (vec![0.0, 0.0, 0.0, 0.0], vec![0.5, 0.5, 0.5, 0.5]),
            (vec![f32::NEG_INFINITY; 4], vec![0.0; 4]),
        ];
        for (logits, bias) in cases {
            let lb = t.buf(bytemuck::cast_slice(&logits));
            let bb = t.buf(bytemuck::cast_slice(&bias));
            let outb = t.buf(&vec![0u8; 2 * topk * 4]);
            let scr = t.buf(&vec![0u8; 2 * topk * 4]);
            let mut p = Params::zero();
            p.cols = logits.len() as u32;
            p.off_a = 0;
            p.off_b = 0;
            p.off_c = 0;
            p.off_d = topk as u32 * 4;
            p.off_e = 0;
            p.off_f = topk as u32 * 4;
            p.f_a = cfg.expert_weights_scale;
            p.k_a = topk as u32;
            t.run(
                "moe_route",
                &p,
                [&lb, &bb, &outb, &scr, d, d, d, d],
                (1, 1, 1),
            );
            let got_ids = t.read_u32(&outb, topk);
            let raw = t.read_bytes(&outb, 2 * topk * 4);
            let got_w: Vec<f32> = raw[topk * 4..]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let mut exp_idx = vec![0usize; topk];
            let mut exp_w = vec![0.0f32; topk];
            crate::minimaxm3::ops::route_moe(
                &logits,
                &bias,
                topk,
                cfg.expert_weights_scale,
                &mut exp_idx,
                &mut exp_w,
            )
            .unwrap();
            let got_idx: Vec<usize> = got_ids.iter().map(|&v| v as usize).collect();
            assert_eq!(got_idx, exp_idx, "route ids {logits:?} {bias:?}");
            check_close(&got_w, &exp_w, 1e-6, "route weights");
        }

        // ---- expert f32 gate/up + down (2 ranks) ----
        let hidden = cfg.n_embd;
        let ff_exp = cfg.n_ff_expert;
        let ranks = 2usize;
        let slot_bytes = align4_usize(ff_exp * hidden * 4) * 2 + align4_usize(hidden * ff_exp * 4);
        let gate_pad = align4_usize(ff_exp * hidden * 4);
        let down_off = gate_pad * 2;
        let mut gate_w = vec![0.0f32; ranks * ff_exp * hidden];
        let mut up_w = vec![0.0f32; ranks * ff_exp * hidden];
        let mut down_w = vec![0.0f32; ranks * hidden * ff_exp];
        let mut seed = 5u64;
        let mut next = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as u32 as f32) / (u32::MAX as f32 / 2.0) - 1.0
        };
        for v in gate_w.iter_mut() {
            *v = next() * 0.1;
        }
        for v in up_w.iter_mut() {
            *v = next() * 0.1;
        }
        for v in down_w.iter_mut() {
            *v = next() * 0.1;
        }
        let mut active = vec![0.0f32; (ranks * slot_bytes) / 4];
        for r in 0..ranks {
            let base = r * slot_bytes / 4;
            active[base..base + ff_exp * hidden]
                .copy_from_slice(&gate_w[r * ff_exp * hidden..(r + 1) * ff_exp * hidden]);
            active[base + gate_pad / 4..base + gate_pad / 4 + ff_exp * hidden]
                .copy_from_slice(&up_w[r * ff_exp * hidden..(r + 1) * ff_exp * hidden]);
            active[base + down_off / 4..base + down_off / 4 + hidden * ff_exp]
                .copy_from_slice(&down_w[r * hidden * ff_exp..(r + 1) * hidden * ff_exp]);
        }
        let active_buf = t.buf(bytemuck::cast_slice(&active));
        let h2: Vec<f32> = (0..hidden).map(|_| next()).collect();
        let h2b = t.buf(bytemuck::cast_slice(&h2));
        let actb = t.buf(&vec![0u8; ranks * ff_exp * 4]);
        let mut p = Params::zero();
        p.rows = ff_exp as u32;
        p.cols = hidden as u32;
        p.n_a = ranks as u32;
        p.n_b = slot_bytes as u32;
        p.off_a = 0;
        p.off_b = gate_pad as u32;
        p.off_c = 0;
        p.off_d = 0;
        p.k_a = ranks as u32;
        t.run(
            "experts_gate_up_f32",
            &p,
            [&active_buf, &h2b, &actb, d, d, d, d, d],
            (ff_exp as u32, ranks as u32, 1),
        );
        let act = t.read_f32(&actb, ranks * ff_exp);
        let mut act_cpu = vec![0.0f32; ranks * ff_exp];
        for r in 0..ranks {
            for row in 0..ff_exp {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..hidden {
                    g += gate_w[(r * ff_exp + row) * hidden + c] * h2[c];
                    u += up_w[(r * ff_exp + row) * hidden + c] * h2[c];
                }
                act_cpu[r * ff_exp + row] = crate::minimaxm3::ops::swiglu_oai_value(g, u);
            }
        }
        check_close(&act, &act_cpu, 1e-4, "experts_gate_up_f32");

        let actb2 = t.buf(bytemuck::cast_slice(&act));
        let tmpb = t.buf(&vec![0u8; ranks * hidden * 4]);
        let mut p = Params::zero();
        p.rows = hidden as u32;
        p.cols = ff_exp as u32;
        p.n_a = ranks as u32;
        p.n_b = slot_bytes as u32;
        p.off_a = down_off as u32;
        p.off_b = 0;
        p.off_c = 0;
        p.k_a = ranks as u32;
        t.run(
            "experts_down_f32",
            &p,
            [&active_buf, &actb2, &tmpb, d, d, d, d, d],
            (hidden as u32, ranks as u32, 1),
        );
        let got = t.read_f32(&tmpb, ranks * hidden);
        let mut exp = vec![0.0f32; ranks * hidden];
        for r in 0..ranks {
            for row in 0..hidden {
                let mut acc = 0.0f32;
                for c in 0..ff_exp {
                    acc += down_w[(r * hidden + row) * ff_exp + c] * act[r * ff_exp + c];
                }
                exp[r * hidden + row] = acc;
            }
        }
        check_close(&got, &exp, 1e-4, "experts_down_f32");

        // ---- combine_moe ----
        let weights = [1.25f32, -0.5];
        let shared: Vec<f32> = (0..hidden).map(|_| next()).collect();
        let x: Vec<f32> = (0..hidden).map(|_| next()).collect();
        let wb2 = t.buf(bytemuck::cast_slice(&weights));
        let shb = t.buf(bytemuck::cast_slice(&shared));
        let xb2 = t.buf(bytemuck::cast_slice(&x));
        let down2 = t.buf(bytemuck::cast_slice(&exp));
        let mut p = Params::zero();
        p.cols = hidden as u32;
        p.off_a = 0;
        p.off_b = 0;
        p.off_c = 0;
        p.off_d = 0;
        p.k_a = ranks as u32;
        t.run(
            "combine_moe",
            &p,
            [&down2, &wb2, &shb, &xb2, d, d, d, d],
            ((hidden as u32).div_ceil(256), 1, 1),
        );
        let got = t.read_f32(&xb2, hidden);
        let mut exp_x = vec![0.0f32; hidden];
        for i in 0..hidden {
            let mut acc = 0.0f32;
            for r in 0..ranks {
                acc += weights[r] * exp[r * hidden + i];
            }
            exp_x[i] = x[i] + (acc + shared[i]);
        }
        check_close(&got, &exp_x, 1e-5, "combine_moe");
    }

    #[test]
    fn quantized_dense_gemv_and_embed_match_cpu() {
        let Some(t) = TestGpu::new() else {
            eprintln!("skipping quantized_dense_gemv_and_embed_match_cpu: no GPU adapter");
            return;
        };
        let d = &t.dummy;
        for &(rows, cols) in &[(3usize, 512usize), (2usize, 6144usize)] {
            let mut vals = vec![0.0f32; rows * cols];
            let mut state = 0x1234_5678u64;
            for v in vals.iter_mut() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = ((state >> 33) as u32 as f32) / (u32::MAX as f32 / 2.0) - 1.0;
            }
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i as f32) * 0.013).sin() * 0.7)
                .collect();
            let kinds = [
                (GgmlType::Q3_K, GpuKind::Q3K, "gemv_q3k", "embed_q3k"),
                (GgmlType::Q4_K, GpuKind::Q4K, "gemv_q4k", "embed_q4k"),
                (GgmlType::Q5_K, GpuKind::Q5K, "gemv_q5k", "embed_q5k"),
                (GgmlType::Q6_K, GpuKind::Q6K, "gemv_q6k", "embed_q6k"),
            ];
            for (ggml, _kind, gemv_entry, embed_entry) in kinds {
                let mut b = loki_gguf::GgufBuilder::new();
                b.add_f32_tensor("w", &[cols as u64, rows as u64], ggml, &vals)
                    .unwrap();
                let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
                let raw = gguf.tensor_bytes("w").unwrap().to_vec();
                let wb = t.buf(&raw);
                let xb = t.buf(bytemuck::cast_slice(&x));
                let yb = t.buf(&vec![0u8; rows * 4]);
                let mut p = Params::zero();
                p.rows = rows as u32;
                p.cols = cols as u32;
                p.off_a = 0;
                p.off_b = 0;
                p.off_c = 0;
                t.run(
                    gemv_entry,
                    &p,
                    [&wb, &xb, &yb, d, d, d, d, d],
                    (rows as u32, 1, 1),
                );
                let got = t.read_f32(&yb, rows);
                let block_bytes = match ggml {
                    GgmlType::Q3_K => 110usize,
                    GgmlType::Q4_K => 144,
                    GgmlType::Q5_K => 176,
                    GgmlType::Q6_K => 210,
                    _ => unreachable!(),
                };
                let row_bytes = cols / 256 * block_bytes;
                let row_f32 = |r: usize| -> Vec<f32> {
                    let mut out = vec![0.0f32; cols];
                    loki_gguf::quant::dequantize_row(
                        ggml,
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &mut out,
                    )
                    .unwrap();
                    out
                };
                let mut expect = vec![0.0f32; rows];
                for r in 0..rows {
                    let w = row_f32(r);
                    expect[r] = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                }
                check_close(
                    &got,
                    &expect,
                    1e-3 * expect.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0),
                    gemv_entry,
                );

                // Embedding row 1 must equal the dequantized row.
                let eb = t.buf(&vec![0u8; cols * 4]);
                let mut p = Params::zero();
                p.cols = cols as u32;
                p.off_a = 0;
                p.off_b = 0;
                p.k_a = 1;
                t.run(
                    embed_entry,
                    &p,
                    [&wb, &eb, d, d, d, d, d, d],
                    ((cols / 256) as u32, 1, 1),
                );
                let got = t.read_f32(&eb, cols);
                let exp = row_f32(1);
                check_close(&got, &exp, 1e-6, embed_entry);
            }
        }
    }

    #[test]
    fn quantized_expert_and_large_router_match_cpu() {
        let Some(t) = TestGpu::new() else {
            eprintln!("skipping quantized_expert_and_large_router_match_cpu: no GPU adapter");
            return;
        };
        let d = &t.dummy;
        let mut state = 0x9E37_79B9u64;
        let mut next = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as u32 as f32) / (u32::MAX as f32 / 2.0) - 1.0
        };

        // Router with the real 128 experts / top-4 geometry.
        let n_expert = 128usize;
        let topk = 4usize;
        for case in 0..3 {
            let logits: Vec<f32> = (0..n_expert)
                .map(|i| {
                    if case == 2 {
                        // Force a top-k full-replacement path with an
                        // initially increasing then large tail.
                        if i < 4 {
                            i as f32
                        } else if i == 100 {
                            50.0
                        } else if i == 7 {
                            40.0
                        } else {
                            0.1 * (i % 3) as f32
                        }
                    } else if case == 1 {
                        0.05 * i as f32
                    } else {
                        next() * 3.0
                    }
                })
                .collect();
            let bias: Vec<f32> = (0..n_expert)
                .map(|i| {
                    if case == 1 {
                        (i as f32) * 0.001
                    } else {
                        next() * 0.2
                    }
                })
                .collect();
            let lb = t.buf(bytemuck::cast_slice(&logits));
            let bb = t.buf(bytemuck::cast_slice(&bias));
            let outb = t.buf(&vec![0u8; 2 * topk * 4]);
            let scr = t.buf(&vec![0u8; 2 * topk * 4]);
            let mut p = Params::zero();
            p.cols = n_expert as u32;
            p.off_d = (topk * 4) as u32;
            p.off_f = (topk * 4) as u32;
            p.f_a = 2.0;
            p.k_a = topk as u32;
            t.run(
                "moe_route",
                &p,
                [&lb, &bb, &outb, &scr, d, d, d, d],
                (1, 1, 1),
            );
            let got_ids = t.read_u32(&outb, topk);
            let raw = t.read_bytes(&outb, 2 * topk * 4);
            let got_w: Vec<f32> = raw[topk * 4..]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let mut exp_idx = vec![0usize; topk];
            let mut exp_w = vec![0.0f32; topk];
            crate::minimaxm3::ops::route_moe(&logits, &bias, topk, 2.0, &mut exp_idx, &mut exp_w)
                .unwrap();
            let got_idx: Vec<usize> = got_ids.iter().map(|&v| v as usize).collect();
            assert_eq!(got_idx, exp_idx, "router ids case {case}");
            check_close(&got_w, &exp_w, 1e-5, "router weights");
        }

        // Quantized routed experts: Q3_K gate/up + Q4_K down, 2 ranks.
        let hidden = 512usize;
        let ff_exp = 256usize;
        let ranks = 2usize;
        let make_tensor = |name: &str, dims: &[u64], ty: GgmlType, vals: &[f32]| -> Vec<u8> {
            let mut b = loki_gguf::GgufBuilder::new();
            b.add_f32_tensor(name, dims, ty, vals).unwrap();
            let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
            gguf.tensor_bytes(name).unwrap().to_vec()
        };
        let gate_vals: Vec<f32> = (0..hidden * ff_exp).map(|_| next() * 0.08).collect();
        let up_vals: Vec<f32> = (0..hidden * ff_exp).map(|_| next() * 0.08).collect();
        let down_vals: Vec<f32> = (0..ff_exp * hidden).map(|_| next() * 0.08).collect();
        let gate_raw = make_tensor(
            "gate",
            &[hidden as u64, ff_exp as u64],
            GgmlType::Q3_K,
            &gate_vals,
        );
        let up_raw = make_tensor(
            "up",
            &[hidden as u64, ff_exp as u64],
            GgmlType::Q3_K,
            &up_vals,
        );
        let down_raw = make_tensor(
            "down",
            &[ff_exp as u64, hidden as u64],
            GgmlType::Q4_K,
            &down_vals,
        );
        assert_eq!(gate_raw.len(), ff_exp * (hidden / 256) * 110);
        assert_eq!(down_raw.len(), hidden * (ff_exp / 256) * 144);
        let gate_off = 0usize;
        let up_off = align4_usize(gate_raw.len());
        let down_off = up_off + align4_usize(up_raw.len());
        let slot_bytes = down_off + align4_usize(down_raw.len());
        let mut active = vec![0u8; ranks * slot_bytes];
        for r in 0..ranks {
            let base = r * slot_bytes;
            active[base + gate_off..base + gate_off + gate_raw.len()].copy_from_slice(&gate_raw);
            active[base + up_off..base + up_off + up_raw.len()].copy_from_slice(&up_raw);
            active[base + down_off..base + down_off + down_raw.len()].copy_from_slice(&down_raw);
        }
        let active_buf = t.buf(&active);
        let h2: Vec<f32> = (0..hidden).map(|_| next() * 0.5).collect();
        let h2b = t.buf(bytemuck::cast_slice(&h2));
        let actb = t.buf(&vec![0u8; ranks * ff_exp * 4]);
        let mut p = Params::zero();
        p.rows = ff_exp as u32;
        p.cols = hidden as u32;
        p.n_a = ranks as u32;
        p.n_b = slot_bytes as u32;
        p.off_a = gate_off as u32;
        p.off_b = up_off as u32;
        p.off_c = 0;
        p.off_d = 0;
        p.k_a = ranks as u32;
        t.run(
            "experts_gate_up_q3k",
            &p,
            [&active_buf, &h2b, &actb, d, d, d, d, d],
            (ff_exp as u32, ranks as u32, 1),
        );
        let act = t.read_f32(&actb, ranks * ff_exp);
        let deq_rows = |ty: GgmlType, raw: &[u8], rows: usize, cols: usize| -> Vec<f32> {
            let block = match ty {
                GgmlType::Q3_K => 110usize,
                GgmlType::Q4_K => 144,
                _ => unreachable!(),
            };
            let row_bytes = cols / 256 * block;
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                loki_gguf::quant::dequantize_row(
                    ty,
                    &raw[r * row_bytes..(r + 1) * row_bytes],
                    &mut out[r * cols..(r + 1) * cols],
                )
                .unwrap();
            }
            out
        };
        let gw = deq_rows(GgmlType::Q3_K, &gate_raw, ff_exp, hidden);
        let uw = deq_rows(GgmlType::Q3_K, &up_raw, ff_exp, hidden);
        let mut act_cpu = vec![0.0f32; ranks * ff_exp];
        for r in 0..ranks {
            for row in 0..ff_exp {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..hidden {
                    g += gw[row * hidden + c] * h2[c];
                    u += uw[row * hidden + c] * h2[c];
                }
                act_cpu[r * ff_exp + row] = crate::minimaxm3::ops::swiglu_oai_value(g, u);
            }
        }
        check_close(&act, &act_cpu, 2e-3, "experts_gate_up_q3k");

        let actb2 = t.buf(bytemuck::cast_slice(&act));
        let tmpb = t.buf(&vec![0u8; ranks * hidden * 4]);
        let mut p = Params::zero();
        p.rows = hidden as u32;
        p.cols = ff_exp as u32;
        p.n_a = ranks as u32;
        p.n_b = slot_bytes as u32;
        p.off_a = down_off as u32;
        p.off_b = 0;
        p.off_c = 0;
        p.k_a = ranks as u32;
        t.run(
            "experts_down_q4k",
            &p,
            [&active_buf, &actb2, &tmpb, d, d, d, d, d],
            (hidden as u32, ranks as u32, 1),
        );
        let got = t.read_f32(&tmpb, ranks * hidden);
        let dw = deq_rows(GgmlType::Q4_K, &down_raw, hidden, ff_exp);
        let mut exp = vec![0.0f32; ranks * hidden];
        for r in 0..ranks {
            for row in 0..hidden {
                let mut acc = 0.0f32;
                for c in 0..ff_exp {
                    acc += dw[row * ff_exp + c] * act[r * ff_exp + c];
                }
                exp[r * hidden + row] = acc;
            }
        }
        check_close(&got, &exp, 2e-3, "experts_down_q4k");
    }

    #[test]
    fn scratch_layout_covers_msa_regions_with_indexer_top_k() {
        let mut cfg = crate::minimaxm3::config::tests::synthetic_config();
        cfg.n_expert_used = 2;
        cfg.indexer_top_k = 4;
        cfg.indexer_block_size = 8;
        cfg.indexer_heads = 3;
        cfg.n_head = 4;
        let capacity = 64usize;
        let so = build_scratch_layout(&cfg, capacity).unwrap();
        assert_eq!(so.max_blocks, capacity.div_ceil(cfg.indexer_block_size));
        assert_eq!(
            so.max_att,
            cfg.indexer_top_k * cfg.indexer_block_size,
            "MSA attention scratch must follow indexer_top_k, not expert top-k"
        );
        assert_eq!(
            so.route_weights - so.route_ids,
            cfg.n_expert_used as u32,
            "router scratch still follows expert top-k"
        );
        assert_eq!(
            so.sel_scratch - so.sel,
            (cfg.indexer_heads * (1 + cfg.indexer_top_k)) as u32
        );
        assert_eq!(
            so.attn_scores - so.sel_scratch,
            (cfg.indexer_heads * cfg.indexer_top_k) as u32
        );
        assert_eq!(so.normed - so.attn_scores, (cfg.n_head * so.max_att) as u32);
    }
}
