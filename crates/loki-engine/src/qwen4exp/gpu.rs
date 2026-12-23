//! wgpu/WGSL GPU/hybrid execution for Qwen4-35B-A3B (`qwen4exp`).
//!
//! Coverage (honest hybrid, see `docs/QWEN4EXP_GPU.md`):
//! - On the GPU: token embedding lookup, all dense Q8_0/F32 projections
//!   (hyper-connection down/up/inject, GDN qkv/beta/alpha/out, QSA q/k/v/out,
//!   indexer q/k projections, PLE key/value projections, shared expert,
//!   router logits and the output head), RMS/L2 norms, partial RoPE,
//!   hyper-connection mixing/write, GDN depthwise convolution and gated
//!   delta-rule recurrence, QSA attention and indexer scoring/pooling/top-k
//!   block selection/attended-position construction, router softmax/top-k
//!   selection and weight renormalization, batched dense GEMMs and batched
//!   chunk kernels for prompt prefill, PLE gating/convolution/injection,
//!   SiLU/gating/epilogues, and routed MoE experts through VRAM-cached raw
//!   Q4_K/Q5_K/Q6_K/Q8_0/F32 weights.
//! - On the CPU (host orchestrated): the 14 GiB PLE n-gram table row gather
//!   (`lookup_rows` on the mmap), n-gram id hashing, compact router-index
//!   readback driving expert-cache LRU/upload staging decisions, and the
//!   final logits readback.
//!
//! The GPU never allocates expert tensors for every layer in VRAM: routed
//! experts live in the host mmap and move into an LRU-managed VRAM slot on a
//! cache miss (`--moe-expert-cache-mib` / `--vram-budget-mib`).

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use loki_gguf::{GgmlType, GgufFile};
use wgpu::util::DeviceExt;

use crate::gpu::create_gpu_device;
use crate::qwen4exp::config::{Qwen4ExpConfig, Qwen4ExpGpuLayout, HC_STREAMS, PLE_LAYER};
use crate::qwen4exp::ngram::lookup_rows;
use crate::qwen4exp::ops::rope_inv_freq;
use crate::qwen4exp::state::state_bytes;
use crate::EngineError;

/// Default routed-expert VRAM cache budget (MiB) when neither
/// `--moe-expert-cache-mib` nor `--vram-budget-mib` is given.
pub const DEFAULT_QWEN4_EXPERT_CACHE_MIB: u64 = 8192;
/// Default total VRAM budget (MiB) used when `--vram-budget-mib` is not given.
/// It covers dense weights, per-slot state/scratch/readback/active-expert
/// buffers, the 32 MiB uniform arena and the routed-expert cache. Machines
/// with less VRAM pass a smaller `--vram-budget-mib`; allocation failures are
/// reported as clean `EngineError`s (never wgpu panics).
pub const DEFAULT_QWEN4_VRAM_BUDGET_MIB: u64 = 12_288;
pub const MAX_QWEN4_EXPERT_CACHE_MIB: u64 = crate::qwen4exp::config::MAX_QWEN4_EXPERT_CACHE_MIB;
/// True when at least one non-CPU wgpu adapter matches the optional
/// `LOKI_GPU_ADAPTER` substring filter (same rule `pick_adapter` uses).
pub fn gpu_available() -> bool {
    let needle = std::env::var("LOKI_GPU_ADAPTER")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    crate::gpu::list_adapters()
        .iter()
        .any(|a| needle.is_empty() || a.name.to_ascii_lowercase().contains(&needle))
}

const CHUNK_TARGET_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ATTENDED: usize = 2056;
const GEMV_UNIFORM_WORDS: usize = 24;
const OPS_UNIFORM_WORDS: usize = 32;
/// Uniform slots reserved per `Batch` (each slot is `shared.uniform_stride`
/// bytes; 256 slots cover the largest per-layer batch with headroom).
const BATCH_UNIFORM_SLOTS: usize = 256;
/// Maximum prompt tokens processed per batched prefill chunk.
pub const PREFILL_CHUNK_TOKENS: usize = 8;
/// Total uniform arena size per model (32 MiB, wrapped after a device wait).
const UNIFORM_ARENA_BYTES: u64 = 32 * 1024 * 1024;
/// Process-unique runner ids so bind-group cache keys never collide between
/// runners (even if runner allocations reuse stack addresses).
static NEXT_RUNNER_ID: AtomicU64 = AtomicU64::new(1);

fn mib(v: u64) -> u64 {
    v.saturating_mul(1024 * 1024)
}

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

fn storage_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    let size = size.max(16);
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn storage_init(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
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

/// GEMV kernel families implemented by `qwen4_gemv.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GemvKind {
    Q8_0,
    F32,
    Q4K,
    Q5K,
    Q6K,
}

impl GemvKind {
    /// Entry point for generic (dense/shared) GEMV. Only Q8_0 and F32 are
    /// valid dense weight kinds; K-quants are exposed solely through the
    /// rank-batched expert kernels.
    fn dense_entry(self) -> Option<&'static str> {
        match self {
            GemvKind::Q8_0 => Some("gemv_q8_0"),
            GemvKind::F32 => Some("gemv_f32"),
            GemvKind::Q4K | GemvKind::Q5K | GemvKind::Q6K => None,
        }
    }

    fn expert_gate_up_entry(self) -> &'static str {
        match self {
            GemvKind::Q8_0 => "experts_gate_up_q8_0",
            GemvKind::F32 => "experts_gate_up_f32",
            GemvKind::Q4K => "experts_gate_up_q4k",
            GemvKind::Q5K => "experts_gate_up_q5k",
            GemvKind::Q6K => "experts_gate_up_q6k",
        }
    }

    fn expert_down_entry(self) -> &'static str {
        match self {
            GemvKind::Q8_0 => "experts_down_q8_0",
            GemvKind::F32 => "experts_down_f32",
            GemvKind::Q4K => "experts_down_q4k",
            GemvKind::Q5K => "experts_down_q5k",
            GemvKind::Q6K => "experts_down_q6k",
        }
    }

    fn row_bytes(self, cols: usize) -> Result<usize, String> {
        match self {
            GemvKind::Q8_0 => {
                if cols == 0 || cols % 32 != 0 {
                    return Err(format!("Q8_0 row width {cols} is not a multiple of 32"));
                }
                Ok(cols / 32 * 34)
            }
            GemvKind::F32 => Ok(cols * 4),
            GemvKind::Q4K => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(format!("Q4_K row width {cols} is not a multiple of 256"));
                }
                Ok(cols / 256 * 144)
            }
            GemvKind::Q5K => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(format!("Q5_K row width {cols} is not a multiple of 256"));
                }
                Ok(cols / 256 * 176)
            }
            GemvKind::Q6K => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(format!("Q6_K row width {cols} is not a multiple of 256"));
                }
                Ok(cols / 256 * 210)
            }
        }
    }

    fn row_words(self, cols: usize) -> Result<u32, String> {
        let rb = self.row_bytes(cols)?;
        if rb % 4 != 0 {
            return Err(format!(
                "row byte stride {rb} for {self:?} width {cols} is not 4-byte aligned"
            ));
        }
        Ok((rb / 4) as u32)
    }
}

fn row_grid(rows: usize) -> (u32, u32) {
    (rows.min(65535) as u32, rows.div_ceil(65535) as u32)
}

fn grid_1d(threads: usize, wg: usize) -> (u32, u32) {
    (threads.div_ceil(wg) as u32, 1)
}

/// Dense (non-routed-expert) weight matrix uploaded to VRAM.
struct Dense {
    buf: wgpu::Buffer,
    kind: GemvKind,
    rows: usize,
    cols: usize,
}

#[derive(Clone)]
struct GdnLayerW {
    /// Concatenated `attn_qkv_gate` + `ssm_beta_alpha` (rows sum, same cols).
    qkv_beta: usize,
    ssm_out: usize,
    ssma_off: u32,
    dt_bias_off: u32,
    ssm_norm_off: u32,
    conv_taps_off: u32,
}

#[derive(Clone)]
struct QsaLayerW {
    /// Concatenated `attn_q` + `attn_k` + `attn_v`.
    attn_qkv: usize,
    attn_out: usize,
    /// Concatenated `indexer.q_proj` + `indexer.k_proj` (F32 on GPU).
    indexer_qk: usize,
    q_norm_off: u32,
    k_norm_off: u32,
    iq_norm_off: u32,
    ik_norm_off: u32,
}

#[derive(Clone)]
enum MixerW {
    Gdn(GdnLayerW),
    Qsa(QsaLayerW),
}

/// Routed expert tensor metadata; weights stay in the host mmap and are
/// uploaded per-expert into the VRAM cache.
#[derive(Clone)]
struct ExpertTensor {
    name: String,
    kind: GemvKind,
    rows_per_expert: usize,
    cols: usize,
    sub_bytes: usize,
    total_bytes: u64,
}

/// Pure layout validation for a routed-expert tensor; `row_bytes` comes from
/// the quant type (bytes per 32/256-value block) and must satisfy the shader
/// row-stride contract: byte stride must be a multiple of 4 (`row_words`), not
/// only the per-expert slice. Otherwise a GEMV kernel truncating
/// `row * row_words` silently reads shifted rows.
fn validate_expert_layout(
    name: &str,
    kind: GemvKind,
    cols: usize,
    n_expert: usize,
    rows_per_expert: usize,
    total_rows: usize,
    total_bytes: u64,
) -> Result<(usize, usize), EngineError> {
    let expected_rows = n_expert
        .checked_mul(rows_per_expert)
        .ok_or_else(|| EngineError::Inference("expert row count overflow".into()))?;
    if total_rows != expected_rows {
        return Err(EngineError::Inference(format!(
            "qwen4exp gpu: tensor '{name}' has {total_rows} rows, expected {expected_rows}"
        )));
    }
    let row_bytes = kind.row_bytes(cols).map_err(|e| {
        EngineError::Inference(format!(
            "qwen4exp gpu: routed expert tensor '{name}' has invalid row geometry: {e}"
        ))
    })?;
    if row_bytes == 0 || row_bytes % 4 != 0 {
        return Err(EngineError::UnsupportedFeature(format!(
            "qwen4exp gpu: routed expert tensor '{name}' row stride {row_bytes} bytes ({cols} values) is not 4-byte word-aligned; the {kind:?} kernels require a word-aligned row stride (use block-aligned dimensions)"
        )));
    }
    // Keep row_words call in the contract: it rejects the same non-aligned
    // shapes and documents the exact stride the WGSL kernels index with.
    let row_words = kind.row_words(cols).map_err(EngineError::Inference)?;
    if row_words == 0 {
        return Err(EngineError::UnsupportedFeature(format!(
            "qwen4exp gpu: routed expert tensor '{name}' has an empty row stride"
        )));
    }
    let expected_bytes = (total_rows as u64).saturating_mul(row_bytes as u64);
    if total_bytes != expected_bytes {
        return Err(EngineError::Inference(format!(
            "qwen4exp gpu: tensor '{name}' byte size {total_bytes} does not match {total_rows} rows x {row_bytes} bytes"
        )));
    }
    let sub_bytes = rows_per_expert
        .checked_mul(row_bytes)
        .ok_or_else(|| EngineError::Inference("expert slice size overflow".into()))?;
    if sub_bytes == 0 || sub_bytes % 4 != 0 {
        return Err(EngineError::Inference(format!(
            "qwen4exp gpu: tensor '{name}' per-expert slice {sub_bytes} is not word-aligned"
        )));
    }
    Ok((row_words as usize, sub_bytes))
}

impl ExpertTensor {
    fn new(
        gguf: &GgufFile,
        name: &str,
        n_expert: usize,
        rows_per_expert: usize,
    ) -> Result<Self, EngineError> {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let cols = info.ne(0) as usize;
        let total_rows = info.rows() as usize;
        let kind = match info.ty {
            GgmlType::Q8_0 => GemvKind::Q8_0,
            GgmlType::F32 => GemvKind::F32,
            GgmlType::Q4_K => GemvKind::Q4K,
            GgmlType::Q5_K => GemvKind::Q5K,
            GgmlType::Q6_K => GemvKind::Q6K,
            other => {
                return Err(EngineError::UnsupportedFeature(format!(
                    "qwen4exp gpu: routed expert tensor '{name}' uses unsupported type {other:?}"
                )))
            }
        };
        let total_bytes = gguf.tensor_bytes(name)?.len() as u64;
        let (_row_words, sub_bytes) = validate_expert_layout(
            name,
            kind,
            cols,
            n_expert,
            rows_per_expert,
            total_rows,
            total_bytes,
        )?;
        Ok(Self {
            name: name.to_string(),
            kind,
            rows_per_expert,
            cols,
            sub_bytes,
            total_bytes,
        })
    }
}

struct MoeW {
    gate_inp: usize,
    shexp_score_off: u32,
    /// Concatenated shared gate + up rows (gate rows first).
    sh_gateup: usize,
    sh_down: usize,
    gate_exps: ExpertTensor,
    up_exps: ExpertTensor,
    down_exps: ExpertTensor,
    /// Size in bytes of one expert slot for this layer.
    slot_need: usize,
}

struct LayerW {
    attn_hc_norm: u32,
    ffn_hc_norm: u32,
    hc_attn_down: usize,
    hc_attn_up: usize,
    hc_ffn_down: usize,
    hc_ffn_up: usize,
    mixer: MixerW,
    moe: MoeW,
}

struct PleW {
    /// Concatenated `ple_key` + `ple_value` (key rows first).
    keyvalue: usize,
    norm_key: u32,
    norm_query: u32,
    norm_conv: u32,
    conv_taps: u32,
}

struct AuxBuilder {
    words: Vec<u32>,
}

impl AuxBuilder {
    fn new() -> Self {
        Self { words: Vec::new() }
    }
    fn push_f32(&mut self, values: &[f32]) -> u32 {
        let off = self.words.len() as u32;
        self.words.extend(values.iter().map(|v| v.to_bits()));
        off
    }
}

fn read_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>, EngineError> {
    let values = gguf.tensor_f32(name)?;
    if values.len() != expected {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Expert cache entry key: (layer, expert).
type ExpertKey = (usize, usize);

/// Exact chunk sizes (in slots) for a routed-expert cache of `total_slots`
/// slots packed into chunks of at most `chunk_target_bytes`: every chunk is
/// full except the last, which holds exactly the remaining slots, so the
/// allocated bytes equal `total_slots * slot_bytes` with no over-allocation.
fn expert_cache_chunk_slots(
    total_slots: usize,
    slot_bytes: usize,
    chunk_target_bytes: u64,
) -> Vec<usize> {
    if total_slots == 0 || slot_bytes == 0 {
        return Vec::new();
    }
    let slots_per_chunk = ((chunk_target_bytes / slot_bytes as u64) as usize).max(1);
    let chunk_count = total_slots.div_ceil(slots_per_chunk);
    let mut out = Vec::with_capacity(chunk_count);
    let mut remaining = total_slots;
    while remaining > 0 {
        let here = remaining.min(slots_per_chunk);
        out.push(here);
        remaining -= here;
    }
    out
}

struct ExpertCache {
    chunks: Vec<wgpu::Buffer>,
    slots_per_chunk: usize,
    slot_bytes: usize,
    keys: Vec<Option<ExpertKey>>,
    stamps: Vec<u64>,
    map: HashMap<ExpertKey, usize>,
    tick: u64,
    hits: u64,
    misses: u64,
    uploaded_bytes: u64,
}

impl ExpertCache {
    fn new(
        device: &wgpu::Device,
        total_slots: usize,
        slot_bytes: usize,
        max_buffer_bytes: u64,
    ) -> Result<Self, EngineError> {
        if total_slots == 0 || slot_bytes == 0 {
            return Err(EngineError::Inference(
                "qwen4exp gpu: empty expert cache request".into(),
            ));
        }
        let slots_per_chunk = ((CHUNK_TARGET_BYTES / slot_bytes as u64) as usize).max(1);
        let chunk_slots = expert_cache_chunk_slots(total_slots, slot_bytes, CHUNK_TARGET_BYTES);
        let mut chunks = Vec::with_capacity(chunk_slots.len());
        for (i, slots_here) in chunk_slots.into_iter().enumerate() {
            let chunk_bytes = (slots_here as u64)
                .checked_mul(slot_bytes as u64)
                .ok_or_else(|| EngineError::Inference("expert cache chunk size overflow".into()))?;
            if chunk_bytes == 0 || chunk_bytes > max_buffer_bytes {
                return Err(EngineError::UnsupportedFeature(format!(
                    "qwen4exp gpu: expert cache chunk {i} needs {chunk_bytes} bytes, exceeding the adapter buffer limit {max_buffer_bytes}; lower --moe-expert-cache-mib or --vram-budget-mib"
                )));
            }
            chunks.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("loki-qwen4-expert-cache-{i}")),
                size: chunk_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        Ok(Self {
            chunks,
            slots_per_chunk,
            slot_bytes,
            keys: vec![None; total_slots],
            stamps: vec![0; total_slots],
            map: HashMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            uploaded_bytes: 0,
        })
    }

    fn slot_location(&self, slot: usize) -> (usize, u64) {
        let chunk = slot / self.slots_per_chunk;
        let local = slot % self.slots_per_chunk;
        (chunk, (local * self.slot_bytes) as u64)
    }

    fn allocated_bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.size()).sum()
    }

    fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.misses, self.uploaded_bytes)
    }

    /// Claim a cache slot for `(layer, expert)`: returns `(slot, hit)`.
    /// On a miss the caller uploads the expert into the active buffer and
    /// mirrors it into the returned cache slot.
    fn acquire(&mut self, layer: usize, expert: usize) -> (usize, bool) {
        let key = (layer, expert);
        self.tick += 1;
        let tick = self.tick;
        if let Some(&slot) = self.map.get(&key) {
            self.stamps[slot] = tick;
            self.hits += 1;
            return (slot, true);
        }
        self.misses += 1;
        let slot = if let Some(free) = self.keys.iter().position(|k| k.is_none()) {
            free
        } else {
            let mut victim = 0usize;
            let mut oldest = u64::MAX;
            for (i, &stamp) in self.stamps.iter().enumerate() {
                if stamp < oldest {
                    oldest = stamp;
                    victim = i;
                }
            }
            victim
        };
        if let Some(old) = self.keys[slot] {
            self.map.remove(&old);
        }
        self.keys[slot] = Some(key);
        self.map.insert(key, slot);
        self.stamps[slot] = tick;
        (slot, false)
    }

    /// Drop all residency metadata after a failed staging/submit so a retry
    /// cannot treat a partially populated slot as a cache hit. Allocation and
    /// cumulative counters are kept.
    fn invalidate(&mut self) {
        for key in self.keys.iter_mut() {
            *key = None;
        }
        for stamp in self.stamps.iter_mut() {
            *stamp = 0;
        }
        self.map.clear();
        self.tick = 0;
    }
}

impl MoeW {
    fn gate_off(&self) -> usize {
        0
    }
    fn up_off(&self) -> usize {
        align4(self.gate_exps.sub_bytes)
    }
    fn down_off(&self) -> usize {
        self.up_off() + align4(self.up_exps.sub_bytes)
    }
}

/// Shared immutable GPU resources and the expert cache for one loaded model.
pub struct Qwen4ExpGpuShared {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    cfg: Qwen4ExpConfig,
    gguf: Arc<GgufFile>,
    bgl: wgpu::BindGroupLayout,
    _layout: wgpu::PipelineLayout,
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
    dummy: wgpu::Buffer,
    aux: wgpu::Buffer,
    perm: wgpu::Buffer,
    weights: Vec<Dense>,
    layers: Vec<LayerW>,
    embed: usize,
    output: usize,
    out_hc_down: usize,
    out_hc_up: usize,
    out_hc_norm: u32,
    ple: Option<PleW>,
    inv_freq_off: u32,
    cache: Mutex<ExpertCache>,
    layout_info: Qwen4ExpGpuLayout,
    dense_bytes: u64,
    uniform_arena: wgpu::Buffer,
    uniform_stride: u64,
    uniform_cursor: Mutex<u64>,
    bg_cache: Mutex<HashMap<[usize; 9], Arc<wgpu::BindGroup>>>,
}

/// Op uniform parameter words (matches `OpsParams` in `qwen4_ops.wgsl`).
#[derive(Clone, Copy)]
struct OpParams([u32; OPS_UNIFORM_WORDS]);

impl OpParams {
    fn new() -> Self {
        Self([0; OPS_UNIFORM_WORDS])
    }
    fn set(mut self, index: usize, v: u32) -> Self {
        self.0[index] = v;
        self
    }
    fn n(self, v: usize) -> Self {
        self.set(0, v as u32)
    }
    fn k(self, v: usize) -> Self {
        self.set(1, v as u32)
    }
    fn groups(self, v: usize) -> Self {
        self.set(2, v as u32)
    }
    fn gs(self, v: usize) -> Self {
        self.set(3, v as u32)
    }
    fn off(self, idx: usize, v: u32) -> Self {
        self.set(4 + idx, v)
    }
    fn a(self, v: u32) -> Self {
        self.set(12, v)
    }
    fn b(self, v: u32) -> Self {
        self.set(13, v)
    }
    fn c(self, v: u32) -> Self {
        self.set(14, v)
    }
    fn d(self, v: u32) -> Self {
        self.set(15, v)
    }
    fn e(self, v: u32) -> Self {
        self.set(16, v)
    }
    fn g(self, v: u32) -> Self {
        self.set(18, v)
    }
    fn h(self, v: u32) -> Self {
        self.set(19, v)
    }
    fn f0(self, v: f32) -> Self {
        self.set(20, v.to_bits())
    }
    fn f1(self, v: f32) -> Self {
        self.set(21, v.to_bits())
    }
}

/// One compute dispatch queued in a batch: pipeline entry, cached bind group
/// (dynamic uniform offset already resolved) and workgroup grid.
struct DispatchRec {
    entry: &'static str,
    bg: Arc<wgpu::BindGroup>,
    offset: u32,
    grid: (u32, u32),
}

/// One command encoder accumulating compute dispatches. Uniform parameters
/// are packed stride-aligned and uploaded once at submit into the shared
/// uniform arena; a single compute pass encodes every dispatch in order.
struct Batch<'a> {
    shared: &'a Qwen4ExpGpuShared,
    gpu_id: u64,
    base: u64,
    uniform: Vec<u8>,
    records: Vec<DispatchRec>,
    encoder: wgpu::CommandEncoder,
    error: Option<String>,
}

impl<'a> Batch<'a> {
    fn new(shared: &'a Qwen4ExpGpuShared, gpu_id: u64) -> Self {
        let base = shared.reserve_uniform_region();
        Self {
            shared,
            gpu_id,
            base,
            uniform: Vec::new(),
            records: Vec::new(),
            encoder: shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-qwen4-gpu"),
                }),
            error: None,
        }
    }

    fn dispatch(
        &mut self,
        entry: &'static str,
        uniform: &[u32],
        buffers: [&wgpu::Buffer; 8],
        grid: (u32, u32),
    ) {
        if grid.0 == 0 || grid.1 == 0 {
            return;
        }
        if self.error.is_some() {
            return;
        }
        let stride = self.shared.uniform_stride as usize;
        let slot = self.uniform.len();
        if slot + stride > BATCH_UNIFORM_SLOTS * stride {
            self.error = Some(format!(
                "qwen4exp gpu: batch dispatch budget exceeded at '{entry}' ({} dispatches; max {BATCH_UNIFORM_SLOTS})",
                self.records.len()
            ));
            return;
        }
        self.uniform
            .extend_from_slice(bytemuck::cast_slice(uniform));
        self.uniform.resize(slot + stride, 0);
        let bg = self.shared.bind_group_for(self.gpu_id, buffers);
        let offset = self.base + slot as u64;
        self.records.push(DispatchRec {
            entry,
            bg,
            offset: offset as u32,
            grid,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        w_word_off: u32,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
    ) {
        self.gemv_epi(
            kind, weight, rows, cols, w_word_off, x_buf, x_off, y_buf, y_off, 0, 0.0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_epi(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        w_word_off: u32,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        epilogue: u32,
        fval: f32,
    ) {
        let Some(entry) = kind.dense_entry() else {
            self.error
                .get_or_insert_with(|| format!("qwen4exp gpu: {kind:?} is not a dense GEMV kind"));
            return;
        };
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = w_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[5] = epilogue;
        p[6] = fval.to_bits();
        let d = &self.shared.dummy;
        self.dispatch(
            entry,
            &p,
            [weight, x_buf, y_buf, d, d, d, d, d],
            row_grid(rows),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_epi_rows(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        w_word_off: u32,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        epilogue: u32,
        fval: f32,
        epi_rows: u32,
    ) {
        let Some(entry) = kind.dense_entry() else {
            self.error
                .get_or_insert_with(|| format!("qwen4exp gpu: {kind:?} is not a dense GEMV kind"));
            return;
        };
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = w_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[5] = epilogue;
        p[6] = fval.to_bits();
        p[11] = epi_rows;
        let d = &self.shared.dummy;
        self.dispatch(
            entry,
            &p,
            [weight, x_buf, y_buf, d, d, d, d, d],
            row_grid(rows),
        );
    }

    /// Batched dense GEMM over `tokens` (<= 8) sharing each weight row read
    /// across tokens; per-token results match `gemv_*` bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        w_word_off: u32,
        buf: &wgpu::Buffer,
        x_off: u32,
        y_off: u32,
        token_stride: u32,
        tokens: usize,
    ) {
        self.gemm_epi(
            kind,
            weight,
            rows,
            cols,
            w_word_off,
            buf,
            x_off,
            y_off,
            token_stride,
            tokens,
            0,
            0.0,
            0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_epi(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        w_word_off: u32,
        buf: &wgpu::Buffer,
        x_off: u32,
        y_off: u32,
        token_stride: u32,
        tokens: usize,
        epilogue: u32,
        fval: f32,
        epi_rows: u32,
    ) {
        let entry = match kind {
            GemvKind::Q8_0 => "gemm_q8_0",
            GemvKind::F32 => "gemm_f32",
            _ => {
                self.error.get_or_insert_with(|| {
                    format!("qwen4exp gpu: {kind:?} is not a dense GEMM kind")
                });
                return;
            }
        };
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = w_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[5] = epilogue;
        p[6] = fval.to_bits();
        p[9] = token_stride;
        p[10] = token_stride;
        p[11] = epi_rows;
        p[12] = tokens as u32;
        let d = &self.shared.dummy;
        self.dispatch(entry, &p, [weight, buf, buf, d, d, d, d, d], row_grid(rows));
    }

    /// Fused hyper-connection up projection + sigmoid + stream mixing.
    #[allow(clippy::too_many_arguments)]
    fn hc_up_mix(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        xn_buf: &wgpu::Buffer,
        xn_off: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        streams: usize,
        token_stride: u32,
        tokens: usize,
    ) {
        let entry = match kind {
            GemvKind::Q8_0 => "hc_up_mix_q8_0",
            GemvKind::F32 => "hc_up_mix_f32",
            _ => {
                self.error.get_or_insert_with(|| {
                    format!("qwen4exp gpu: {kind:?} is not a hyper-connection up kind")
                });
                return;
            }
        };
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[3] = x_off;
        p[4] = y_off;
        p[7] = xn_off;
        p[8] = streams as u32;
        p[9] = token_stride;
        p[12] = tokens as u32;
        let d = &self.shared.dummy;
        self.dispatch(
            entry,
            &p,
            [weight, x_buf, xn_buf, y_buf, d, d, d, d],
            (rows as u32, tokens as u32),
        );
    }

    /// Rank-batched gate+up expert GEMV with fused SiLU(gate)*up output.
    #[allow(clippy::too_many_arguments)]
    fn experts_gate_up(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        ranks: u32,
        rows: usize,
        cols: usize,
        gate_word_off: u32,
        up_word_off: u32,
        rank_words: u32,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        x_rank_stride: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        y_rank_stride: u32,
    ) {
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = gate_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[7] = up_word_off;
        p[8] = rank_words;
        p[9] = x_rank_stride;
        p[10] = y_rank_stride;
        let d = &self.shared.dummy;
        self.dispatch(
            kind.expert_gate_up_entry(),
            &p,
            [weight, x_buf, y_buf, d, d, d, d, d],
            (rows as u32, ranks),
        );
    }

    /// Rank-batched down expert GEMV writing unweighted per-rank outputs.
    #[allow(clippy::too_many_arguments)]
    fn experts_down(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        ranks: u32,
        rows: usize,
        cols: usize,
        down_word_off: u32,
        rank_words: u32,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        x_rank_stride: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        y_rank_stride: u32,
    ) {
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = down_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[8] = rank_words;
        p[9] = x_rank_stride;
        p[10] = y_rank_stride;
        let d = &self.shared.dummy;
        self.dispatch(
            kind.expert_down_entry(),
            &p,
            [weight, x_buf, y_buf, d, d, d, d, d],
            (rows as u32, ranks),
        );
    }

    /// Batched routed-experts gate+up across `top_k * tokens` rank slots
    /// (rank = token * top_k + rank_in_token), with per-token input/output
    /// slices and fused SiLU(gate)*up.
    #[allow(clippy::too_many_arguments)]
    fn experts_gate_up_batched(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        ranks: u32,
        top_k: u32,
        rows: usize,
        cols: usize,
        gate_word_off: u32,
        up_word_off: u32,
        rank_words: u32,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        x_token_stride: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        y_token_stride: u32,
        y_inner_stride: u32,
    ) {
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = gate_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[7] = up_word_off;
        p[8] = rank_words;
        p[9] = x_token_stride;
        p[10] = y_token_stride;
        p[12] = top_k;
        p[13] = 0;
        p[14] = y_inner_stride;
        let d = &self.shared.dummy;
        self.dispatch(
            kind.expert_gate_up_entry(),
            &p,
            [weight, x_buf, y_buf, d, d, d, d, d],
            (rows as u32, ranks),
        );
    }

    /// Batched routed-experts down across `top_k * tokens` rank slots.
    #[allow(clippy::too_many_arguments)]
    fn experts_down_batched(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        ranks: u32,
        top_k: u32,
        rows: usize,
        cols: usize,
        down_word_off: u32,
        rank_words: u32,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        x_token_stride: u32,
        x_inner_stride: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        y_token_stride: u32,
        y_inner_stride: u32,
    ) {
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = down_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[8] = rank_words;
        p[9] = x_token_stride;
        p[10] = y_token_stride;
        p[12] = top_k;
        p[13] = x_inner_stride;
        p[14] = y_inner_stride;
        let d = &self.shared.dummy;
        self.dispatch(
            kind.expert_down_entry(),
            &p,
            [weight, x_buf, y_buf, d, d, d, d, d],
            (rows as u32, ranks),
        );
    }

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

    #[allow(clippy::too_many_arguments)]
    fn ops(
        &mut self,
        entry: &'static str,
        params: OpParams,
        buffers: [&wgpu::Buffer; 8],
        grid: (u32, u32),
    ) {
        self.dispatch(entry, &params.0, buffers, grid);
    }

    fn submit(&mut self) -> Result<(), EngineError> {
        if let Some(error) = self.error.take() {
            // Leave the batch clean and reusable after a failed submit: stale
            // records/uniform words must not be encoded with a later submit.
            self.records.clear();
            self.uniform.clear();
            self.base = self.shared.reserve_uniform_region();
            return Err(EngineError::Inference(error));
        }
        if !self.records.is_empty() {
            self.shared
                .queue
                .write_buffer(&self.shared.uniform_arena, self.base, &self.uniform);
            {
                let mut pass = self
                    .encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-qwen4-gpu"),
                        timestamp_writes: None,
                    });
                for rec in &self.records {
                    let pipeline = self.shared.pipes.get(rec.entry).unwrap_or_else(|| {
                        panic!("qwen4exp gpu: missing pipeline '{}'", rec.entry)
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, rec.bg.as_ref(), &[rec.offset]);
                    pass.dispatch_workgroups(rec.grid.0, rec.grid.1, 1);
                }
            }
            self.records.clear();
            self.uniform.clear();
        }
        let next = self
            .shared
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("loki-qwen4-gpu"),
            });
        let finished = std::mem::replace(&mut self.encoder, next).finish();
        self.shared.queue.submit(Some(finished));
        self.base = self.shared.reserve_uniform_region();
        Ok(())
    }
}

fn make_pipe(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &'static str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module,
        entry_point: entry,
        compilation_options: Default::default(),
    })
}

/// Flush helper: submit an empty queue batch to release growable staging
/// memory accumulated by `queue.write_buffer` during weight upload.
fn flush_writes(queue: &wgpu::Queue) {
    queue.submit(None::<wgpu::CommandBuffer>);
}

fn validate_gpu_geometry(cfg: &Qwen4ExpConfig) -> Result<(), EngineError> {
    let unsupported = |msg: String| EngineError::UnsupportedFeature(format!("qwen4exp gpu: {msg}"));
    if cfg.n_embd == 0 || cfg.n_layer == 0 || cfg.n_vocab == 0 {
        return Err(unsupported("zero hidden/layer/vocab dimension".into()));
    }
    if cfg.n_expert == 0 || cfg.n_expert > 2056 {
        return Err(unsupported(format!(
            "expert count {} is outside the 1..=2056 routing kernel range",
            cfg.n_expert
        )));
    }
    if cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_expert {
        return Err(unsupported(format!(
            "expert_used_count {} is outside 1..=expert_count {}",
            cfg.n_expert_used, cfg.n_expert
        )));
    }
    if cfg.hc_count != HC_STREAMS {
        return Err(unsupported(format!(
            "hyper-connection stream count {} is not supported (expected {HC_STREAMS})",
            cfg.hc_count
        )));
    }
    if cfg.head_dim == 0 || cfg.head_dim > 256 {
        return Err(unsupported(format!(
            "attention head_dim {} is outside the 1..=256 kernel range",
            cfg.head_dim
        )));
    }
    if cfg.indexer_head_dim == 0 || cfg.indexer_head_dim > 256 {
        return Err(unsupported(format!(
            "indexer head_dim {} is outside the 1..=256 kernel range",
            cfg.indexer_head_dim
        )));
    }
    if cfg.rope_dim == 0 || cfg.rope_dim % 2 != 0 || cfg.rope_dim > cfg.head_dim {
        return Err(unsupported(format!(
            "partial RoPE dim {} is not a positive even value <= head_dim {}",
            cfg.rope_dim, cfg.head_dim
        )));
    }
    if cfg.qsa_layers() > 0 {
        if cfg.rope_dim > cfg.indexer_head_dim {
            return Err(unsupported(format!(
                "partial RoPE dim {} exceeds indexer head dim {}",
                cfg.rope_dim, cfg.indexer_head_dim
            )));
        }
        if cfg.n_head_kv == 0 || cfg.n_head % cfg.n_head_kv != 0 {
            return Err(unsupported(format!(
                "query/kv head counts {} / {} are not divisible",
                cfg.n_head, cfg.n_head_kv
            )));
        }
        if cfg.indexer_compress_ratio == 0 || cfg.indexer_heads == 0 || cfg.indexer_budget == 0 {
            return Err(unsupported(
                "indexer heads/budget/compression ratio must be positive".into(),
            ));
        }
        let ratio = cfg.indexer_compress_ratio;
        let budget_blocks = cfg.indexer_budget / ratio;
        let max_attended = budget_blocks
            .saturating_mul(ratio)
            .saturating_add(ratio.saturating_sub(1));
        if max_attended > MAX_ATTENDED {
            return Err(unsupported(format!(
                "indexer budget {} with compression ratio {ratio} needs up to {max_attended} attended positions; the GPU attention kernel supports at most {MAX_ATTENDED}",
                cfg.indexer_budget
            )));
        }
    }
    if cfg.gdn_layers() > 0 {
        if cfg.gdn_head_dim == 0
            || cfg.gdn_k_heads == 0
            || cfg.gdn_v_heads == 0
            || cfg.gdn_v_heads % cfg.gdn_k_heads != 0
        {
            return Err(unsupported(format!(
                "gated-delta head geometry k_heads={} v_heads={} head_dim={} is invalid",
                cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_head_dim
            )));
        }
        if cfg.gdn_conv_kernel != 4 {
            return Err(unsupported(format!(
                "gated-delta convolution kernel {} is not supported (expected 4)",
                cfg.gdn_conv_kernel
            )));
        }
    }
    if cfg.n_expert == 0
        || cfg.n_expert_used == 0
        || cfg.n_expert_used > cfg.n_expert
        || cfg.n_ff_expert == 0
        || cfg.n_ff_shared == 0
    {
        return Err(unsupported(format!(
            "MoE geometry experts={} top_k={} ff={} shared_ff={} is invalid",
            cfg.n_expert, cfg.n_expert_used, cfg.n_ff_expert, cfg.n_ff_shared
        )));
    }
    if cfg.ple_layers.contains(&PLE_LAYER) && (cfg.ple_conv_kernel != 4 || cfg.ple_ngram_size == 0)
    {
        return Err(unsupported(format!(
            "PLE convolution kernel {} / n-gram stride {} is not supported",
            cfg.ple_conv_kernel, cfg.ple_ngram_size
        )));
    }
    Ok(())
}

/// Device-limit and byte-size accounting for one runner's GPU buffers.
#[derive(Debug)]
struct CapacitySizes {
    scratch_bytes: u64,
    state_bytes: u64,
    readback_bytes: u64,
    max_blocks: usize,
}

fn check_gpu_buffer_limit(
    label: &str,
    bytes: u64,
    max_buffer_bytes: u64,
    max_binding_bytes: u64,
) -> Result<(), EngineError> {
    let limit = max_buffer_bytes.min(max_binding_bytes);
    if bytes == 0 || bytes > limit {
        return Err(EngineError::UnsupportedFeature(format!(
            "qwen4exp gpu: {label} needs {bytes} bytes, exceeding the adapter buffer/storage-binding limit {limit} bytes (max_buffer_size={max_buffer_bytes}, max_storage_buffer_binding_size={max_binding_bytes}); reduce --ctx-size / context capacity or the number of slots"
        )));
    }
    Ok(())
}

/// Validate that a context capacity fits the adapter's buffer/binding limits
/// and the u32 word offsets used by the kernels, returning the exact per-slot
/// byte sizes for budget accounting.
fn validate_gpu_capacity(
    cfg: &Qwen4ExpConfig,
    capacity: usize,
    max_buffer_bytes: u64,
    max_binding_bytes: u64,
) -> Result<CapacitySizes, EngineError> {
    if capacity == 0 {
        return Err(EngineError::Inference(
            "qwen4exp context capacity must be positive".into(),
        ));
    }
    let ratio = cfg.indexer_compress_ratio.max(1) as u64;
    let cap = capacity as u64;
    let blocks = cap / ratio + 1;
    let qsa = cfg.qsa_layers() as u64;
    let kvdim = cfg.kv_dim() as u64;
    let idim = cfg.indexer_head_dim as u64;
    let kv_words = qsa
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(kvdim))
        .ok_or_else(|| EngineError::Inference("KV cache word count overflow".into()))?;
    let pooled_words = qsa
        .checked_mul(blocks)
        .and_then(|v| v.checked_mul(idim))
        .ok_or_else(|| EngineError::Inference("indexer pool word count overflow".into()))?;
    let tail_words = qsa
        .checked_mul(idim)
        .ok_or_else(|| EngineError::Inference("indexer tail word count overflow".into()))?;
    let gdn_conv_len = (cfg.gdn_conv_channels() * 3) as u64;
    let ssm_len = (cfg.gdn_v_heads as u64)
        .checked_mul(cfg.gdn_head_dim as u64)
        .and_then(|v| v.checked_mul(cfg.gdn_head_dim as u64))
        .ok_or_else(|| EngineError::Inference("GDN state word count overflow".into()))?;
    let gdn_words = (cfg.gdn_layers() as u64)
        .checked_mul(gdn_conv_len + ssm_len)
        .ok_or_else(|| EngineError::Inference("GDN state word count overflow".into()))?;
    let ple_words = if cfg.ple_layers.contains(&PLE_LAYER) {
        (cfg.hc_width() as u64)
            .checked_mul((cfg.ple_conv_kernel - 1) as u64)
            .and_then(|v| v.checked_mul(cfg.ple_ngram_size as u64))
            .ok_or_else(|| EngineError::Inference("PLE history word count overflow".into()))?
    } else {
        0
    };
    for (label, words) in [
        ("sparse KV cache (K or V)", kv_words),
        ("indexer block pool", pooled_words),
        ("indexer tail", tail_words),
        ("GDN state", gdn_words),
        ("PLE history", ple_words),
    ] {
        if words > u32::MAX as u64 {
            return Err(EngineError::UnsupportedFeature(format!(
                "qwen4exp gpu: {label} for context capacity {capacity} needs {words} words, exceeding u32 word offsets; reduce --ctx-size"
            )));
        }
    }
    // build_scratch validates u32 word offsets and all activation/logits sizes.
    let so = build_scratch(cfg, capacity)?;
    let scratch_bytes = so.total_words as u64 * 4 * PREFILL_CHUNK_TOKENS as u64;
    check_gpu_buffer_limit(
        "activation scratch/logits arena",
        scratch_bytes,
        max_buffer_bytes,
        max_binding_bytes,
    )?;
    for (label, words) in [
        ("sparse KV cache buffer", kv_words),
        ("indexer block pool buffer", pooled_words),
        ("indexer tail buffer", tail_words),
        ("GDN state buffer", gdn_words),
        ("PLE history buffer", ple_words),
    ] {
        let bytes = words.saturating_mul(4);
        if bytes > 0 {
            check_gpu_buffer_limit(label, bytes, max_buffer_bytes, max_binding_bytes)?;
        }
    }
    let max_blocks = blocks as usize;
    let router_rb_bytes = ((cfg.n_expert_used.max(1) + 1) * PREFILL_CHUNK_TOKENS).max(4) as u64 * 4;
    let logits_rb_bytes = cfg.n_vocab.max(4) as u64 * 4;
    for (label, bytes) in [
        ("router readback buffer", router_rb_bytes),
        ("logits readback buffer", logits_rb_bytes),
    ] {
        check_gpu_buffer_limit(label, bytes, max_buffer_bytes, max_binding_bytes)?;
    }
    let readback_bytes = router_rb_bytes + logits_rb_bytes;
    Ok(CapacitySizes {
        scratch_bytes,
        state_bytes: state_bytes(cfg, capacity) as u64,
        readback_bytes,
        max_blocks,
    })
}

impl Qwen4ExpGpuShared {
    /// Load the architecture's dense weights into VRAM, build the wgpu
    /// pipelines and allocate the routed-expert cache.
    ///
    /// `capacity` is the KV/state context capacity per slot and `slots` the
    /// number of engine slots (used only for VRAM budget accounting).
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: Qwen4ExpConfig,
        capacity: usize,
        slots: usize,
        vram_budget_mib: Option<u64>,
        moe_cache_mib: Option<u64>,
    ) -> Result<Arc<Self>, EngineError> {
        validate_gpu_geometry(&cfg)?;
        if capacity == 0 {
            return Err(EngineError::Inference(
                "qwen4exp context capacity must be positive".into(),
            ));
        }
        if slots == 0 {
            return Err(EngineError::Inference(
                "qwen4exp GPU runner needs at least one slot".into(),
            ));
        }
        let (adapter, device, queue) = create_gpu_device()
            .map_err(|e| EngineError::Inference(format!("qwen4exp gpu: {e}")))?;
        let limits = device.limits();
        let max_buffer_bytes = limits.max_buffer_size;
        let max_storage_bind = limits.max_storage_buffer_binding_size as u64;
        let max_binding_bytes = max_buffer_bytes.min(max_storage_bind);
        let cap_sizes = validate_gpu_capacity(&cfg, capacity, max_buffer_bytes, max_binding_bytes)?;
        // Catch wgpu validation/OOM errors as clean EngineErrors instead of
        // letting the uncaptured-error handler panic (e.g. VRAM exhaustion on
        // a card smaller than the requested expert cache).
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let hidden = cfg.n_embd;
        let width = cfg.hc_width();
        let hd = cfg.gdn_head_dim;
        let k_heads = cfg.gdn_k_heads;
        let v_heads = cfg.gdn_v_heads;
        let per_key = v_heads / k_heads.max(1);
        let perm: Vec<usize> = (0..v_heads)
            .map(|h| (h % per_key) * k_heads + h / per_key)
            .collect();

        let mut dense: Vec<Dense> = Vec::new();
        let mut dense_bytes: u64 = 0;
        let mut added_since_flush: u64 = 0;
        let mut add_dense_many = |names: &[&str]| -> Result<usize, EngineError> {
            let mut kind: Option<GemvKind> = None;
            let mut cols_total: usize = 0;
            let mut rows_total: usize = 0;
            let mut payload: Vec<u8> = Vec::new();
            let mut converted_any = false;
            for name in names {
                let info = gguf
                    .tensor(name)
                    .ok_or_else(|| EngineError::MissingTensor((*name).to_string()))?;
                let cols = info.ne(0) as usize;
                let rows = info.rows() as usize;
                let bytes = gguf.tensor_bytes(name)?;
                let this_kind = match info.ty {
                    GgmlType::Q8_0 => GemvKind::Q8_0,
                    GgmlType::F32 => GemvKind::F32,
                    GgmlType::BF16 => GemvKind::F32,
                    other => {
                        return Err(EngineError::UnsupportedFeature(format!(
                            "qwen4exp gpu: dense tensor '{name}' uses unsupported type {other:?}"
                        )))
                    }
                };
                match kind {
                    None => {
                        kind = Some(this_kind);
                        cols_total = cols;
                    }
                    Some(k) => {
                        if k != this_kind || cols != cols_total {
                            return Err(EngineError::Inference(format!(
                                "qwen4exp gpu: cannot concatenate dense tensor '{name}' (kind {this_kind:?}, cols {cols}) with kind {k:?}, cols {cols_total}"
                            )));
                        }
                    }
                }
                let row_bytes = this_kind.row_bytes(cols).map_err(EngineError::Inference)?;
                if row_bytes % 4 != 0 {
                    return Err(EngineError::Inference(format!(
                        "qwen4exp gpu: tensor '{name}' row stride {row_bytes} is not word-aligned"
                    )));
                }
                match info.ty {
                    GgmlType::Q8_0 | GgmlType::F32 => {
                        let expected = rows.checked_mul(row_bytes).ok_or_else(|| {
                            EngineError::Inference("tensor byte size overflow".into())
                        })?;
                        if bytes.len() != expected {
                            return Err(EngineError::Inference(format!(
                                "qwen4exp gpu: tensor '{name}' has {} bytes, expected {expected}",
                                bytes.len()
                            )));
                        }
                        payload.extend_from_slice(bytes);
                    }
                    GgmlType::BF16 => {
                        let expected = rows
                            .checked_mul(cols)
                            .and_then(|n| n.checked_mul(2))
                            .ok_or_else(|| {
                                EngineError::Inference("tensor byte size overflow".into())
                            })?;
                        if bytes.len() != expected {
                            return Err(EngineError::Inference(format!(
                                "qwen4exp gpu: BF16 tensor '{name}' has {} bytes, expected {expected}",
                                bytes.len()
                            )));
                        }
                        converted_any = true;
                        for pair in bytes.chunks_exact(2) {
                            let bits = u16::from_le_bytes([pair[0], pair[1]]);
                            payload.extend_from_slice(&bf16_to_f32(bits).to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
                rows_total = rows_total.saturating_add(rows);
            }
            let kind =
                kind.ok_or_else(|| EngineError::Inference("empty dense tensor list".into()))?;
            if payload.len() as u64 > max_binding_bytes {
                return Err(EngineError::UnsupportedFeature(format!(
                    "qwen4exp gpu: dense tensor group '{}' ({} bytes) exceeds the adapter buffer/storage-binding limit {max_binding_bytes} (max_buffer_size={max_buffer_bytes}, max_storage_buffer_binding_size={max_storage_bind})",
                    names.join("+"),
                    payload.len()
                )));
            }
            let label = if converted_any {
                "loki-qwen4-dense-c"
            } else {
                "loki-qwen4-dense"
            };
            let buf = storage_init(&device, label, &payload);
            let stored = buf.size();
            let idx = dense.len();
            dense.push(Dense {
                buf,
                kind,
                rows: rows_total,
                cols: cols_total,
            });
            dense_bytes = dense_bytes.saturating_add(stored);
            added_since_flush = added_since_flush.saturating_add(stored);
            if added_since_flush >= 256 * 1024 * 1024 {
                flush_writes(&queue);
                added_since_flush = 0;
            }
            Ok(idx)
        };

        let mut aux = AuxBuilder::new();
        let mut layers: Vec<LayerW> = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            let p = format!("blk.{layer}.");
            let attn_hc_norm =
                aux.push_f32(&read_vec(&gguf, &format!("{p}hc_attn_norm.weight"), width)?);
            let ffn_hc_norm =
                aux.push_f32(&read_vec(&gguf, &format!("{p}hc_ffn_norm.weight"), width)?);
            let shexp_score_off = aux.push_f32(&read_vec(
                &gguf,
                &format!("{p}ffn_gate_inp_shexp.weight"),
                hidden,
            )?);

            let p0 = format!("{p}hc_attn_down_inject.weight");
            let hc_attn_down = add_dense_many(&[&p0])?;
            let p0 = format!("{p}hc_attn_up.weight");
            let hc_attn_up = add_dense_many(&[&p0])?;
            let p0 = format!("{p}hc_ffn_down_inject.weight");
            let hc_ffn_down = add_dense_many(&[&p0])?;
            let p0 = format!("{p}hc_ffn_up.weight");
            let hc_ffn_up = add_dense_many(&[&p0])?;

            let mixer = if cfg.is_qsa(layer) {
                let q_norm_off = aux.push_f32(&read_vec(
                    &gguf,
                    &format!("{p}attn_q_norm.weight"),
                    cfg.head_dim,
                )?);
                let k_norm_off = aux.push_f32(&read_vec(
                    &gguf,
                    &format!("{p}attn_k_norm.weight"),
                    cfg.head_dim,
                )?);
                let iq_norm_off = aux.push_f32(&read_vec(
                    &gguf,
                    &format!("{p}indexer.q_norm.weight"),
                    cfg.indexer_head_dim,
                )?);
                let ik_norm_off = aux.push_f32(&read_vec(
                    &gguf,
                    &format!("{p}indexer.k_norm.weight"),
                    cfg.indexer_head_dim,
                )?);
                let n0 = format!("{p}attn_q.weight");
                let n1 = format!("{p}attn_k.weight");
                let n2 = format!("{p}attn_v.weight");
                let attn_qkv = add_dense_many(&[n0.as_str(), n1.as_str(), n2.as_str()])?;
                let n0 = format!("{p}attn_output.weight");
                let attn_out = add_dense_many(&[n0.as_str()])?;
                let n0 = format!("{p}indexer.q_proj.weight");
                let n1 = format!("{p}indexer.k_proj.weight");
                let indexer_qk = add_dense_many(&[n0.as_str(), n1.as_str()])?;
                MixerW::Qsa(QsaLayerW {
                    attn_qkv,
                    attn_out,
                    indexer_qk,
                    q_norm_off,
                    k_norm_off,
                    iq_norm_off,
                    ik_norm_off,
                })
            } else {
                let raw_a = read_vec(&gguf, &format!("{p}ssm_a"), v_heads)?;
                let mut ssm_a = vec![0.0f32; v_heads];
                for (h, dst) in ssm_a.iter_mut().enumerate() {
                    let value = raw_a[perm[h]];
                    if !value.is_finite() || value >= 0.0 {
                        return Err(EngineError::UnsupportedFeature(format!(
                            "{p}ssm_a[{h}] = {value}; expected a strictly negative decay rate"
                        )));
                    }
                    *dst = value;
                }
                let raw_dt = read_vec(&gguf, &format!("{p}ssm_dt.bias"), v_heads)?;
                let dt_bias: Vec<f32> = perm.iter().map(|&row| raw_dt[row]).collect();
                let norm = read_vec(&gguf, &format!("{p}ssm_norm.weight"), hd)?;
                let channels = cfg.gdn_conv_channels();
                let raw_conv = read_vec(&gguf, &format!("{p}ssm_conv1d.weight"), channels * 4)?;
                let key_dim = cfg.gdn_key_dim();
                let mut conv_taps = vec![0.0f32; channels * 4];
                for c in 0..channels {
                    let stored = if c < 2 * key_dim {
                        c
                    } else {
                        let r = c - 2 * key_dim;
                        2 * key_dim + perm[r / hd] * hd + r % hd
                    };
                    conv_taps[c * 4..c * 4 + 4]
                        .copy_from_slice(&raw_conv[stored * 4..stored * 4 + 4]);
                }
                let ssma_off = aux.push_f32(&ssm_a);
                let dt_bias_off = aux.push_f32(&dt_bias);
                let ssm_norm_off = aux.push_f32(&norm);
                let conv_taps_off = aux.push_f32(&conv_taps);
                let n0 = format!("{p}attn_qkv_gate.weight");
                let n1 = format!("{p}ssm_beta_alpha.weight");
                let qkv_beta = add_dense_many(&[n0.as_str(), n1.as_str()])?;
                let n0 = format!("{p}ssm_out.weight");
                let ssm_out = add_dense_many(&[n0.as_str()])?;
                MixerW::Gdn(GdnLayerW {
                    qkv_beta,
                    ssm_out,
                    ssma_off,
                    dt_bias_off,
                    ssm_norm_off,
                    conv_taps_off,
                })
            };

            let n0 = format!("{p}ffn_gate_inp.weight");
            let gate_inp = add_dense_many(&[n0.as_str()])?;
            let n0 = format!("{p}ffn_gate_shexp.weight");
            let n1 = format!("{p}ffn_up_shexp.weight");
            let sh_gateup = add_dense_many(&[n0.as_str(), n1.as_str()])?;
            let n0 = format!("{p}ffn_down_shexp.weight");
            let sh_down = add_dense_many(&[n0.as_str()])?;
            let gate_exps = ExpertTensor::new(
                &gguf,
                &format!("{p}ffn_gate_exps.weight"),
                cfg.n_expert,
                cfg.n_ff_expert,
            )?;
            let up_exps = ExpertTensor::new(
                &gguf,
                &format!("{p}ffn_up_exps.weight"),
                cfg.n_expert,
                cfg.n_ff_expert,
            )?;
            let down_exps = ExpertTensor::new(
                &gguf,
                &format!("{p}ffn_down_exps.weight"),
                cfg.n_expert,
                hidden,
            )?;
            if gate_exps.kind != up_exps.kind || gate_exps.cols != up_exps.cols {
                return Err(EngineError::Inference(format!(
                    "qwen4exp gpu: layer {layer} gate/up expert tensors differ in layout"
                )));
            }
            let slot_need = align4(gate_exps.sub_bytes)
                + align4(up_exps.sub_bytes)
                + align4(down_exps.sub_bytes);
            layers.push(LayerW {
                attn_hc_norm,
                ffn_hc_norm,
                hc_attn_down,
                hc_attn_up,
                hc_ffn_down,
                hc_ffn_up,
                mixer,
                moe: MoeW {
                    gate_inp,
                    shexp_score_off,
                    sh_gateup,
                    sh_down,
                    gate_exps,
                    up_exps,
                    down_exps,
                    slot_need,
                },
            });
        }

        let n0 = "token_embd.weight";
        let embed = add_dense_many(&[n0])?;
        let n0 = "output.weight";
        let output = add_dense_many(&[n0])?;
        let n0 = "output_hc_down.weight";
        let out_hc_down = add_dense_many(&[n0])?;
        let n0 = "output_hc_up.weight";
        let out_hc_up = add_dense_many(&[n0])?;
        let out_hc_norm = aux.push_f32(&read_vec(&gguf, "output_hc_norm.weight", width)?);

        let ple = if cfg.ple_layers.contains(&PLE_LAYER) {
            let p = format!("blk.{PLE_LAYER}.");
            let norm_key =
                aux.push_f32(&read_vec(&gguf, &format!("{p}ple_norm_key.weight"), width)?);
            let norm_query = aux.push_f32(&read_vec(
                &gguf,
                &format!("{p}ple_norm_query.weight"),
                width,
            )?);
            let norm_conv = aux.push_f32(&read_vec(
                &gguf,
                &format!("{p}ple_norm_conv.weight"),
                width,
            )?);
            let bytes = gguf.tensor_bytes(&format!("{p}ple_conv1d.weight"))?;
            let expected = width * 4 * 2;
            if bytes.len() != expected {
                return Err(EngineError::Inference(format!(
                    "tensor '{p}ple_conv1d.weight' has {} bytes, expected {expected}",
                    bytes.len()
                )));
            }
            let mut conv = vec![0.0f32; width * 4];
            for c in 0..width {
                for j in 0..4 {
                    let off = (c * 4 + j) * 2;
                    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    conv[c * 4 + j] = bf16_to_f32(bits);
                }
            }
            let conv_taps = aux.push_f32(&conv);
            let n0 = format!("{p}ple_key.weight");
            let n1 = format!("{p}ple_value.weight");
            let keyvalue = add_dense_many(&[n0.as_str(), n1.as_str()])?;
            Some(PleW {
                keyvalue,
                norm_key,
                norm_query,
                norm_conv,
                conv_taps,
            })
        } else {
            None
        };
        let inv_freq_off = aux.push_f32(&rope_inv_freq(cfg.rope_theta, cfg.rope_dim));
        drop(add_dense_many);

        // ---- expert cache sizing ----
        let slot_bytes = layers
            .iter()
            .map(|l| l.moe.slot_need)
            .max()
            .unwrap_or(0)
            .max(4);
        check_gpu_buffer_limit(
            "routed expert slot",
            slot_bytes as u64,
            max_buffer_bytes,
            max_storage_bind,
        )?;
        let routed_total: u64 = layers
            .iter()
            .map(|l| {
                l.moe
                    .gate_exps
                    .total_bytes
                    .saturating_add(l.moe.up_exps.total_bytes)
                    .saturating_add(l.moe.down_exps.total_bytes)
            })
            .sum();
        let top_k = cfg.n_expert_used.max(1) as u64;
        let active_bytes = top_k
            .checked_mul(slot_bytes as u64)
            .ok_or_else(|| EngineError::Inference("active expert buffer size overflow".into()))?;
        let batch_active_bytes = active_bytes
            .checked_mul(PREFILL_CHUNK_TOKENS as u64)
            .ok_or_else(|| {
                EngineError::Inference("batched active expert buffer size overflow".into())
            })?;
        for (label, bytes) in [
            ("active expert buffer", active_bytes),
            ("batched active expert buffer", batch_active_bytes),
        ] {
            check_gpu_buffer_limit(label, bytes, max_buffer_bytes, max_storage_bind)?;
        }
        let min_align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let uniform_stride = (min_align.max(256) + 255) / 256 * 256;
        let arena_slots = (UNIFORM_ARENA_BYTES / uniform_stride).max(BATCH_UNIFORM_SLOTS as u64);
        let arena_bytes = arena_slots * uniform_stride;
        if uniform_stride * BATCH_UNIFORM_SLOTS as u64 > arena_bytes {
            return Err(EngineError::UnsupportedFeature(
                "qwen4exp gpu: uniform alignment exceeds the uniform arena".into(),
            ));
        }
        let state_slot_bytes = cap_sizes.state_bytes;
        let scratch_bytes = cap_sizes.scratch_bytes;
        let readback_bytes = cap_sizes.readback_bytes;
        let per_slot = state_slot_bytes
            .checked_add(scratch_bytes)
            .and_then(|v| v.checked_add(active_bytes))
            .and_then(|v| v.checked_add(batch_active_bytes))
            .and_then(|v| v.checked_add(readback_bytes))
            .ok_or_else(|| EngineError::Inference("per-slot GPU memory size overflow".into()))?;
        let slots_u64 = slots as u64;
        let slots_total = per_slot
            .checked_mul(slots_u64)
            .ok_or_else(|| EngineError::Inference("slot GPU memory size overflow".into()))?;
        let aux_bytes = (aux.words.len() as u64).saturating_mul(4);
        let perm_bytes = (perm.len() as u64).saturating_mul(4);
        let shared_fixed = dense_bytes
            .checked_add(aux_bytes)
            .and_then(|v| v.checked_add(perm_bytes))
            .and_then(|v| v.checked_add(16)) // dummy buffer
            .and_then(|v| v.checked_add(arena_bytes))
            .ok_or_else(|| EngineError::Inference("shared GPU memory size overflow".into()))?;
        let min_cache = top_k
            .checked_mul(slot_bytes as u64)
            .ok_or_else(|| EngineError::Inference("minimum expert cache size overflow".into()))?;
        let effective_budget_mib = vram_budget_mib.unwrap_or_else(|| {
            crate::memory::default_vram_budget_mib(DEFAULT_QWEN4_VRAM_BUDGET_MIB, false)
        });
        if effective_budget_mib == 0 {
            return Err(EngineError::UnsupportedFeature(
                "qwen4exp gpu: --vram-budget-mib must be positive".into(),
            ));
        }
        let budget = effective_budget_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| {
                EngineError::UnsupportedFeature(
                    "qwen4exp gpu: --vram-budget-mib overflows bytes".into(),
                )
            })?;
        let floor = shared_fixed
            .checked_add(slots_total)
            .and_then(|v| v.checked_add(min_cache))
            .ok_or_else(|| EngineError::Inference("GPU VRAM budget arithmetic overflow".into()))?;
        if budget < floor {
            let source = if vram_budget_mib.is_some() {
                format!("--vram-budget-mib {effective_budget_mib}")
            } else {
                format!("the default VRAM budget {effective_budget_mib} MiB (--vram-budget-mib not set)")
            };
            return Err(EngineError::UnsupportedFeature(format!(
                "qwen4exp gpu: {source} is too small: dense weights {:.1} MiB + uniform arena {:.1} MiB + {} slot(s) x (state {:.1} + scratch/logits {:.1} + active experts {:.1} + prefill experts {:.1} + readback {:.1}) MiB + minimum {top_k}-slot expert cache {:.1} MiB = {:.1} MiB; raise --vram-budget-mib or lower --ctx-size / slots",
                dense_bytes as f64 / 1048576.0,
                arena_bytes as f64 / 1048576.0,
                slots,
                state_slot_bytes as f64 / 1048576.0,
                scratch_bytes as f64 / 1048576.0,
                active_bytes as f64 / 1048576.0,
                batch_active_bytes as f64 / 1048576.0,
                readback_bytes as f64 / 1048576.0,
                min_cache as f64 / 1048576.0,
                floor as f64 / 1048576.0,
            )));
        }
        let avail = budget - shared_fixed - slots_total;
        let cache_bytes = match moe_cache_mib {
            Some(0) => {
                return Err(EngineError::UnsupportedFeature(
                    "qwen4exp gpu: --moe-expert-cache-mib 0 disables the routed expert cache; use --device cpu or a positive cache budget".into(),
                ))
            }
            Some(c) => {
                if c > MAX_QWEN4_EXPERT_CACHE_MIB {
                    return Err(EngineError::UnsupportedFeature(format!(
                        "qwen4exp gpu: --moe-expert-cache-mib {c} exceeds the supported maximum {MAX_QWEN4_EXPERT_CACHE_MIB} MiB"
                    )));
                }
                let requested = mib(c);
                if requested > avail {
                    let source = if vram_budget_mib.is_some() {
                        format!("--vram-budget-mib {effective_budget_mib}")
                    } else {
                        format!("the default VRAM budget {effective_budget_mib} MiB")
                    };
                    return Err(EngineError::UnsupportedFeature(format!(
                        "qwen4exp gpu: --moe-expert-cache-mib {c} exceeds the VRAM left by {source} after dense weights, arena, scratch and per-slot state ({:.1} MiB available for the expert cache)",
                        avail as f64 / 1048576.0
                    )));
                }
                requested
            }
            None => avail.min(mib(DEFAULT_QWEN4_EXPERT_CACHE_MIB)),
        };
        if cache_bytes < min_cache {
            return Err(EngineError::UnsupportedFeature(format!(
                "qwen4exp gpu: expert cache budget {:.1} MiB is too small for the {} slots required by top-{} routing ({:.1} MiB); lower --ctx-size / dense footprint or raise --vram-budget-mib",
                cache_bytes as f64 / 1048576.0,
                top_k,
                top_k,
                min_cache as f64 / 1048576.0
            )));
        }
        let total_slots = (cache_bytes / slot_bytes as u64) as usize;
        let cache = ExpertCache::new(
            &device,
            total_slots,
            slot_bytes,
            max_buffer_bytes.min(max_storage_bind),
        )?;
        let cache_alloc = cache.allocated_bytes();
        if cache_alloc != (total_slots as u64).saturating_mul(slot_bytes as u64) {
            return Err(EngineError::Inference(
                "qwen4exp gpu: expert cache allocated size mismatch".into(),
            ));
        }

        let aux_buf = storage_init(&device, "loki-qwen4-aux", bytemuck::cast_slice(&aux.words));
        let perm_u32: Vec<u32> = perm.iter().map(|&v| v as u32).collect();
        let perm_buf = storage_init(&device, "loki-qwen4-perm", bytemuck::cast_slice(&perm_u32));
        let dummy = storage_init(&device, "loki-qwen4-dummy", &[0u8; 16]);
        let uniform_arena = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-qwen4-uniform-arena"),
            size: arena_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ---- bind group layout + pipelines (shared universal layout) ----
        let mut bgl_entries: Vec<wgpu::BindGroupLayoutEntry> = Vec::with_capacity(9);
        bgl_entries.push(wgpu::BindGroupLayoutEntry {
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
            bgl_entries.push(wgpu::BindGroupLayoutEntry {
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
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-qwen4-bgl"),
            entries: &bgl_entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-qwen4-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let gemv_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-qwen4-gemv"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/qwen4_gemv.wgsl").into()),
        });
        let ops_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-qwen4-ops"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/qwen4_ops.wgsl").into()),
        });
        let mut pipes: HashMap<&'static str, wgpu::ComputePipeline> = HashMap::new();
        for entry in [
            "gemv_q8_0",
            "gemv_f32",
            "gemm_q8_0",
            "gemm_f32",
            "experts_gate_up_q8_0",
            "experts_gate_up_f32",
            "experts_gate_up_q4k",
            "experts_gate_up_q5k",
            "experts_gate_up_q6k",
            "experts_down_q8_0",
            "experts_down_f32",
            "experts_down_q4k",
            "experts_down_q5k",
            "experts_down_q6k",
            "hc_up_mix_q8_0",
            "hc_up_mix_f32",
        ] {
            pipes.insert(entry, make_pipe(&device, &layout, &gemv_module, entry));
        }
        for entry in [
            "embed_row_q8_0",
            "embed_row_f32",
            "rms_norm_groups",
            "l2norm_heads",
            "gdn_conv",
            "gdn_delta",
            "gdn_out_norm",
            "hc_write_norm",
            "ple_norm_gate",
            "ple_gate_rmsnorm",
            "ple_conv_write",
            "qsa_q_norm_rope_gate",
            "qsa_k_norm_rope_store",
            "indexer_q_norm_rope",
            "indexer_tail_pool",
            "indexer_scores",
            "indexer_select_attended",
            "qsa_attention",
            "moe_route_select",
            "moe_combine_hc_norm",
            "zero_f32",
        ] {
            pipes.insert(entry, make_pipe(&device, &layout, &ops_module, entry));
        }

        // Resolve the allocation/validation error scopes: wgpu errors during
        // buffer creation/shader compilation become clean EngineErrors here
        // instead of hitting the uncaptured-error panic handler.
        let _ = device.poll(wgpu::Maintain::Wait);
        let oom_error = pollster::block_on(device.pop_error_scope());
        let validation_error = pollster::block_on(device.pop_error_scope());
        if let Some(error) = validation_error {
            return Err(EngineError::Inference(format!(
                "qwen4exp gpu: wgpu validation error while preparing the model: {error}"
            )));
        }
        if let Some(error) = oom_error {
            return Err(EngineError::UnsupportedFeature(format!(
                "qwen4exp gpu: GPU VRAM allocation failed while uploading weights/expert cache ({error}); lower --moe-expert-cache-mib/--vram-budget-mib, lower --ctx-size, or use --device cpu"
            )));
        }

        let layout_info = Qwen4ExpGpuLayout {
                backend: "wgpu hybrid".to_string(),
                adapter: adapter.name.clone(),
                device_type: adapter.device_type.clone(),
                api: adapter.backend.clone(),
                full_gpu: false,
                hybrid: true,
                dense_vram_bytes: dense_bytes,
                expert_cache_bytes: cache_alloc,
                expert_cache_slots: total_slots,
                expert_slot_bytes: slot_bytes as u64,
                routed_expert_bytes_total: routed_total,
                configured_capacity: capacity,
                state_vram_bytes_per_slot: state_slot_bytes,
                scratch_vram_bytes_per_slot: scratch_bytes,
                active_expert_bytes: active_bytes,
                batch_active_expert_bytes: batch_active_bytes,
                gpu_ops: vec![
                    "dense Q8_0/F32 GEMV with fused epilogues plus batched dense GEMM (embedding, hyper-connection, GDN/QSA/PLE projections, shared expert, router logits, output head)".into(),
                    "GPU router softmax, top-k selection and weight renormalization (compact top-k index readback only)".into(),
                    "RMSNorm/L2Norm, partial RoPE, SiLU/sigmoid/gating (batched across prefill chunk tokens)".into(),
                    "hyper-connection mixing/injection/write (fused down|inject GEMV, up+mix kernel, write+norm)".into(),
                    "GDN depthwise convolution, gated delta-rule recurrence, gated output norm".into(),
                    "QSA attention, indexer q/k RoPE, block pooling, block scoring, GPU top-k block selection and attended-position construction (batched attention across prefill chunk tokens)".into(),
                    "PLE key/value projections, stream gate, dilated convolution and injection".into(),
                    "routed and shared MoE experts via fused weight-concatenated/rank-batched raw Q4_K/Q5_K/Q6_K/Q8_0/F32 GEMV kernels (single-token staging into the active buffer; batched chunk staging + batched expert ranks into the prefill buffer; GPU copy on hits, host mmap upload on misses)".into(),
                ],
                cpu_ops: vec![
                    "PLE n-gram id hashing and 14 GiB table row gather (lookup_rows on host mmap/RAM)".into(),
                    "expert cache LRU decision and host-to-VRAM expert staging (miss uploads via host slices; hit slots copied GPU-side into the active/batched buffer)".into(),
                    "compact top-k router index readback to drive expert-cache staging (one 8-word readback per layer in both decode and batched prefill)".into(),
                    "sampling and the final logits readback".into(),
                ],
            };

        let shared = Arc::new(Self {
            device: Arc::clone(&device),
            queue: Arc::clone(&queue),
            cfg,
            gguf,
            bgl,
            _layout: layout,
            pipes,
            dummy,
            aux: aux_buf,
            perm: perm_buf,
            weights: dense,
            layers,
            embed,
            output,
            out_hc_down,
            out_hc_up,
            out_hc_norm,
            ple,
            inv_freq_off,
            cache: Mutex::new(cache),
            layout_info,
            dense_bytes,
            uniform_arena,
            uniform_stride,
            uniform_cursor: Mutex::new(0),
            bg_cache: Mutex::new(HashMap::new()),
        });
        Ok(shared)
    }

    /// Report the GPU/hybrid memory layout.
    pub fn layout(&self) -> &Qwen4ExpGpuLayout {
        &self.layout_info
    }

    /// Dense weight bytes resident in VRAM.
    pub fn dense_bytes(&self) -> u64 {
        self.dense_bytes
    }

    /// Routed-expert cache counters `(hits, misses, uploaded_bytes)` since load.
    pub fn cache_stats(&self) -> (u64, u64, u64) {
        let cache = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.stats()
    }

    /// Number of cached bind groups currently held (diagnostics/tests).
    #[doc(hidden)]
    pub fn cached_bind_group_count(&self) -> usize {
        self.bg_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    fn reserve_uniform_region(&self) -> u64 {
        let reserve = self.uniform_stride * BATCH_UNIFORM_SLOTS as u64;
        let arena_size = self.uniform_arena.size();
        // Fast path: never hold the cursor mutex across a device wait.
        {
            let mut cur = self
                .uniform_cursor
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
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
            .unwrap_or_else(|poisoned| poisoned.into_inner());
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
        let mut cache = self
            .bg_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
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
            label: Some("loki-qwen4-bg"),
            layout: &self.bgl,
            entries: &entries,
        }));
        cache.insert(key, Arc::clone(&bg));
        bg
    }

    /// Architecture configuration.
    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }
}

/// Scratch arena offsets (f32/u32 word units) inside one runner's buffer.
#[derive(Clone, Copy)]
struct ScratchOffsets {
    stack: u32,
    mixed: u32,
    mixed2: u32,
    y: u32,
    xnorm: u32,
    hc_low: u32,
    hc_raw: u32,
    qkv: u32,
    beta_alpha: u32,
    conv: u32,
    core: u32,
    x_tiled: u32,
    q_gate_raw: u32,
    q_normed: u32,
    gate_sig: u32,
    k_raw: u32,
    v_raw: u32,
    iq_raw: u32,
    iq: u32,
    ik_raw: u32,
    scores: u32,
    positions: u32,
    attn_out: u32,
    router_logits: u32,
    top_idx: u32,
    sh_h: u32,
    sh_down: u32,
    dot: u32,
    exp_h_all: u32,
    exp_down_tmp: u32,
    top_w: u32,
    ple_emb: u32,
    ple_key: u32,
    ple_value: u32,
    ple_gate: u32,
    ple_gated: u32,
    ple_gated_normed: u32,
    logits: u32,
    batch_route_idx: u32,
    total_words: u32,
}

impl ScratchOffsets {
    /// View of the same single-token layout shifted to another token slot in
    /// the batched prefill scratch arena.
    fn shifted(&self, delta: u32) -> Self {
        Self {
            stack: self.stack + delta,
            mixed: self.mixed + delta,
            mixed2: self.mixed2 + delta,
            y: self.y + delta,
            xnorm: self.xnorm + delta,
            hc_low: self.hc_low + delta,
            hc_raw: self.hc_raw + delta,
            qkv: self.qkv + delta,
            beta_alpha: self.beta_alpha + delta,
            conv: self.conv + delta,
            core: self.core + delta,
            x_tiled: self.x_tiled + delta,
            q_gate_raw: self.q_gate_raw + delta,
            q_normed: self.q_normed + delta,
            gate_sig: self.gate_sig + delta,
            k_raw: self.k_raw + delta,
            v_raw: self.v_raw + delta,
            iq_raw: self.iq_raw + delta,
            iq: self.iq + delta,
            ik_raw: self.ik_raw + delta,
            scores: self.scores + delta,
            positions: self.positions + delta,
            attn_out: self.attn_out + delta,
            router_logits: self.router_logits + delta,
            top_idx: self.top_idx + delta,
            sh_h: self.sh_h + delta,
            sh_down: self.sh_down + delta,
            dot: self.dot + delta,
            exp_h_all: self.exp_h_all + delta,
            exp_down_tmp: self.exp_down_tmp + delta,
            top_w: self.top_w + delta,
            ple_emb: self.ple_emb + delta,
            ple_key: self.ple_key + delta,
            ple_value: self.ple_value + delta,
            ple_gate: self.ple_gate + delta,
            ple_gated: self.ple_gated + delta,
            ple_gated_normed: self.ple_gated_normed + delta,
            logits: self.logits + delta,
            batch_route_idx: self.batch_route_idx + delta,
            total_words: self.total_words,
        }
    }
}

fn build_scratch(cfg: &Qwen4ExpConfig, capacity: usize) -> Result<ScratchOffsets, EngineError> {
    let hidden = cfg.n_embd;
    let width = cfg.hc_width();
    let vdim = cfg.gdn_value_dim();
    let channels = cfg.gdn_conv_channels();
    let qdim = cfg.q_dim();
    let kvdim = cfg.kv_dim();
    let iqdim = cfg.indexer_q_dim();
    let idim = cfg.indexer_head_dim;
    let ratio = cfg.indexer_compress_ratio.max(1);
    let max_blocks = capacity / ratio + 1;
    let mut cur: u64 = 0;
    macro_rules! alloc {
        ($n:expr) => {{
            let off = cur;
            cur = cur
                .checked_add($n as u64)
                .ok_or_else(|| EngineError::Inference("scratch arena size overflow".into()))?;
            if cur > u32::MAX as u64 {
                return Err(EngineError::UnsupportedFeature(format!(
                    "qwen4exp gpu: activation scratch arena for context capacity {capacity} exceeds u32 word offsets"
                )));
            }
            off as u32
        }};
    }
    let streams = cfg.hc_count;
    let stack = alloc!(width);
    let mixed = alloc!(hidden);
    let mixed2 = alloc!(hidden);
    let y = alloc!(hidden);
    let xnorm = alloc!(width);
    let lowrank = cfg.hc_lowrank;
    // The concatenated down|inject projection writes low-rank outputs followed
    // by the `streams` injection rows in one GEMV.
    let hc_low = alloc!(lowrank + streams);
    let hc_raw = hc_low + lowrank as u32;
    let qkv = alloc!(channels + vdim);
    let beta_alpha = alloc!(2 * cfg.gdn_v_heads);
    let conv = alloc!(channels);
    let core = alloc!(vdim);
    let x_tiled = alloc!(vdim);
    // QSA fused-projection output rows must stay contiguous: q_gate|k|v and
    // iq|ik.
    let q_gate_raw = alloc!(2 * qdim);
    let k_raw = alloc!(kvdim);
    let v_raw = alloc!(kvdim);
    let q_normed = alloc!(qdim);
    let gate_sig = alloc!(qdim);
    let iq_raw = alloc!(iqdim);
    let ik_raw = alloc!(idim);
    let iq = alloc!(iqdim);
    let scores = alloc!(max_blocks);
    let positions = alloc!(MAX_ATTENDED);
    let attn_out = alloc!(qdim);
    let router_logits = alloc!(cfg.n_expert);
    let top_k = cfg.n_expert_used.max(1);
    let top_idx = alloc!(top_k + 1);
    let sh_h = alloc!(cfg.n_ff_shared);
    let sh_down = alloc!(hidden);
    let dot = alloc!(1);
    let exp_h_all = alloc!(top_k * cfg.n_ff_expert);
    let exp_down_tmp = alloc!(top_k * hidden);
    let top_w = alloc!(top_k);
    let ple_emb = alloc!(hidden);
    let ple_key = alloc!(width);
    let ple_value = alloc!(hidden);
    let ple_gate = alloc!(HC_STREAMS);
    let ple_gated = alloc!(width);
    let ple_gated_normed = alloc!(width);
    let logits = alloc!(cfg.n_vocab);
    // Contiguous top-k index slots for one batched prefill chunk (one row per
    // token); live in the base token slot and are not shifted per token.
    let batch_route_idx = alloc!(PREFILL_CHUNK_TOKENS * (top_k + 1));
    Ok(ScratchOffsets {
        stack,
        mixed,
        mixed2,
        y,
        xnorm,
        hc_low,
        hc_raw,
        qkv,
        beta_alpha,
        conv,
        core,
        x_tiled,
        q_gate_raw,
        q_normed,
        gate_sig,
        k_raw,
        v_raw,
        iq_raw,
        iq,
        ik_raw,
        scores,
        positions,
        attn_out,
        router_logits,
        top_idx,
        sh_h,
        sh_down,
        dot,
        exp_h_all,
        exp_down_tmp,
        top_w,
        ple_emb,
        ple_key,
        ple_value,
        ple_gate,
        ple_gated,
        ple_gated_normed,
        logits,
        batch_route_idx,
        total_words: cur as u32,
    })
}

/// GPU/hybrid runner for one sequence slot of Qwen4-35B-A3B.
pub struct Qwen4ExpGpuRunner {
    shared: Arc<Qwen4ExpGpuShared>,
    gpu_id: u64,
    capacity: usize,
    pos: usize,
    tokens: Vec<u32>,
    logits: Vec<f32>,
    ngram_previous: Vec<i32>,
    ple_rows: Vec<u64>,
    ple_emb: Vec<f32>,
    scratch: wgpu::Buffer,
    gdn_state: wgpu::Buffer,
    kv_k: wgpu::Buffer,
    kv_v: wgpu::Buffer,
    pooled: wgpu::Buffer,
    tail: wgpu::Buffer,
    ple_history: wgpu::Buffer,
    active_experts: wgpu::Buffer,
    batch_experts: wgpu::Buffer,
    router_rb: wgpu::Buffer,
    logits_rb: wgpu::Buffer,
    so: ScratchOffsets,
    max_blocks: usize,
    fail_next_readback: Cell<bool>,
    fail_next_staging: Cell<bool>,
}

impl Drop for Qwen4ExpGpuRunner {
    fn drop(&mut self) {
        // Bind groups cached for this runner pin its private buffers (scratch,
        // state, KV, active experts, readbacks). Drop them so a finished slot
        // releases its VRAM even while other slots share the same GpuShared.
        if let Ok(mut cache) = self.shared.bg_cache.lock() {
            cache.retain(|key, _| key[0] != self.gpu_id as usize);
        }
    }
}

impl Qwen4ExpGpuRunner {
    pub fn from_shared(
        shared: Arc<Qwen4ExpGpuShared>,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "qwen4exp context capacity must be positive".into(),
            ));
        }
        if capacity > shared.layout_info.configured_capacity {
            return Err(EngineError::Inference(format!(
                "qwen4exp gpu: runner capacity {capacity} exceeds the shared model capacity {} accounted for by the VRAM budget; reconstruct Qwen4ExpGpuShared for a larger capacity",
                shared.layout_info.configured_capacity
            )));
        }
        let cfg = shared.cfg.clone();
        let device = &shared.device;
        let limits = device.limits();
        let max_buffer_bytes = limits.max_buffer_size;
        let max_storage_bind = limits.max_storage_buffer_binding_size as u64;
        let max_binding_bytes = max_buffer_bytes.min(max_storage_bind);
        let cap_sizes = validate_gpu_capacity(&cfg, capacity, max_buffer_bytes, max_binding_bytes)?;
        let so = build_scratch(&cfg, capacity)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let scratch = storage_buffer(
            device,
            "loki-qwen4-scratch",
            so.total_words as u64 * 4 * PREFILL_CHUNK_TOKENS as u64,
        );
        let gdn_conv_len = cfg.gdn_conv_channels() * 3;
        let gdn_ssm_len = cfg.gdn_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim;
        let gdn_words = cfg.gdn_layers() * (gdn_conv_len + gdn_ssm_len);
        let gdn_state = storage_buffer(device, "loki-qwen4-gdn-state", gdn_words as u64 * 4);
        let max_blocks = cap_sizes.max_blocks;
        let qsa = cfg.qsa_layers();
        let kv_words = qsa * capacity * cfg.kv_dim();
        let kv_k = storage_buffer(device, "loki-qwen4-kv-k", kv_words as u64 * 4);
        let kv_v = storage_buffer(device, "loki-qwen4-kv-v", kv_words as u64 * 4);
        let pooled_words = qsa * max_blocks * cfg.indexer_head_dim;
        let pooled = storage_buffer(device, "loki-qwen4-pooled", pooled_words as u64 * 4);
        let tail_words = qsa * cfg.indexer_head_dim;
        let tail = storage_buffer(device, "loki-qwen4-tail", tail_words as u64 * 4);
        let ple_words = if cfg.ple_layers.contains(&PLE_LAYER) {
            cfg.hc_width() * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size
        } else {
            0
        };
        let ple_history = storage_buffer(device, "loki-qwen4-ple-history", ple_words as u64 * 4);
        let top_k = cfg.n_expert_used.max(1);
        let active_bytes = (top_k as u64).saturating_mul(shared.layout_info.expert_slot_bytes);
        let active_experts = storage_buffer(device, "loki-qwen4-active-experts", active_bytes);
        let batch_experts = storage_buffer(
            device,
            "loki-qwen4-batch-experts",
            active_bytes * PREFILL_CHUNK_TOKENS as u64,
        );
        let router_rb = readback_buffer(
            device,
            "loki-qwen4-router-rb",
            ((cfg.n_expert_used.max(1) + 1) * PREFILL_CHUNK_TOKENS).max(4),
        );
        let logits_rb = readback_buffer(device, "loki-qwen4-logits-rb", cfg.n_vocab);
        let _ = device.poll(wgpu::Maintain::Wait);
        let oom_error = pollster::block_on(device.pop_error_scope());
        let validation_error = pollster::block_on(device.pop_error_scope());
        if let Some(error) = validation_error {
            return Err(EngineError::Inference(format!(
                "qwen4exp gpu: wgpu validation error while allocating runner state: {error}"
            )));
        }
        if let Some(error) = oom_error {
            return Err(EngineError::UnsupportedFeature(format!(
                "qwen4exp gpu: GPU VRAM allocation failed while creating runner state ({error}); lower --ctx-size / slots or use --device cpu"
            )));
        }
        let ngram_previous = vec![cfg.ple_eos_token_id as i32; cfg.ngram.context_len()];
        let ple_rows = vec![0u64; cfg.ngram_heads()];
        let ple_emb = vec![0.0f32; cfg.n_embd];
        let logits = vec![0.0f32; cfg.n_vocab];
        let mut runner = Self {
            gpu_id: NEXT_RUNNER_ID.fetch_add(1, Ordering::Relaxed),
            shared,
            capacity,
            pos: 0,
            tokens: Vec::new(),
            logits,
            ngram_previous,
            ple_rows,
            ple_emb,
            scratch,
            gdn_state,
            kv_k,
            kv_v,
            pooled,
            tail,
            ple_history,
            active_experts,
            batch_experts,
            router_rb,
            logits_rb,
            so,
            max_blocks,
            fail_next_readback: Cell::new(false),
            fail_next_staging: Cell::new(false),
        };
        if let Err(error) = runner.reset_state_gpu() {
            return Err(error);
        }
        Ok(runner)
    }

    pub fn reset(&mut self) {
        let _ = self.reset_state_gpu();
    }

    fn reset_state_gpu(&mut self) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let mut batch = Batch::new(&shared, self.gpu_id);
        dispatch_zero(
            &shared,
            &mut batch,
            &self.gdn_state,
            (self.gdn_state.size() / 4) as usize,
        );
        dispatch_zero(
            &shared,
            &mut batch,
            &self.tail,
            (self.tail.size() / 4) as usize,
        );
        dispatch_zero(
            &shared,
            &mut batch,
            &self.ple_history,
            (self.ple_history.size() / 4) as usize,
        );
        batch.submit()?;
        self.pos = 0;
        self.tokens.clear();
        let eos = self.shared.cfg.ple_eos_token_id as i32;
        self.ngram_previous.fill(eos);
        Ok(())
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.shared.cfg
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn kv_type(&self) -> crate::config::KvCacheType {
        crate::config::KvCacheType::F16
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f32"
    }

    pub fn kv_bytes(&self) -> usize {
        state_bytes(&self.shared.cfg, self.capacity)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        state_bytes(&self.shared.cfg, capacity)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn gpu_layout(&self) -> &Qwen4ExpGpuLayout {
        self.shared.layout()
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "qwen4exp position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if let Err(error) = self.forward_inner(token, pos, true) {
            self.reset();
            return Err(error);
        }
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
                "qwen4exp position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(EngineError::Inference(
                    "qwen4exp prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("qwen4exp position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        let ratio = self.shared.cfg.indexer_compress_ratio.max(1);
        let budget_blocks = self.shared.cfg.indexer_budget / ratio;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let pos = start_pos + offset;
            let max_m = (tokens.len() - offset).min(PREFILL_CHUNK_TOKENS);
            let mut dense = 0usize;
            while dense < max_m && ((pos + dense + 1) / ratio) <= budget_blocks {
                dense += 1;
            }
            if dense >= 2 {
                let want = need_last_logits && offset + dense == tokens.len();
                if let Err(error) =
                    self.forward_batch_chunk(&tokens[offset..offset + dense], pos, want)
                {
                    self.reset();
                    return Err(error);
                }
                offset += dense;
                continue;
            }
            let want = need_last_logits && offset + 1 == tokens.len();
            if let Err(error) = self.forward_inner(tokens[offset], pos, want) {
                self.reset();
                return Err(error);
            }
            offset += 1;
        }
        Ok(if need_last_logits {
            Some(self.logits.clone())
        } else {
            None
        })
    }

    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Inference(format!(
                "qwen4exp rewind position {pos} exceeds current position {}",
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
                EngineError::Inference(format!(
                    "qwen4exp rewind prefix of {pos} tokens is unavailable"
                ))
            })?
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

    /// Diagnostics hook: force the next logits/router readback to fail so
    /// callers can verify that a mid-forward error rolls the slot back.
    #[doc(hidden)]
    pub fn debug_arm_readback_failure(&mut self) {
        self.fail_next_readback.set(true);
    }

    /// Diagnostics hook: force the next expert staging pass to fail after it
    /// has acquired cache slots so callers can verify cache invalidation.
    #[doc(hidden)]
    pub fn debug_arm_staging_failure(&mut self) {
        self.fail_next_staging.set(true);
    }

    /// Diagnostics hook: verify a failed `Batch::submit` clears pending records
    /// and uniform bytes and leaves the batch reusable.
    #[doc(hidden)]
    pub fn debug_batch_error_clears_pending(&self) -> Result<bool, EngineError> {
        let shared = Arc::clone(&self.shared);
        let mut batch = Batch::new(&shared, self.gpu_id);
        let d = &shared.dummy;
        let p = OpParams::new().n(1).off(0, 0);
        batch.ops("zero_f32", p, [&self.scratch, d, d, d, d, d, d, d], (1, 1));
        // Q4K is not a dense GEMV kind; this records a batch error.
        batch.gemv_epi(
            GemvKind::Q4K,
            &shared.dummy,
            1,
            1,
            0,
            &self.scratch,
            0,
            &self.scratch,
            0,
            0,
            0.0,
        );
        let failed = batch.submit().is_err();
        let clean = batch.records.is_empty() && batch.uniform.is_empty() && batch.error.is_none();
        // A second submit must succeed with no stale records.
        let reusable = batch.submit().is_ok();
        Ok(failed && clean && reusable)
    }

    /// Map an already-queued copy into a readback buffer, wait for the GPU
    /// submission, and return the raw u32 words. The first call after
    /// `debug_arm_readback_failure` fails to exercise rollback paths.
    fn map_read_u32(&self, rb: &wgpu::Buffer, count: usize) -> Result<Vec<u32>, EngineError> {
        if self.fail_next_readback.replace(false) {
            return Err(EngineError::Inference(
                "qwen4exp gpu: injected readback failure".into(),
            ));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = (count * 4) as u64;
        if bytes > rb.size() {
            return Err(EngineError::Inference(format!(
                "qwen4exp gpu: readback of {bytes} bytes exceeds buffer {} bytes",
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
            .map_err(|_| EngineError::Inference("qwen4exp gpu: readback callback dropped".into()))?
            .map_err(|e| {
                EngineError::Inference(format!("qwen4exp gpu: readback map failed: {e}"))
            })?;
        let out: Vec<u32> = {
            let view = rb.slice(0..bytes).get_mapped_range();
            view.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        rb.unmap();
        Ok(out)
    }

    fn read_u32(
        &self,
        src: &wgpu::Buffer,
        src_word: u32,
        count: usize,
        rb: &wgpu::Buffer,
    ) -> Result<Vec<u32>, EngineError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = (count * 4) as u64;
        if bytes > rb.size() {
            return Err(EngineError::Inference(format!(
                "qwen4exp gpu: readback of {bytes} bytes exceeds buffer {} bytes",
                rb.size()
            )));
        }
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-qwen4-readback"),
                });
        encoder.copy_buffer_to_buffer(src, src_word as u64 * 4, rb, 0, bytes);
        self.shared.queue.submit(Some(encoder.finish()));
        self.map_read_u32(rb, count)
    }

    fn read_words(
        &self,
        src: &wgpu::Buffer,
        src_word: u32,
        count: usize,
        rb: &wgpu::Buffer,
    ) -> Result<Vec<f32>, EngineError> {
        Ok(self
            .read_u32(src, src_word, count, rb)?
            .into_iter()
            .map(f32::from_bits)
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_read(
        &self,
        batch: &mut Batch<'_>,
        so: &ScratchOffsets,
        down_idx: usize,
        up_idx: usize,
        norm_off: u32,
        out_mixed: u32,
        out_raw: Option<u32>,
        skip_norm: bool,
    ) -> Result<(), EngineError> {
        let shared = &self.shared;
        let cfg = &shared.cfg;
        let scratch = &self.scratch;
        let aux = &shared.aux;
        let d = &shared.dummy;
        let hidden = cfg.n_embd;
        let width = cfg.hc_width();
        let streams = cfg.hc_count;
        let lowrank = cfg.hc_lowrank;
        if !skip_norm {
            let p = OpParams::new()
                .n(width)
                .groups(streams)
                .gs(hidden)
                .off(0, so.stack)
                .off(1, norm_off)
                .off(2, so.xnorm)
                .f0(cfg.rms_eps)
                .a(0);
            batch.ops(
                "rms_norm_groups",
                p,
                [scratch, aux, scratch, d, d, d, d, d],
                (streams as u32, 1),
            );
        }
        let down = &shared.weights[down_idx];
        let inv_streams = 1.0 / streams as f32;
        // One GEMV produces both the low-rank rows and the trailing injection
        // rows: epilogue 3 applies SiLU(x/streams) only to rows < epi_rows
        // (here lowrank), leaving the raw injection values untouched.
        if out_raw.is_some() {
            batch.gemv_epi_rows(
                down.kind,
                &down.buf,
                lowrank + streams,
                down.cols,
                0,
                scratch,
                so.xnorm,
                scratch,
                so.hc_low,
                3,
                inv_streams,
                lowrank as u32,
            );
        } else {
            batch.gemv_epi(
                down.kind,
                &down.buf,
                lowrank,
                down.cols,
                0,
                scratch,
                so.xnorm,
                scratch,
                so.hc_low,
                1,
                inv_streams,
            );
        }
        let up = &shared.weights[up_idx];
        batch.hc_up_mix(
            up.kind, &up.buf, hidden, up.cols, scratch, so.hc_low, scratch, so.xnorm, scratch,
            out_mixed, streams, 0, 1,
        );
        Ok(())
    }

    /// Batched variant of `hc_read` over `tokens` tokens in consecutive scratch
    /// slots starting at `so`: the grouped norm, concatenated down|inject GEMM
    /// and fused up+mix each run as one dispatch across tokens.
    #[allow(clippy::too_many_arguments)]
    fn hc_read_batched(
        &self,
        batch: &mut Batch<'_>,
        so: &ScratchOffsets,
        token_stride: u32,
        tokens: usize,
        down_idx: usize,
        up_idx: usize,
        norm_off: u32,
        out_mixed: u32,
        out_raw: Option<u32>,
        skip_norm: bool,
    ) -> Result<(), EngineError> {
        let shared = &self.shared;
        let cfg = &shared.cfg;
        let scratch = &self.scratch;
        let aux = &shared.aux;
        let d = &shared.dummy;
        let hidden = cfg.n_embd;
        let width = cfg.hc_width();
        let streams = cfg.hc_count;
        let lowrank = cfg.hc_lowrank;
        if !skip_norm {
            let p = OpParams::new()
                .n(width)
                .groups(streams)
                .gs(hidden)
                .off(0, so.stack)
                .off(1, norm_off)
                .off(2, so.xnorm)
                .f0(cfg.rms_eps)
                .a(0)
                .h(token_stride);
            batch.ops(
                "rms_norm_groups",
                p,
                [scratch, aux, scratch, d, d, d, d, d],
                (streams as u32, tokens as u32),
            );
        }
        let down = &shared.weights[down_idx];
        let inv_streams = 1.0 / streams as f32;
        if out_raw.is_some() {
            batch.gemm_epi(
                down.kind,
                &down.buf,
                lowrank + streams,
                down.cols,
                0,
                scratch,
                so.xnorm,
                so.hc_low,
                token_stride,
                tokens,
                3,
                inv_streams,
                lowrank as u32,
            );
        } else {
            batch.gemm_epi(
                down.kind,
                &down.buf,
                lowrank,
                down.cols,
                0,
                scratch,
                so.xnorm,
                so.hc_low,
                token_stride,
                tokens,
                1,
                inv_streams,
                0,
            );
        }
        let up = &shared.weights[up_idx];
        batch.hc_up_mix(
            up.kind,
            &up.buf,
            hidden,
            up.cols,
            scratch,
            so.hc_low,
            scratch,
            so.xnorm,
            scratch,
            out_mixed,
            streams,
            token_stride,
            tokens,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_attention(
        &self,
        batch: &mut Batch<'_>,
        so: &ScratchOffsets,
        n_attended: usize,
        kv_layer_off: u32,
        indirect_positions: bool,
        tokens: usize,
        token_stride: u32,
    ) -> Result<(), EngineError> {
        if n_attended + tokens.saturating_sub(1) > MAX_ATTENDED {
            return Err(EngineError::Inference(format!(
                "qwen4exp gpu: up to {} attended positions exceed kernel capacity {MAX_ATTENDED}",
                n_attended + tokens.saturating_sub(1)
            )));
        }
        let shared = &self.shared;
        let cfg = &shared.cfg;
        let hd = cfg.head_dim;
        let p = OpParams::new()
            .n(n_attended)
            .k(hd)
            .a(cfg.n_head as u32)
            .b(cfg.n_head_kv as u32)
            .c(cfg.kv_dim() as u32)
            .off(0, so.q_normed)
            .off(1, so.gate_sig)
            .off(2, kv_layer_off)
            .off(3, kv_layer_off)
            .off(4, so.positions)
            .off(5, so.attn_out)
            .f0(1.0 / (hd as f32).sqrt())
            .f1(if indirect_positions { 1.0 } else { 0.0 })
            .h(token_stride);
        let d = &shared.dummy;
        batch.ops(
            "qsa_attention",
            p,
            [
                &self.scratch,
                &self.scratch,
                &self.kv_k,
                &self.kv_v,
                &self.scratch,
                &self.scratch,
                d,
                d,
            ],
            (cfg.n_head as u32, tokens as u32),
        );
        Ok(())
    }

    fn forward_inner(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        if token as usize >= cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "qwen4exp position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        let so = self.so;
        let hidden = cfg.n_embd;
        let width = cfg.hc_width();
        let streams = cfg.hc_count;
        let kdim = cfg.gdn_key_dim();
        let vdim = cfg.gdn_value_dim();
        let channels = cfg.gdn_conv_channels();
        let kvdim = cfg.kv_dim();
        let idim = cfg.indexer_head_dim;
        let qsa_hd = cfg.head_dim;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let gdn_hd = cfg.gdn_head_dim;
        let k_heads = cfg.gdn_k_heads;
        let v_heads = cfg.gdn_v_heads;
        let ff_shared = cfg.n_ff_shared;
        let ratio = cfg.indexer_compress_ratio.max(1);
        let scratch = &self.scratch;
        let aux = &shared.aux;
        let dummy = &shared.dummy;
        let mut batch = Batch::new(&shared, self.gpu_id);

        // Token embedding lookup + 4-stream expansion.
        let emb_w = &shared.weights[shared.embed];
        let embed_entry = if emb_w.kind == GemvKind::Q8_0 {
            "embed_row_q8_0"
        } else {
            "embed_row_f32"
        };
        let p = OpParams::new()
            .n(hidden)
            .a(token)
            .groups(streams)
            .off(0, 0)
            .off(1, so.stack);
        batch.ops(
            embed_entry,
            p,
            [
                &emb_w.buf, scratch, dummy, dummy, dummy, dummy, dummy, dummy,
            ],
            grid_1d(hidden, 256),
        );

        let gdn_conv_len = channels * 3;
        let gdn_ssm_len = v_heads * gdn_hd * gdn_hd;
        let gdn_layer_stride = gdn_conv_len + gdn_ssm_len;
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for layer in 0..cfg.n_layer {
            if layer == PLE_LAYER {
                if let Some(ple_w) = shared.ple.as_ref() {
                    cfg.ngram
                        .row_ids(
                            &mut self.ngram_previous,
                            token,
                            cfg.ple_eos_token_id as i32,
                            cfg.n_vocab as u32,
                            &mut self.ple_rows,
                        )
                        .map_err(|e| {
                            EngineError::Inference(format!("qwen4exp n-gram hash: {e}"))
                        })?;
                    self.ple_emb.fill(0.0);
                    lookup_rows(
                        &shared.gguf,
                        "per_layer_token_embd.weight",
                        &self.ple_rows,
                        &mut self.ple_emb,
                    )
                    .map_err(|e| EngineError::Inference(format!("qwen4exp n-gram table: {e}")))?;
                    shared.queue.write_buffer(
                        scratch,
                        so.ple_emb as u64 * 4,
                        bytemuck::cast_slice(&self.ple_emb),
                    );
                    let kv = &shared.weights[ple_w.keyvalue];
                    batch.gemv(
                        kv.kind, &kv.buf, kv.rows, kv.cols, 0, scratch, so.ple_emb, scratch,
                        so.ple_key,
                    );
                    let p = OpParams::new()
                        .n(hidden)
                        .groups(streams)
                        .off(0, so.ple_key)
                        .off(1, ple_w.norm_key)
                        .off(2, so.stack)
                        .off(3, ple_w.norm_query)
                        .off(4, so.ple_gate)
                        .f0(cfg.rms_eps)
                        .f1(1.0 / (hidden as f32).sqrt());
                    batch.ops(
                        "ple_norm_gate",
                        p,
                        [scratch, aux, scratch, aux, scratch, dummy, dummy, dummy],
                        (streams as u32, 1),
                    );
                    let p = OpParams::new()
                        .n(hidden)
                        .groups(streams)
                        .off(0, so.ple_value)
                        .off(1, so.ple_gate)
                        .off(2, ple_w.norm_conv)
                        .off(3, so.ple_gated)
                        .off(4, so.ple_gated_normed)
                        .f0(cfg.rms_eps);
                    batch.ops(
                        "ple_gate_rmsnorm",
                        p,
                        [scratch, scratch, aux, scratch, scratch, dummy, dummy, dummy],
                        (streams as u32, 1),
                    );
                    let hlen = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
                    let p = OpParams::new()
                        .n(width)
                        .a(cfg.ple_ngram_size as u32)
                        .c(hlen as u32)
                        .off(0, so.ple_gated_normed)
                        .off(1, so.ple_gated)
                        .off(2, ple_w.conv_taps)
                        .off(3, 0)
                        .off(4, so.stack);
                    batch.ops(
                        "ple_conv_write",
                        p,
                        [
                            scratch,
                            scratch,
                            aux,
                            &self.ple_history,
                            scratch,
                            dummy,
                            dummy,
                            dummy,
                        ],
                        grid_1d(width, 256),
                    );
                }
            }

            let layer_w = &shared.layers[layer];
            // Layer 0 (fresh embedding) and the PLE layer (which injects into
            // the stack just above) need a fresh grouped RMS norm; every other
            // layer consumes the norm produced by the previous fused FFN write.
            let skip_attn_norm = layer != 0 && layer != PLE_LAYER;
            self.hc_read(
                &mut batch,
                &self.so,
                layer_w.hc_attn_down,
                layer_w.hc_attn_up,
                layer_w.attn_hc_norm,
                so.mixed,
                Some(so.hc_raw),
                skip_attn_norm,
            )?;

            match &layer_w.mixer {
                MixerW::Gdn(w) => {
                    let qkv = &shared.weights[w.qkv_beta];
                    batch.gemv(
                        qkv.kind, &qkv.buf, qkv.rows, qkv.cols, 0, scratch, so.mixed, scratch,
                        so.qkv,
                    );
                    let base = gdn_idx * gdn_layer_stride;
                    let p = OpParams::new()
                        .n(channels)
                        .a((2 * kdim) as u32)
                        .b(gdn_hd as u32)
                        .off(0, so.qkv)
                        .off(1, base as u32)
                        .off(2, so.conv)
                        .off(3, w.conv_taps_off)
                        .off(4, 0);
                    batch.ops(
                        "gdn_conv",
                        p,
                        [
                            scratch,
                            &self.gdn_state,
                            scratch,
                            aux,
                            &shared.perm,
                            dummy,
                            dummy,
                            dummy,
                        ],
                        grid_1d(channels, 256),
                    );
                    let koff = so.conv + kdim as u32;
                    let p = OpParams::new()
                        .n(2 * k_heads)
                        .k(gdn_hd)
                        .b(k_heads as u32)
                        .off(0, so.conv)
                        .off(1, so.conv)
                        .f0(1e-6)
                        .f1(1.0 / (gdn_hd as f32).sqrt());
                    batch.ops(
                        "l2norm_heads",
                        p,
                        [scratch, scratch, dummy, dummy, dummy, dummy, dummy, dummy],
                        ((2 * k_heads) as u32, 1),
                    );
                    let per_key = (v_heads / k_heads.max(1)) as u32;
                    let p = OpParams::new()
                        .n(v_heads)
                        .k(gdn_hd)
                        .a(per_key)
                        .off(0, so.conv)
                        .off(1, koff)
                        .off(2, so.conv + (2 * kdim) as u32)
                        .off(3, so.beta_alpha)
                        .off(4, (base + gdn_conv_len) as u32)
                        .off(5, so.core)
                        .off(6, w.ssma_off)
                        .off(7, w.dt_bias_off);
                    batch.ops(
                        "gdn_delta",
                        p,
                        [
                            scratch,
                            &self.gdn_state,
                            aux,
                            &shared.perm,
                            dummy,
                            dummy,
                            dummy,
                            dummy,
                        ],
                        (v_heads as u32, 1),
                    );
                    let z_start = (2 * kdim + vdim) as u32;
                    let p = OpParams::new()
                        .n(v_heads)
                        .k(gdn_hd)
                        .a(k_heads as u32)
                        .c(z_start)
                        .off(0, so.core)
                        .off(1, so.qkv)
                        .off(2, w.ssm_norm_off)
                        .off(4, so.x_tiled)
                        .f0(cfg.rms_eps);
                    batch.ops(
                        "gdn_out_norm",
                        p,
                        [
                            scratch,
                            scratch,
                            aux,
                            &shared.perm,
                            scratch,
                            dummy,
                            dummy,
                            dummy,
                        ],
                        (v_heads as u32, 1),
                    );
                    let outw = &shared.weights[w.ssm_out];
                    batch.gemv(
                        outw.kind, &outw.buf, outw.rows, outw.cols, 0, scratch, so.x_tiled,
                        scratch, so.y,
                    );
                    gdn_idx += 1;
                }
                MixerW::Qsa(w) => {
                    let wqkv = &shared.weights[w.attn_qkv];
                    batch.gemv(
                        wqkv.kind,
                        &wqkv.buf,
                        wqkv.rows,
                        wqkv.cols,
                        0,
                        scratch,
                        so.mixed,
                        scratch,
                        so.q_gate_raw,
                    );
                    let wiqk = &shared.weights[w.indexer_qk];
                    batch.gemv(
                        wiqk.kind, &wiqk.buf, wiqk.rows, wiqk.cols, 0, scratch, so.mixed, scratch,
                        so.iq_raw,
                    );
                    let p = OpParams::new()
                        .n(n_head)
                        .k(qsa_hd)
                        .a(cfg.rope_dim as u32)
                        .b(pos as u32)
                        .off(0, so.q_gate_raw)
                        .off(1, w.q_norm_off)
                        .off(2, shared.inv_freq_off)
                        .off(3, so.q_normed)
                        .off(4, so.gate_sig)
                        .f0(cfg.rms_eps);
                    batch.ops(
                        "qsa_q_norm_rope_gate",
                        p,
                        [scratch, aux, aux, scratch, scratch, dummy, dummy, dummy],
                        (n_head as u32, 1),
                    );
                    let kv_layer_off = (qsa_idx * self.capacity * kvdim) as u32;
                    let p = OpParams::new()
                        .n(n_head_kv)
                        .k(qsa_hd)
                        .a(cfg.rope_dim as u32)
                        .b(pos as u32)
                        .c(kvdim as u32)
                        .off(0, so.k_raw)
                        .off(1, so.v_raw)
                        .off(2, w.k_norm_off)
                        .off(3, shared.inv_freq_off)
                        .off(4, kv_layer_off)
                        .off(5, kv_layer_off)
                        .f0(cfg.rms_eps);
                    batch.ops(
                        "qsa_k_norm_rope_store",
                        p,
                        [
                            scratch, scratch, aux, aux, &self.kv_k, &self.kv_v, dummy, dummy,
                        ],
                        (n_head_kv as u32, 1),
                    );
                    let p = OpParams::new()
                        .n(cfg.indexer_heads)
                        .k(idim)
                        .a(cfg.rope_dim as u32)
                        .b(pos as u32)
                        .off(0, so.iq_raw)
                        .off(1, w.iq_norm_off)
                        .off(2, shared.inv_freq_off)
                        .off(3, so.iq)
                        .f0(cfg.rms_eps);
                    batch.ops(
                        "indexer_q_norm_rope",
                        p,
                        [scratch, aux, aux, scratch, dummy, dummy, dummy, dummy],
                        (cfg.indexer_heads as u32, 1),
                    );
                    let total_tokens = pos + 1;
                    let complete_blocks = total_tokens / ratio;
                    let tail_after = total_tokens % ratio;
                    let write_block = tail_after == 0;
                    let block_start = if write_block {
                        (pos + 1 - ratio) as u32
                    } else {
                        (pos + 1) as u32
                    };
                    let block_index = if write_block {
                        (complete_blocks - 1) as u32
                    } else {
                        0
                    };
                    let pool_layer_off = (qsa_idx * self.max_blocks * idim) as u32;
                    let tail_layer_off = (qsa_idx * idim) as u32;
                    let p = OpParams::new()
                        .k(idim)
                        .a(cfg.rope_dim as u32)
                        .b(block_start)
                        .c(if write_block { 1 } else { 0 })
                        .d(ratio as u32)
                        .e(block_index)
                        .off(0, so.ik_raw)
                        .off(1, tail_layer_off)
                        .off(2, w.ik_norm_off)
                        .off(3, shared.inv_freq_off)
                        .off(4, pool_layer_off)
                        .f0(cfg.rms_eps);
                    batch.ops(
                        "indexer_tail_pool",
                        p,
                        [
                            scratch,
                            &self.tail,
                            aux,
                            aux,
                            &self.pooled,
                            dummy,
                            dummy,
                            dummy,
                        ],
                        (1, 1),
                    );
                    let budget_blocks = cfg.indexer_budget / ratio;
                    if complete_blocks > budget_blocks {
                        let p = OpParams::new()
                            .n(complete_blocks)
                            .k(idim)
                            .a(cfg.indexer_heads as u32)
                            .off(0, so.iq)
                            .off(1, pool_layer_off)
                            .off(2, so.scores)
                            .f0(1.0 / (idim as f32).sqrt());
                        batch.ops(
                            "indexer_scores",
                            p,
                            [
                                scratch,
                                &self.pooled,
                                scratch,
                                dummy,
                                dummy,
                                dummy,
                                dummy,
                                dummy,
                            ],
                            (complete_blocks as u32, 1),
                        );
                        let tail_start = (complete_blocks * ratio) as u32;
                        let p = OpParams::new()
                            .n(complete_blocks)
                            .k(budget_blocks)
                            .a(ratio as u32)
                            .b(tail_after as u32)
                            .c(tail_start)
                            .off(0, so.scores)
                            .off(1, so.positions);
                        batch.ops(
                            "indexer_select_attended",
                            p,
                            [scratch, scratch, dummy, dummy, dummy, dummy, dummy, dummy],
                            (1, 1),
                        );
                        let attended_len = budget_blocks * ratio + tail_after;
                        self.dispatch_attention(
                            &mut batch,
                            &self.so,
                            attended_len,
                            kv_layer_off,
                            true,
                            1,
                            0,
                        )?;
                    } else {
                        let attended_len = pos + 1;
                        self.dispatch_attention(
                            &mut batch,
                            &self.so,
                            attended_len,
                            kv_layer_off,
                            false,
                            1,
                            0,
                        )?;
                    }
                    let wo = &shared.weights[w.attn_out];
                    batch.gemv(
                        wo.kind,
                        &wo.buf,
                        wo.rows,
                        wo.cols,
                        0,
                        scratch,
                        so.attn_out,
                        scratch,
                        so.y,
                    );
                    qsa_idx += 1;
                }
            }

            // Hyper-connection write of the mixer output + the grouped RMS
            // norm of the FFN input in one fused dispatch.
            let p = OpParams::new()
                .n(hidden)
                .groups(streams)
                .off(0, so.stack)
                .off(1, so.y)
                .off(2, so.xnorm)
                .off(3, so.hc_raw)
                .off(4, layer_w.ffn_hc_norm)
                .f0(cfg.rms_eps);
            batch.ops(
                "hc_write_norm",
                p,
                [scratch, scratch, aux, scratch, scratch, dummy, dummy, dummy],
                (streams as u32, 1),
            );

            // FFN hyper-connection read + MoE router logits.
            self.hc_read(
                &mut batch,
                &self.so,
                layer_w.hc_ffn_down,
                layer_w.hc_ffn_up,
                layer_w.ffn_hc_norm,
                so.mixed2,
                Some(so.hc_raw),
                true,
            )?;
            let rw = &shared.weights[layer_w.moe.gate_inp];
            batch.gemv(
                rw.kind,
                &rw.buf,
                rw.rows,
                rw.cols,
                0,
                scratch,
                so.mixed2,
                scratch,
                so.router_logits,
            );

            // GPU-side router softmax/top-k; only the compact top-k expert
            // indices are read back for cache staging.
            let top_k = cfg.n_expert_used;
            let pr = OpParams::new()
                .n(cfg.n_expert)
                .a(top_k as u32)
                .off(0, so.router_logits)
                .off(1, so.top_idx)
                .off(2, so.top_w);
            batch.ops(
                "moe_route_select",
                pr,
                [scratch, scratch, scratch, dummy, dummy, dummy, dummy, dummy],
                (1, 1),
            );
            let moe = &layer_w.moe;
            // Shared expert gate+up (fused SiLU(gate)*up), down, score dot.
            // Encoded into the same batch as the router so the shared expert
            // does not add a submission.
            let mg = &shared.weights[moe.sh_gateup];
            let mg_rw = mg.kind.row_words(mg.cols).map_err(EngineError::Inference)?;
            let shared_up_word = (ff_shared as u32) * mg_rw;
            batch.experts_gate_up(
                mg.kind,
                &mg.buf,
                1,
                ff_shared,
                mg.cols,
                0,
                shared_up_word,
                0,
                scratch,
                so.mixed2,
                0,
                scratch,
                so.sh_h,
                ff_shared as u32,
            );
            let gd = &shared.weights[moe.sh_down];
            batch.gemv(
                gd.kind, &gd.buf, gd.rows, gd.cols, 0, scratch, so.sh_h, scratch, so.sh_down,
            );
            batch.gemv(
                GemvKind::F32,
                aux,
                1,
                hidden,
                moe.shexp_score_off,
                scratch,
                so.mixed2,
                scratch,
                so.dot,
            );
            batch.submit()?;
            let top_idx_words = self.read_u32(scratch, so.top_idx, top_k + 1, &self.router_rb)?;
            if top_idx_words[top_k] != 0 {
                return Err(EngineError::Inference(
                    "qwen4exp gpu: non-finite router logits".into(),
                ));
            }
            let top_idx: Vec<usize> = top_idx_words[..top_k].iter().map(|&v| v as usize).collect();
            for &expert in &top_idx {
                if expert >= cfg.n_expert {
                    return Err(EngineError::Inference(format!(
                        "qwen4exp gpu: router selected expert {expert} outside 0..{}",
                        cfg.n_expert
                    )));
                }
            }

            // Resolve the routed experts in the VRAM cache, stage every expert
            // for this layer into the single active-expert buffer (host upload
            // on a miss, GPU copy on a hit; misses are mirrored into the cache
            // by a GPU copy), then encode the routed MoE block.
            let slot_bytes_u64 = shared.layout_info.expert_slot_bytes;
            let rank_words = (slot_bytes_u64 / 4) as u32;
            let gate_off = moe.gate_off();
            let up_off = moe.up_off();
            let down_off = moe.down_off();
            let gate_word_off = (gate_off / 4) as u32;
            let up_word_off = (up_off / 4) as u32;
            let down_word_off = (down_off / 4) as u32;
            // Validate every host slice before touching the cache so a bad
            // slice cannot leave entries marked resident, then hold the shared
            // cache lock through encoding AND submit: host residency metadata
            // must stay ordered with GPU copy commands that read/write slots.
            let expert_slices: Vec<Vec<(&[u8], usize)>> = top_idx
                .iter()
                .map(|&expert| -> Result<Vec<(&[u8], usize)>, EngineError> {
                    let mut parts = Vec::with_capacity(3);
                    for (tensor, sub_off) in [
                        (&moe.gate_exps, gate_off),
                        (&moe.up_exps, up_off),
                        (&moe.down_exps, down_off),
                    ] {
                        let bytes = shared.gguf.tensor_bytes(&tensor.name)?;
                        let start = expert.checked_mul(tensor.sub_bytes).ok_or_else(|| {
                            EngineError::Inference("expert byte offset overflow".into())
                        })?;
                        let end = start.checked_add(tensor.sub_bytes).ok_or_else(|| {
                            EngineError::Inference("expert byte offset overflow".into())
                        })?;
                        let slice = bytes.get(start..end).ok_or_else(|| {
                            EngineError::Inference(format!(
                                "qwen4exp gpu: expert {expert} slice {start}..{end} out of range for '{}'",
                                tensor.name
                            ))
                        })?;
                        parts.push((slice, sub_off));
                    }
                    Ok(parts)
                })
                .collect::<Result<_, _>>()?;
            let ge = &moe.gate_exps;
            let de = &moe.down_exps;
            let next_norm_off = if layer + 1 < cfg.n_layer {
                shared.layers[layer + 1].attn_hc_norm
            } else {
                shared.out_hc_norm
            };
            let mut cache_guard = shared.cache.lock().map_err(|_| EngineError::LockPoisoned)?;
            let staged_result: Result<(), EngineError> = (|| {
                let cache = &mut *cache_guard;
                for (rank, &expert) in top_idx.iter().enumerate() {
                    if self.fail_next_staging.replace(false) {
                        return Err(EngineError::Inference(
                            "qwen4exp gpu: injected staging failure".into(),
                        ));
                    }
                    let (slot, hit) = cache.acquire(layer, expert);
                    let (chunk_idx, slot_byte) = cache.slot_location(slot);
                    let active_base = (rank as u64) * slot_bytes_u64;
                    if hit {
                        batch.copy_buffer(
                            &cache.chunks[chunk_idx],
                            slot_byte,
                            &self.active_experts,
                            active_base,
                            moe.slot_need as u64,
                        );
                    } else {
                        for &(slice, sub_off) in &expert_slices[rank] {
                            shared.queue.write_buffer(
                                &self.active_experts,
                                active_base + sub_off as u64,
                                slice,
                            );
                            cache.uploaded_bytes += slice.len() as u64;
                        }
                        batch.copy_buffer(
                            &self.active_experts,
                            active_base,
                            &cache.chunks[chunk_idx],
                            slot_byte,
                            moe.slot_need as u64,
                        );
                    }
                }
                // All top-k routed experts in two rank-batched dispatches.
                batch.experts_gate_up(
                    ge.kind,
                    &self.active_experts,
                    top_k as u32,
                    ge.rows_per_expert,
                    ge.cols,
                    gate_word_off,
                    up_word_off,
                    rank_words,
                    scratch,
                    so.mixed2,
                    0,
                    scratch,
                    so.exp_h_all,
                    ge.rows_per_expert as u32,
                );
                batch.experts_down(
                    de.kind,
                    &self.active_experts,
                    top_k as u32,
                    de.rows_per_expert,
                    de.cols,
                    down_word_off,
                    rank_words,
                    scratch,
                    so.exp_h_all,
                    ge.rows_per_expert as u32,
                    scratch,
                    so.exp_down_tmp,
                    de.rows_per_expert as u32,
                );
                // Fused combine + FFN hyper-connection write + next grouped RMS
                // norm (next layer's attention norm, or the final output norm).
                let p = OpParams::new()
                    .n(hidden)
                    .groups(streams)
                    .a(top_k as u32)
                    .off(0, so.exp_down_tmp)
                    .off(1, so.sh_down)
                    .off(2, so.dot)
                    .off(3, so.top_w)
                    .off(4, so.stack)
                    .off(5, so.xnorm)
                    .off(6, next_norm_off)
                    .off(7, so.hc_raw)
                    .f0(cfg.rms_eps);
                batch.ops(
                    "moe_combine_hc_norm",
                    p,
                    [
                        scratch, scratch, scratch, scratch, scratch, scratch, aux, dummy,
                    ],
                    (streams as u32, 1),
                );
                batch.submit()?;
                Ok(())
            })();
            if staged_result.is_err() {
                cache_guard.invalidate();
            }
            drop(cache_guard);
            staged_result?;
        }

        // Final collapse and output head. The last layer's fused FFN write
        // already produced the output-normed `xnorm`.
        self.hc_read(
            &mut batch,
            &self.so,
            shared.out_hc_down,
            shared.out_hc_up,
            shared.out_hc_norm,
            so.mixed,
            None,
            true,
        )?;
        if need_logits {
            let outw = &shared.weights[shared.output];
            batch.gemv(
                outw.kind, &outw.buf, outw.rows, outw.cols, 0, scratch, so.mixed, scratch,
                so.logits,
            );
        }
        batch.submit()?;
        if need_logits {
            let logits = self.read_words(scratch, so.logits, cfg.n_vocab, &self.logits_rb)?;
            self.logits.copy_from_slice(&logits);
        }
        self.pos = pos + 1;
        self.tokens.push(token);
        Ok(())
    }

    /// Process a prompt chunk (2..=PREFILL_CHUNK_TOKENS tokens, all inside the
    /// dense indexer budget) layer-major: dense projections use batched GEMMs
    /// that read each weight row once for all tokens, the router is selected
    /// on the GPU for the whole chunk with one compact readback per layer, and
    /// per-token stateful stages (GDN recurrence, indexer tail pooling,
    /// attention, routed experts) run in token order. Per-token arithmetic
    /// matches the sequential path bit-for-bit.
    fn forward_batch_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let m = tokens.len();
        if m == 0 || m > PREFILL_CHUNK_TOKENS {
            return Err(EngineError::Inference(format!(
                "qwen4exp gpu: batched prefill chunk size {m} outside 1..={PREFILL_CHUNK_TOKENS}"
            )));
        }
        for (t, &token) in tokens.iter().enumerate() {
            if token as usize >= cfg.n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
            if start_pos + t >= self.capacity {
                return Err(EngineError::ContextLengthExceeded {
                    needed: start_pos + t + 1,
                    capacity: self.capacity,
                });
            }
        }
        let so = self.so;
        let stride = so.total_words;
        let so_at = |t: usize| so.shifted((t as u32) * stride);
        let hidden = cfg.n_embd;
        let width = cfg.hc_width();
        let streams = cfg.hc_count;
        let kdim = cfg.gdn_key_dim();
        let vdim = cfg.gdn_value_dim();
        let channels = cfg.gdn_conv_channels();
        let kvdim = cfg.kv_dim();
        let idim = cfg.indexer_head_dim;
        let qsa_hd = cfg.head_dim;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let gdn_hd = cfg.gdn_head_dim;
        let k_heads = cfg.gdn_k_heads;
        let v_heads = cfg.gdn_v_heads;
        let ff_shared = cfg.n_ff_shared;
        let ratio = cfg.indexer_compress_ratio.max(1);
        let top_k = cfg.n_expert_used;
        let scratch = &self.scratch;
        let aux = &shared.aux;
        let dummy = &shared.dummy;

        // Token embeddings (one dispatch per token into its own scratch slot).
        {
            let mut batch = Batch::new(&shared, self.gpu_id);
            let emb_w = &shared.weights[shared.embed];
            let embed_entry = if emb_w.kind == GemvKind::Q8_0 {
                "embed_row_q8_0"
            } else {
                "embed_row_f32"
            };
            for t in 0..m {
                let s = so_at(t);
                let p = OpParams::new()
                    .n(hidden)
                    .a(tokens[t])
                    .groups(streams)
                    .off(0, 0)
                    .off(1, s.stack);
                batch.ops(
                    embed_entry,
                    p,
                    [
                        &emb_w.buf, scratch, dummy, dummy, dummy, dummy, dummy, dummy,
                    ],
                    grid_1d(hidden, 256),
                );
            }
            batch.submit()?;
        }

        let gdn_conv_len = channels * 3;
        let gdn_ssm_len = v_heads * gdn_hd * gdn_hd;
        let gdn_layer_stride = gdn_conv_len + gdn_ssm_len;
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for layer in 0..cfg.n_layer {
            let mut batch = Batch::new(&shared, self.gpu_id);
            if layer == PLE_LAYER {
                if let Some(ple_w) = shared.ple.as_ref() {
                    // Host n-gram lookup is sequential in token order because
                    // it advances the retained predecessor context.
                    for t in 0..m {
                        cfg.ngram
                            .row_ids(
                                &mut self.ngram_previous,
                                tokens[t],
                                cfg.ple_eos_token_id as i32,
                                cfg.n_vocab as u32,
                                &mut self.ple_rows,
                            )
                            .map_err(|e| {
                                EngineError::Inference(format!("qwen4exp n-gram hash: {e}"))
                            })?;
                        self.ple_emb.fill(0.0);
                        lookup_rows(
                            &shared.gguf,
                            "per_layer_token_embd.weight",
                            &self.ple_rows,
                            &mut self.ple_emb,
                        )
                        .map_err(|e| {
                            EngineError::Inference(format!("qwen4exp n-gram table: {e}"))
                        })?;
                        let s = so_at(t);
                        shared.queue.write_buffer(
                            scratch,
                            s.ple_emb as u64 * 4,
                            bytemuck::cast_slice(&self.ple_emb),
                        );
                    }
                    for t in 0..m {
                        let s = so_at(t);
                        let kv = &shared.weights[ple_w.keyvalue];
                        batch.gemv(
                            kv.kind, &kv.buf, kv.rows, kv.cols, 0, scratch, s.ple_emb, scratch,
                            s.ple_key,
                        );
                        let p = OpParams::new()
                            .n(hidden)
                            .groups(streams)
                            .off(0, s.ple_key)
                            .off(1, ple_w.norm_key)
                            .off(2, s.stack)
                            .off(3, ple_w.norm_query)
                            .off(4, s.ple_gate)
                            .f0(cfg.rms_eps)
                            .f1(1.0 / (hidden as f32).sqrt());
                        batch.ops(
                            "ple_norm_gate",
                            p,
                            [scratch, aux, scratch, aux, scratch, dummy, dummy, dummy],
                            (streams as u32, 1),
                        );
                        let p = OpParams::new()
                            .n(hidden)
                            .groups(streams)
                            .off(0, s.ple_value)
                            .off(1, s.ple_gate)
                            .off(2, ple_w.norm_conv)
                            .off(3, s.ple_gated)
                            .off(4, s.ple_gated_normed)
                            .f0(cfg.rms_eps);
                        batch.ops(
                            "ple_gate_rmsnorm",
                            p,
                            [scratch, scratch, aux, scratch, scratch, dummy, dummy, dummy],
                            (streams as u32, 1),
                        );
                        let hlen = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
                        let p = OpParams::new()
                            .n(width)
                            .a(cfg.ple_ngram_size as u32)
                            .c(hlen as u32)
                            .off(0, s.ple_gated_normed)
                            .off(1, s.ple_gated)
                            .off(2, ple_w.conv_taps)
                            .off(3, 0)
                            .off(4, s.stack);
                        batch.ops(
                            "ple_conv_write",
                            p,
                            [
                                scratch,
                                scratch,
                                aux,
                                &self.ple_history,
                                scratch,
                                dummy,
                                dummy,
                                dummy,
                            ],
                            grid_1d(width, 256),
                        );
                    }
                }
            }

            let layer_w = &shared.layers[layer];
            let skip_attn_norm = layer != 0 && layer != PLE_LAYER;
            self.hc_read_batched(
                &mut batch,
                &so,
                stride,
                m,
                layer_w.hc_attn_down,
                layer_w.hc_attn_up,
                layer_w.attn_hc_norm,
                so.mixed,
                Some(so.hc_raw),
                skip_attn_norm,
            )?;

            match &layer_w.mixer {
                MixerW::Gdn(w) => {
                    let qkv = &shared.weights[w.qkv_beta];
                    batch.gemm(
                        qkv.kind, &qkv.buf, qkv.rows, qkv.cols, 0, scratch, so.mixed, so.qkv,
                        stride, m,
                    );
                    let base = gdn_idx * gdn_layer_stride;
                    let p = OpParams::new()
                        .n(channels)
                        .a((2 * kdim) as u32)
                        .b(gdn_hd as u32)
                        .off(0, so.qkv)
                        .off(1, base as u32)
                        .off(2, so.conv)
                        .off(3, w.conv_taps_off)
                        .off(4, 0)
                        .g(m as u32)
                        .h(stride);
                    batch.ops(
                        "gdn_conv",
                        p,
                        [
                            scratch,
                            &self.gdn_state,
                            scratch,
                            aux,
                            &shared.perm,
                            dummy,
                            dummy,
                            dummy,
                        ],
                        grid_1d(channels, 256),
                    );
                    let koff = so.conv + kdim as u32;
                    let p = OpParams::new()
                        .n(2 * k_heads)
                        .k(gdn_hd)
                        .b(k_heads as u32)
                        .off(0, so.conv)
                        .off(1, so.conv)
                        .f0(1e-6)
                        .f1(1.0 / (gdn_hd as f32).sqrt())
                        .h(stride);
                    batch.ops(
                        "l2norm_heads",
                        p,
                        [scratch, scratch, dummy, dummy, dummy, dummy, dummy, dummy],
                        ((2 * k_heads) as u32, m as u32),
                    );
                    let per_key = (v_heads / k_heads.max(1)) as u32;
                    let p = OpParams::new()
                        .n(v_heads)
                        .k(gdn_hd)
                        .a(per_key)
                        .off(0, so.conv)
                        .off(1, koff)
                        .off(2, so.conv + (2 * kdim) as u32)
                        .off(3, so.beta_alpha)
                        .off(4, (base + gdn_conv_len) as u32)
                        .off(5, so.core)
                        .off(6, w.ssma_off)
                        .off(7, w.dt_bias_off)
                        .g(m as u32)
                        .h(stride);
                    batch.ops(
                        "gdn_delta",
                        p,
                        [
                            scratch,
                            &self.gdn_state,
                            aux,
                            &shared.perm,
                            dummy,
                            dummy,
                            dummy,
                            dummy,
                        ],
                        (v_heads as u32, 1),
                    );
                    let z_start = (2 * kdim + vdim) as u32;
                    let p = OpParams::new()
                        .n(v_heads)
                        .k(gdn_hd)
                        .a(k_heads as u32)
                        .c(z_start)
                        .off(0, so.core)
                        .off(1, so.qkv)
                        .off(2, w.ssm_norm_off)
                        .off(4, so.x_tiled)
                        .f0(cfg.rms_eps)
                        .h(stride);
                    batch.ops(
                        "gdn_out_norm",
                        p,
                        [
                            scratch,
                            scratch,
                            aux,
                            &shared.perm,
                            scratch,
                            dummy,
                            dummy,
                            dummy,
                        ],
                        (v_heads as u32, m as u32),
                    );
                    let outw = &shared.weights[w.ssm_out];
                    batch.gemm(
                        outw.kind, &outw.buf, outw.rows, outw.cols, 0, scratch, so.x_tiled, so.y,
                        stride, m,
                    );
                    gdn_idx += 1;
                }
                MixerW::Qsa(w) => {
                    let wqkv = &shared.weights[w.attn_qkv];
                    batch.gemm(
                        wqkv.kind,
                        &wqkv.buf,
                        wqkv.rows,
                        wqkv.cols,
                        0,
                        scratch,
                        so.mixed,
                        so.q_gate_raw,
                        stride,
                        m,
                    );
                    let wiqk = &shared.weights[w.indexer_qk];
                    batch.gemm(
                        wiqk.kind, &wiqk.buf, wiqk.rows, wiqk.cols, 0, scratch, so.mixed,
                        so.iq_raw, stride, m,
                    );
                    let kv_layer_off = (qsa_idx * self.capacity * kvdim) as u32;
                    let pool_layer_off = (qsa_idx * self.max_blocks * idim) as u32;
                    let tail_layer_off = (qsa_idx * idim) as u32;
                    let budget_blocks = cfg.indexer_budget / ratio;
                    let p = OpParams::new()
                        .n(n_head)
                        .k(qsa_hd)
                        .a(cfg.rope_dim as u32)
                        .b(start_pos as u32)
                        .off(0, so.q_gate_raw)
                        .off(1, w.q_norm_off)
                        .off(2, shared.inv_freq_off)
                        .off(3, so.q_normed)
                        .off(4, so.gate_sig)
                        .f0(cfg.rms_eps)
                        .h(stride);
                    batch.ops(
                        "qsa_q_norm_rope_gate",
                        p,
                        [scratch, aux, aux, scratch, scratch, dummy, dummy, dummy],
                        (n_head as u32, m as u32),
                    );
                    let p = OpParams::new()
                        .n(n_head_kv)
                        .k(qsa_hd)
                        .a(cfg.rope_dim as u32)
                        .b(start_pos as u32)
                        .c(kvdim as u32)
                        .off(0, so.k_raw)
                        .off(1, so.v_raw)
                        .off(2, w.k_norm_off)
                        .off(3, shared.inv_freq_off)
                        .off(4, kv_layer_off)
                        .off(5, kv_layer_off)
                        .f0(cfg.rms_eps)
                        .h(stride);
                    batch.ops(
                        "qsa_k_norm_rope_store",
                        p,
                        [
                            scratch, scratch, aux, aux, &self.kv_k, &self.kv_v, dummy, dummy,
                        ],
                        (n_head_kv as u32, m as u32),
                    );
                    let p = OpParams::new()
                        .n(cfg.indexer_heads)
                        .k(idim)
                        .a(cfg.rope_dim as u32)
                        .b(start_pos as u32)
                        .off(0, so.iq_raw)
                        .off(1, w.iq_norm_off)
                        .off(2, shared.inv_freq_off)
                        .off(3, so.iq)
                        .f0(cfg.rms_eps)
                        .h(stride);
                    batch.ops(
                        "indexer_q_norm_rope",
                        p,
                        [scratch, aux, aux, scratch, dummy, dummy, dummy, dummy],
                        (cfg.indexer_heads as u32, m as u32),
                    );
                    // The block-pool state advances sequentially in token order;
                    // dense attention itself is batched across the chunk.
                    for t in 0..m {
                        let s = so_at(t);
                        let pos = start_pos + t;
                        let total_tokens = pos + 1;
                        let complete_blocks = total_tokens / ratio;
                        if complete_blocks > budget_blocks {
                            return Err(EngineError::Inference(format!(
                                "qwen4exp gpu: batched prefill token {pos} crossed the sparse indexer budget"
                            )));
                        }
                        let tail_after = total_tokens % ratio;
                        let write_block = tail_after == 0;
                        let block_start = if write_block {
                            (pos + 1 - ratio) as u32
                        } else {
                            (pos + 1) as u32
                        };
                        let block_index = if write_block {
                            (complete_blocks - 1) as u32
                        } else {
                            0
                        };
                        let p = OpParams::new()
                            .k(idim)
                            .a(cfg.rope_dim as u32)
                            .b(block_start)
                            .c(if write_block { 1 } else { 0 })
                            .d(ratio as u32)
                            .e(block_index)
                            .off(0, s.ik_raw)
                            .off(1, tail_layer_off)
                            .off(2, w.ik_norm_off)
                            .off(3, shared.inv_freq_off)
                            .off(4, pool_layer_off)
                            .f0(cfg.rms_eps);
                        batch.ops(
                            "indexer_tail_pool",
                            p,
                            [
                                scratch,
                                &self.tail,
                                aux,
                                aux,
                                &self.pooled,
                                dummy,
                                dummy,
                                dummy,
                            ],
                            (1, 1),
                        );
                    }
                    self.dispatch_attention(
                        &mut batch,
                        &so,
                        start_pos + 1,
                        kv_layer_off,
                        false,
                        m,
                        stride,
                    )?;
                    let wo = &shared.weights[w.attn_out];
                    batch.gemm(
                        wo.kind,
                        &wo.buf,
                        wo.rows,
                        wo.cols,
                        0,
                        scratch,
                        so.attn_out,
                        so.y,
                        stride,
                        m,
                    );
                    qsa_idx += 1;
                }
            }

            let p = OpParams::new()
                .n(hidden)
                .groups(streams)
                .off(0, so.stack)
                .off(1, so.y)
                .off(2, so.xnorm)
                .off(3, so.hc_raw)
                .off(4, layer_w.ffn_hc_norm)
                .f0(cfg.rms_eps)
                .h(stride);
            batch.ops(
                "hc_write_norm",
                p,
                [scratch, scratch, aux, scratch, scratch, dummy, dummy, dummy],
                (streams as u32, m as u32),
            );
            self.hc_read_batched(
                &mut batch,
                &so,
                stride,
                m,
                layer_w.hc_ffn_down,
                layer_w.hc_ffn_up,
                layer_w.ffn_hc_norm,
                so.mixed2,
                Some(so.hc_raw),
                true,
            )?;
            let rw = &shared.weights[layer_w.moe.gate_inp];
            batch.gemm(
                rw.kind,
                &rw.buf,
                rw.rows,
                rw.cols,
                0,
                scratch,
                so.mixed2,
                so.router_logits,
                stride,
                m,
            );
            let p = OpParams::new()
                .n(cfg.n_expert)
                .a(top_k as u32)
                .off(0, so.router_logits)
                .off(1, so.batch_route_idx)
                .off(2, so.top_w)
                .h(stride);
            batch.ops(
                "moe_route_select",
                p,
                [scratch, scratch, scratch, dummy, dummy, dummy, dummy, dummy],
                (1, m as u32),
            );
            let moe = &layer_w.moe;
            let mg = &shared.weights[moe.sh_gateup];
            let mg_rw = mg.kind.row_words(mg.cols).map_err(EngineError::Inference)?;
            let shared_up_word = (ff_shared as u32) * mg_rw;
            let gd = &shared.weights[moe.sh_down];
            batch.experts_gate_up(
                mg.kind,
                &mg.buf,
                m as u32,
                ff_shared,
                mg.cols,
                0,
                shared_up_word,
                0,
                scratch,
                so.mixed2,
                stride,
                scratch,
                so.sh_h,
                stride,
            );
            batch.gemm(
                gd.kind, &gd.buf, gd.rows, gd.cols, 0, scratch, so.sh_h, so.sh_down, stride, m,
            );
            batch.gemm(
                GemvKind::F32,
                aux,
                1,
                hidden,
                moe.shexp_score_off,
                scratch,
                so.mixed2,
                so.dot,
                stride,
                m,
            );
            batch.submit()?;

            let idx_words = self.read_u32(
                scratch,
                so.batch_route_idx,
                m * (top_k + 1),
                &self.router_rb,
            )?;
            let mut top_ids = vec![vec![0usize; top_k]; m];
            for t in 0..m {
                let base = t * (top_k + 1);
                if idx_words[base + top_k] != 0 {
                    return Err(EngineError::Inference(
                        "qwen4exp gpu: non-finite router logits".into(),
                    ));
                }
                for r in 0..top_k {
                    let expert = idx_words[base + r] as usize;
                    if expert >= cfg.n_expert {
                        return Err(EngineError::Inference(format!(
                            "qwen4exp gpu: router selected expert {expert} outside 0..{}",
                            cfg.n_expert
                        )));
                    }
                    top_ids[t][r] = expert;
                }
            }

            let slot_bytes_u64 = shared.layout_info.expert_slot_bytes;
            let rank_words = (slot_bytes_u64 / 4) as u32;
            let gate_off = moe.gate_off();
            let up_off = moe.up_off();
            let down_off = moe.down_off();
            let gate_word_off = (gate_off / 4) as u32;
            let up_word_off = (up_off / 4) as u32;
            let down_word_off = (down_off / 4) as u32;
            let next_norm_off = if layer + 1 < cfg.n_layer {
                shared.layers[layer + 1].attn_hc_norm
            } else {
                shared.out_hc_norm
            };
            // Stage all tokens' top-k experts into the batched active-expert
            // buffer and run the whole layer's routed MoE (copies, gate+up,
            // down, combine/write/norm) in one submission.
            // Validate every slice before touching the cache, then hold the
            // shared cache lock through encoding AND submit so residency
            // metadata stays ordered with GPU copy commands across slots.
            let mut rb = Batch::new(&shared, self.gpu_id);
            let mut staging_plans: Vec<Vec<(&[u8], usize)>> = Vec::with_capacity(m * top_k);
            for t in 0..m {
                for &expert in &top_ids[t] {
                    let mut parts = Vec::with_capacity(3);
                    for (tensor, sub_off) in [
                        (&moe.gate_exps, gate_off),
                        (&moe.up_exps, up_off),
                        (&moe.down_exps, down_off),
                    ] {
                        let bytes = shared.gguf.tensor_bytes(&tensor.name)?;
                        let start = expert.checked_mul(tensor.sub_bytes).ok_or_else(|| {
                            EngineError::Inference("expert byte offset overflow".into())
                        })?;
                        let end = start.checked_add(tensor.sub_bytes).ok_or_else(|| {
                            EngineError::Inference("expert byte offset overflow".into())
                        })?;
                        let slice = bytes.get(start..end).ok_or_else(|| {
                            EngineError::Inference(format!(
                                "qwen4exp gpu: expert {expert} slice {start}..{end} out of range for '{}'",
                                tensor.name
                            ))
                        })?;
                        parts.push((slice, sub_off));
                    }
                    staging_plans.push(parts);
                }
            }
            let ge = &moe.gate_exps;
            let de = &moe.down_exps;
            let ranks = (m * top_k) as u32;
            let mut cache_guard = shared.cache.lock().map_err(|_| EngineError::LockPoisoned)?;
            let staged_result: Result<(), EngineError> = (|| {
                let cache = &mut *cache_guard;
                for t in 0..m {
                    for (rank, &expert) in top_ids[t].iter().enumerate() {
                        if self.fail_next_staging.replace(false) {
                            return Err(EngineError::Inference(
                                "qwen4exp gpu: injected staging failure".into(),
                            ));
                        }
                        let slot_index = t * top_k + rank;
                        let active_base = (slot_index as u64) * slot_bytes_u64;
                        let (slot, hit) = cache.acquire(layer, expert);
                        let (chunk_idx, slot_byte) = cache.slot_location(slot);
                        if hit {
                            rb.copy_buffer(
                                &cache.chunks[chunk_idx],
                                slot_byte,
                                &self.batch_experts,
                                active_base,
                                moe.slot_need as u64,
                            );
                        } else {
                            for &(slice, sub_off) in &staging_plans[slot_index] {
                                shared.queue.write_buffer(
                                    &self.batch_experts,
                                    active_base + sub_off as u64,
                                    slice,
                                );
                                cache.uploaded_bytes += slice.len() as u64;
                            }
                            rb.copy_buffer(
                                &self.batch_experts,
                                active_base,
                                &cache.chunks[chunk_idx],
                                slot_byte,
                                moe.slot_need as u64,
                            );
                        }
                    }
                }
                rb.experts_gate_up_batched(
                    ge.kind,
                    &self.batch_experts,
                    ranks,
                    top_k as u32,
                    ge.rows_per_expert,
                    ge.cols,
                    gate_word_off,
                    up_word_off,
                    rank_words,
                    scratch,
                    so.mixed2,
                    stride,
                    scratch,
                    so.exp_h_all,
                    stride,
                    ge.rows_per_expert as u32,
                );
                rb.experts_down_batched(
                    de.kind,
                    &self.batch_experts,
                    ranks,
                    top_k as u32,
                    de.rows_per_expert,
                    de.cols,
                    down_word_off,
                    rank_words,
                    scratch,
                    so.exp_h_all,
                    stride,
                    ge.rows_per_expert as u32,
                    scratch,
                    so.exp_down_tmp,
                    stride,
                    de.rows_per_expert as u32,
                );
                let p = OpParams::new()
                    .n(hidden)
                    .groups(streams)
                    .a(top_k as u32)
                    .off(0, so.exp_down_tmp)
                    .off(1, so.sh_down)
                    .off(2, so.dot)
                    .off(3, so.top_w)
                    .off(4, so.stack)
                    .off(5, so.xnorm)
                    .off(6, next_norm_off)
                    .off(7, so.hc_raw)
                    .f0(cfg.rms_eps)
                    .h(stride);
                rb.ops(
                    "moe_combine_hc_norm",
                    p,
                    [
                        scratch, scratch, scratch, scratch, scratch, scratch, aux, dummy,
                    ],
                    (streams as u32, m as u32),
                );
                rb.submit()?;
                Ok(())
            })();
            if staged_result.is_err() {
                cache_guard.invalidate();
            }
            drop(cache_guard);
            staged_result?;
        }

        if need_logits {
            let last = so_at(m - 1);
            let mut out_batch = Batch::new(&shared, self.gpu_id);
            self.hc_read(
                &mut out_batch,
                &last,
                shared.out_hc_down,
                shared.out_hc_up,
                shared.out_hc_norm,
                last.mixed,
                None,
                true,
            )?;
            let outw = &shared.weights[shared.output];
            out_batch.gemv(
                outw.kind,
                &outw.buf,
                outw.rows,
                outw.cols,
                0,
                scratch,
                last.mixed,
                scratch,
                last.logits,
            );
            out_batch.submit()?;
            let logits = self.read_words(scratch, last.logits, cfg.n_vocab, &self.logits_rb)?;
            self.logits.copy_from_slice(&logits);
        }
        self.pos = start_pos + m;
        self.tokens.extend_from_slice(tokens);
        Ok(if need_logits {
            Some(self.logits.clone())
        } else {
            None
        })
    }
}

fn dispatch_zero(
    shared: &Qwen4ExpGpuShared,
    batch: &mut Batch<'_>,
    target: &wgpu::Buffer,
    words: usize,
) {
    if words == 0 {
        return;
    }
    let d = &shared.dummy;
    let p = OpParams::new().n(words).off(0, 0);
    batch.ops(
        "zero_f32",
        p,
        [target, d, d, d, d, d, d, d],
        grid_1d(words, 256),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4exp::config::tests::synthetic_config;

    fn ops_pipeline(
        device: &wgpu::Device,
        entry: &'static str,
    ) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-qwen4-ops-test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/qwen4_ops.wgsl").into()),
        });
        let mut entries = Vec::with_capacity(9);
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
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
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-qwen4-ops-test-bgl"),
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-qwen4-ops-test-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: entry,
            compilation_options: Default::default(),
        });
        (bgl, pipe)
    }

    fn read_back(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: &wgpu::Buffer,
        bytes: u64,
    ) -> Vec<u8> {
        let rb = readback_buffer(device, "loki-qwen4-test-rb", (bytes / 4) as usize);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-qwen4-test-read"),
        });
        enc.copy_buffer_to_buffer(src, 0, &rb, 0, bytes);
        queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        rb.slice(0..bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let view = rb.slice(0..bytes).get_mapped_range();
        let out = view.to_vec();
        drop(view);
        rb.unmap();
        out
    }

    fn gpu_route_select(logits: &[f32], top_k: usize) -> Option<(Vec<u32>, Vec<f32>, u32)> {
        let (_, device, queue) = create_gpu_device().ok()?;
        let (bgl, pipe) = ops_pipeline(&device, "moe_route_select");
        let mut p = [0u32; 32];
        p[0] = logits.len() as u32; // n
        p[12] = top_k as u32; // a
        p[4] = 0; // off0
        p[5] = 0; // off1
        p[6] = 0; // off2
        let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test-route-p"),
            contents: bytemuck::cast_slice(&p),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let b0 = storage_init(&device, "test-route-logits", bytemuck::cast_slice(logits));
        let b1 = storage_buffer(&device, "test-route-idx", ((top_k + 1) * 4) as u64);
        let b2 = storage_buffer(&device, "test-route-w", (top_k.max(1) * 4) as u64);
        let dummy = storage_init(&device, "test-dummy", &[0u8; 16]);
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: pbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: b1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: b2.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: dummy.as_entire_binding(),
            },
        ];
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test-route-bg"),
            layout: &bgl,
            entries: &entries,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-route-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("test-route-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        let idx_raw = read_back(&device, &queue, &b1, ((top_k + 1) * 4) as u64);
        let w_raw = read_back(&device, &queue, &b2, (top_k.max(1) * 4) as u64);
        let idx: Vec<u32> = idx_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let w: Vec<f32> = w_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Some((idx[..top_k].to_vec(), w[..top_k].to_vec(), idx[top_k]))
    }

    fn gpu_indexer_select(
        scores: &[f32],
        budget_blocks: usize,
        ratio: usize,
        tail_count: usize,
        tail_start: u32,
        out_words: usize,
    ) -> Option<Vec<u32>> {
        let (_, device, queue) = create_gpu_device().ok()?;
        let (bgl, pipe) = ops_pipeline(&device, "indexer_select_attended");
        let mut p = [0u32; 32];
        p[0] = scores.len() as u32; // n
        p[1] = budget_blocks as u32; // k
        p[12] = ratio as u32; // a
        p[13] = tail_count as u32; // b
        p[14] = tail_start; // c
        p[4] = 0;
        p[5] = 0;
        let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test-indexer-p"),
            contents: bytemuck::cast_slice(&p),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let b0 = storage_init(&device, "test-indexer-scores", bytemuck::cast_slice(scores));
        let b1 = storage_buffer(&device, "test-indexer-pos", (out_words * 4) as u64);
        let dummy = storage_init(&device, "test-dummy", &[0u8; 16]);
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: pbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: b1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: dummy.as_entire_binding(),
            },
        ];
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test-indexer-bg"),
            layout: &bgl,
            entries: &entries,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-indexer-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("test-indexer-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        let raw = read_back(&device, &queue, &b1, (out_words * 4) as u64);
        Some(
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }

    #[test]
    fn gpu_route_select_matches_cpu_semantics_on_ties_extremes_and_nonfinite() {
        use crate::qwen4exp::ops::moe_route;
        let Some(_) = gpu_route_select(&[0.0], 1) else {
            eprintln!("skipping gpu_route_select_matches_cpu_semantics_on_ties_extremes_and_nonfinite: no GPU adapter");
            return;
        };
        let mut cases: Vec<Vec<f32>> = vec![
            vec![0.0; 16],
            vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 0.0, 0.0],
            (0..256)
                .map(|i| ((i * 37 + 11) % 97) as f32 * 0.125 - 6.0)
                .collect(),
        ];
        let mut extreme: Vec<f32> = vec![-1.0e35; 12];
        extreme[7] = -0.5e35;
        extreme[3] = -2.0e35;
        cases.push(extreme);
        for logits in cases {
            let (idx, weights, flag) = gpu_route_select(&logits, 8).unwrap();
            assert_eq!(flag, 0);
            let mut cpu_logits = logits.clone();
            let (cpu_idx, cpu_w) = moe_route(&mut cpu_logits, 8);
            assert_eq!(idx, cpu_idx.iter().map(|&i| i as u32).collect::<Vec<_>>());
            for (g, c) in weights.iter().zip(cpu_w.iter()) {
                assert!(
                    (g - c).abs() < 2.0e-5,
                    "route weight mismatch GPU {g} CPU {c} (logits {logits:?})"
                );
            }
        }
        // Non-finite logits are flagged instead of producing a silent selection.
        let bad_nan = vec![0.0, f32::NAN, 1.0, 2.0];
        let (_, _, flag) = gpu_route_select(&bad_nan, 2).unwrap();
        assert_eq!(flag, 1, "NaN router logits must set the non-finite flag");
        let bad_inf = vec![0.0, f32::INFINITY, 1.0, 2.0];
        let (_, _, flag) = gpu_route_select(&bad_inf, 2).unwrap();
        assert_eq!(flag, 1, "+inf router logits must set the non-finite flag");
    }

    #[test]
    fn gpu_indexer_select_matches_cpu_on_ties_tails_and_bounds() {
        use crate::qwen4exp::ops::{indexer_attended_positions, select_indexer_blocks};
        let Some(_) = gpu_indexer_select(&[0.0, 1.0], 1, 4, 0, 8, 8) else {
            eprintln!(
                "skipping gpu_indexer_select_matches_cpu_on_ties_tails_and_bounds: no GPU adapter"
            );
            return;
        };
        let cases: Vec<(Vec<f32>, usize, usize, usize)> = vec![
            (vec![0.0; 12], 5, 4, 0),
            ((0..20).map(|i| (i % 4) as f32).collect(), 3, 4, 2),
            (
                (0..64).map(|i| ((i * 29 + 5) % 17) as f32 - 8.0).collect(),
                7,
                3,
                1,
            ),
            (
                (0..300)
                    .map(|i| ((i * 13 + 7) % 23) as f32 * -0.25)
                    .collect(),
                128,
                4,
                3,
            ),
        ];
        for (scores, budget, ratio, tail) in cases {
            let n = scores.len();
            let tail_start = (n * ratio) as u32;
            let out_len = budget * ratio + tail;
            let gpu =
                gpu_indexer_select(&scores, budget, ratio, tail, tail_start, out_len).unwrap();
            let cpu_sel = select_indexer_blocks(&scores, budget);
            let cpu_pos = indexer_attended_positions(n, tail, ratio, &cpu_sel);
            assert_eq!(gpu.len(), out_len);
            let gpu_pos: Vec<u32> = gpu.iter().copied().take(cpu_pos.len()).collect();
            assert_eq!(
                gpu_pos,
                cpu_pos.iter().map(|&p| p as u32).collect::<Vec<_>>(),
                "indexer selection mismatch (budget {budget}, ratio {ratio}, tail {tail})"
            );
            assert!(gpu_pos.windows(2).all(|w| w[0] < w[1]));
            assert!(gpu_pos.iter().all(|&p| p < tail_start + tail as u32));
        }
    }

    #[test]
    fn expert_cache_chunk_sizes_are_exact_and_bounded() {
        let slot_bytes = 2_301_952usize;
        let total_slots = 3731usize;
        let target = 256 * 1024 * 1024u64;
        let chunks = expert_cache_chunk_slots(total_slots, slot_bytes, target);
        assert_eq!(chunks.iter().sum::<usize>(), total_slots);
        assert_eq!(chunks.last().copied(), Some(19));
        assert!(chunks.iter().all(|&n| n > 0 && n <= 116));
        let allocated: u64 = chunks.iter().map(|&n| n as u64 * slot_bytes as u64).sum();
        assert_eq!(allocated, total_slots as u64 * slot_bytes as u64);
        assert!(chunks
            .iter()
            .all(|&n| n as u64 * slot_bytes as u64 <= target));
        // Small caches (fewer slots than one full chunk) fit in one exact chunk.
        assert_eq!(expert_cache_chunk_slots(3, slot_bytes, target), vec![3]);
        assert_eq!(
            expert_cache_chunk_slots(0, slot_bytes, target),
            Vec::<usize>::new()
        );
        // A single slot larger than the chunk target still gets one exact chunk.
        let big = 300 * 1024 * 1024usize;
        assert_eq!(expert_cache_chunk_slots(2, big, target), vec![1, 1]);
    }

    #[test]
    fn expert_layout_rejects_unaligned_row_strides() {
        // Q8_0 cols=96 -> 102-byte row stride (not a multiple of 4).
        let err = validate_expert_layout("gate", GemvKind::Q8_0, 96, 2, 4, 8, 8 * 102)
            .expect_err("Q8_0 row stride 102 must be rejected");
        assert!(matches!(err, EngineError::UnsupportedFeature(_)));
        assert!(err.to_string().contains("word-aligned"), "{err}");
        // Q6_K cols=256 -> 210-byte row stride (not a multiple of 4).
        let err = validate_expert_layout("down", GemvKind::Q6K, 256, 2, 4, 8, 8 * 210)
            .expect_err("Q6_K row stride 210 must be rejected");
        assert!(matches!(err, EngineError::UnsupportedFeature(_)));
        // Q4_K cols=64 is not block-aligned at all.
        assert!(validate_expert_layout("up", GemvKind::Q4K, 64, 2, 4, 8, 8 * 48).is_err());
        // Block- and word-aligned shapes are accepted with exact slice bytes.
        let (_, sub) = validate_expert_layout("g", GemvKind::Q8_0, 64, 2, 4, 8, 8 * 68).unwrap();
        assert_eq!(sub, 4 * 68);
        let (_, sub) = validate_expert_layout("d", GemvKind::Q6K, 512, 2, 4, 8, 8 * 420).unwrap();
        assert_eq!(sub, 4 * 420);
        assert!(validate_expert_layout("u", GemvKind::Q4K, 256, 2, 4, 8, 8 * 144).is_ok());
        // Wrong total row count or byte size stays an error.
        assert!(validate_expert_layout("g", GemvKind::Q8_0, 64, 2, 4, 7, 7 * 68).is_err());
        assert!(validate_expert_layout("g", GemvKind::Q8_0, 64, 2, 4, 8, 8 * 67).is_err());
    }

    #[test]
    fn capacity_limits_are_enforced_before_allocation() {
        let cfg = synthetic_config();
        let generous = 1u64 << 40;
        let ok = validate_gpu_capacity(&cfg, 8, generous, generous).unwrap();
        assert!(ok.scratch_bytes > 0);
        assert_eq!(ok.state_bytes, state_bytes(&cfg, 8) as u64);
        assert!(ok.readback_bytes > 0);
        let err = validate_gpu_capacity(&cfg, 8, 1024, 1024)
            .expect_err("tiny buffer limit must reject the scratch arena");
        assert!(matches!(err, EngineError::UnsupportedFeature(_)));
        assert!(err.to_string().contains("adapter buffer"), "{err}");
        let err = validate_gpu_capacity(&cfg, 2_000_000_000, generous, generous)
            .expect_err("huge context must be rejected before allocation");
        assert!(matches!(err, EngineError::UnsupportedFeature(_)));
        let text = err.to_string();
        assert!(text.contains("u32") || text.contains("buffer"), "{text}");
    }

    #[test]
    fn expert_cache_acquire_evicts_lru_and_reloads() {
        // Pure metadata test (no device buffers needed): slots_per_chunk=2,
        // slot_bytes=8, 3 slots, every key a different (layer, expert).
        let mut cache = ExpertCache {
            chunks: Vec::new(),
            slots_per_chunk: 2,
            slot_bytes: 8,
            keys: vec![None; 3],
            stamps: vec![0; 3],
            map: HashMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            uploaded_bytes: 0,
        };
        let (s0, hit) = cache.acquire(0, 0);
        assert!(!hit && s0 < 3);
        let (s1, hit) = cache.acquire(0, 1);
        assert!(!hit && s1 != s0);
        let (s2, hit) = cache.acquire(0, 2);
        assert!(!hit && s2 != s0 && s2 != s1);
        // Hit refreshes (0,0) so (0,1) becomes LRU.
        assert_eq!(cache.acquire(0, 0), (s0, true));
        let (victim, hit) = cache.acquire(0, 3);
        assert!(!hit);
        assert_eq!(victim, s1, "LRU slot (0,1) must be evicted");
        assert_eq!(cache.map.get(&(0, 1)), None);
        // Reloading (0,1) evicts the next-LRU slot (0,2) and is a miss.
        let (reload, hit) = cache.acquire(0, 1);
        assert!(!hit);
        assert_eq!(reload, s2);
        assert_eq!(cache.acquire(0, 1), (reload, true));
        assert_eq!(cache.acquire(0, 0), (s0, true));
        let (hits, misses, uploaded) = cache.stats();
        assert_eq!(hits, 3);
        assert_eq!(misses, 5);
        assert_eq!(uploaded, 0);
        // Slot locations are chunk-relative and cover exact final chunks.
        assert_eq!(cache.slot_location(0), (0, 0));
        assert_eq!(cache.slot_location(1), (0, 8));
        assert_eq!(cache.slot_location(2), (1, 0));
    }
}
