//! GPU/hybrid forward pass for the MiMo-V2.6-Flash (`mimo2`) architecture.
//!
//! Non-expert weights (embeddings, attention, dense FFN, routers, output head)
//! are uploaded once into VRAM in their raw GGUF storage (Q8_0 raw blocks or
//! F32). Routed MoE experts stay in host mmap / the OS page cache and are
//! streamed into a bounded VRAM LRU cache in per-layer waves; gate/up SiLU and
//! down projections are evaluated by the existing raw Q3_K/Q4_K/Q5_K WGSL
//! kernels over a contiguous active-expert buffer. F32 expert tensors
//! (synthetic/tiny fixtures only) are uploaded directly and evaluated with the
//! generic F32 GEMV kernels.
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
use crate::mimo2::config::Mimo2Config;
use crate::mimo2::ops::{moe_route, rope_inv_freq};
use crate::mimo2::runner::{validate_runner_config, Mimo2Runner};
use crate::mimo2::Mimo2GpuSummary;
use crate::planner::{budget_bytes_from_mib, DEFAULT_VRAM_BUDGET_MIB, MIB, VRAM_HEADROOM_PERCENT};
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
            fast_path: MoeFastPath::Auto,
            max_cache_slots: None,
            shard_slot_limit: None,
        }
    }
}

/// Exact per-layer f32 KV bytes for `capacity` positions: full layers reserve
/// `capacity` rows, sliding layers reserve `min(capacity, swa_span)` rows (both
/// the CPU `SlotState` and the GPU KV buffer use this same formula).
pub(crate) fn mimo2_kv_layer_bytes(cfg: &Mimo2Config, layer: usize, capacity: usize) -> u64 {
    let rows = if cfg.is_swa(layer) {
        capacity.min(cfg.swa_span) as u64
    } else {
        capacity as u64
    };
    rows.saturating_mul(cfg.kv_heads(layer) as u64)
        .saturating_mul((cfg.head_dim + cfg.v_head_dim) as u64)
        .saturating_mul(4)
}

/// Exact f32 KV bytes for text layers `start_layer..end_layer`.
pub(crate) fn mimo2_kv_layers_bytes(
    cfg: &Mimo2Config,
    capacity: usize,
    start_layer: usize,
    end_layer: usize,
) -> u64 {
    let start = start_layer.min(cfg.text_layers);
    let end = end_layer.min(cfg.text_layers).max(start);
    let mut total = 0u64;
    for layer in start..end {
        total = total.saturating_add(mimo2_kv_layer_bytes(cfg, layer, capacity));
    }
    total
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
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub uploads: u64,
    pub uploaded_bytes: u64,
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
struct RawDevParams {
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
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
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
                .checked_add(n)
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
    embed_f32: wgpu::ComputePipeline,
    embed_q8: wgpu::ComputePipeline,
    rmsnorm: wgpu::ComputePipeline,
    silu_mul: wgpu::ComputePipeline,
    rope_qk: wgpu::ComputePipeline,
    kv_store: wgpu::ComputePipeline,
    attn: wgpu::ComputePipeline,
    combine: wgpu::ComputePipeline,
    scale_add: wgpu::ComputePipeline,
    raw_gate_up_q3k: wgpu::ComputePipeline,
    raw_down_q3k: wgpu::ComputePipeline,
    raw_down_q4k: wgpu::ComputePipeline,
    raw_down_q5k: wgpu::ComputePipeline,
}

struct Mimo2Layouts {
    gemv: wgpu::BindGroupLayout,
    silu: wgpu::BindGroupLayout,
    rope: wgpu::BindGroupLayout,
    attn: wgpu::BindGroupLayout,
    combine: wgpu::BindGroupLayout,
    scale: wgpu::BindGroupLayout,
    raw: wgpu::BindGroupLayout,
    gemv_layout: wgpu::PipelineLayout,
    silu_layout: wgpu::PipelineLayout,
    rope_layout: wgpu::PipelineLayout,
    attn_layout: wgpu::PipelineLayout,
    combine_layout: wgpu::PipelineLayout,
    scale_layout: wgpu::PipelineLayout,
    raw_layout: wgpu::PipelineLayout,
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
        let raw_layout = pipeline_layout(device, "mimo2-raw-pl", &raw);
        Self {
            gemv,
            silu,
            rope,
            attn,
            combine,
            scale,
            raw,
            gemv_layout,
            silu_layout,
            rope_layout,
            attn_layout,
            combine_layout,
            scale_layout,
            raw_layout,
        }
    }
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
        rope_qk: make_pipeline(
            device,
            &layouts.rope_layout,
            "mimo2-rope-qk",
            include_str!("../shaders/mimo2_rope_kv.wgsl"),
            "rope_qk",
        ),
        kv_store: make_pipeline(
            device,
            &layouts.rope_layout,
            "mimo2-kv-store",
            include_str!("../shaders/mimo2_rope_kv.wgsl"),
            "kv_store",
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
        raw_gate_up_q3k: make_pipeline(
            device,
            &layouts.raw_layout,
            "mimo2-raw-gate-up-q3k",
            include_str!("../shaders/moe_raw_q3k.wgsl"),
            "gate_up_dev",
        ),
        raw_down_q3k: make_pipeline(
            device,
            &layouts.raw_layout,
            "mimo2-raw-down-q3k",
            include_str!("../shaders/moe_raw_q3k.wgsl"),
            "down_dev",
        ),
        raw_down_q4k: make_pipeline(
            device,
            &layouts.raw_layout,
            "mimo2-raw-down-q4k",
            include_str!("../shaders/moe_raw_q4k.wgsl"),
            "down_dev",
        ),
        raw_down_q5k: make_pipeline(
            device,
            &layouts.raw_layout,
            "mimo2-raw-down-q5k",
            include_str!("../shaders/moe_raw_q5k.wgsl"),
            "down_dev",
        ),
    }
}

// ---------------------------------------------------------------------------
// Weight metadata / upload
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GemvKind {
    F32,
    Q8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawDownKind {
    Q3K,
    Q4K,
    Q5K,
}

impl RawDownKind {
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
    buffer: wgpu::Buffer,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    byte_len: u64,
}

impl GpuMatrix {
    fn gemv_kind(&self) -> Result<GemvKind, EngineError> {
        match self.ty {
            GgmlType::F32 => Ok(GemvKind::F32),
            GgmlType::Q8_0 => Ok(GemvKind::Q8),
            other => Err(gpu_err(format!(
                "matrix type {:?} is not supported by the mimo2 GPU backend (supported: F32, Q8_0)",
                other
            ))),
        }
    }
}

fn upload_matrix(
    device: &wgpu::Device,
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
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(name),
        size: padded,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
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
    bias_host: Vec<Option<Vec<f32>>>,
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
    let mut bias_host = Vec::with_capacity(layers);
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
            let _ = push(&b);
            bias_host.push(Some(b));
        } else {
            bias_host.push(None);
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
        bias_host,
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
    _weights: Vec<wgpu::Buffer>,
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
    k_cache_off: u32,
    v_cache_off: u32,
    k_row_stride: u32,
    v_row_stride: u32,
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

struct RawOps {
    gate_up: RawBindOp,
    down_q3k: Option<RawBindOp>,
    down_q4k: Option<RawBindOp>,
    down_q5k: Option<RawBindOp>,
    combine: RawBindOp,
    shards: Vec<wgpu::Buffer>,
    shard_slots: Vec<u32>,
    active: wgpu::Buffer,
    slot_bytes: u64,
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
    gate_mat_words: u32,
    raw_layer_count: usize,
    total_keys: u32,
}

fn raw_slot_layout(
    gguf: &GgufFile,
    cfg: &Mimo2Config,
    layers: usize,
) -> Result<Option<RawSlotLayout>, EngineError> {
    let mut raw_layers = 0usize;
    let mut gate_row_words = 0u32;
    let mut max_down_words = 0u32;
    let hidden = cfg.n_embd;
    let ff = cfg.n_ff_expert;
    for layer in 0..layers.min(cfg.text_layers) {
        if !cfg.is_moe(layer) {
            continue;
        }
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
        gate_mat_words,
        raw_layer_count: raw_layers,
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
        }
    }
}

struct GpuExecState {
    cache: ExpertCache,
    staging: Vec<u8>,
    readback: wgpu::Buffer,
    readback_elems: usize,
}

// ---------------------------------------------------------------------------
// Shared context
// ---------------------------------------------------------------------------

pub(crate) struct Mimo2GpuShared {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    cfg: Mimo2Config,
    capacity: usize,
    layers: usize,
    gguf: Arc<GgufFile>,
    aux: wgpu::Buffer,
    aux_layout: AuxLayout,
    act: wgpu::Buffer,
    act_layout: ActLayout,
    scores: wgpu::Buffer,
    #[allow(dead_code)]
    moe_act: wgpu::Buffer,
    #[allow(dead_code)]
    moe_tmp: wgpu::Buffer,
    expert_w: wgpu::Buffer,
    #[allow(dead_code)]
    route: wgpu::Buffer,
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
    kv_total_floats: u32,
    kv_bytes_gpu: usize,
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
    ) -> Result<Arc<Self>, EngineError> {
        validate_runner_config(&cfg)?;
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

        // KV layout for layers 0..layers (one buffer per runner).
        let mut kv_cur: u32 = 0;
        let mut kv_info: Vec<(u32, u32, u32, u32, u32)> = Vec::with_capacity(layers);
        for layer in 0..layers {
            let kv_heads = cfg.kv_heads(layer) as u32;
            let k_row = kv_heads * cfg.head_dim as u32;
            let v_row = kv_heads * cfg.v_head_dim as u32;
            let rows = if cfg.is_swa(layer) {
                capacity.min(cfg.swa_span) as u32
            } else {
                capacity as u32
            };
            let k_floats = rows
                .checked_mul(k_row)
                .ok_or_else(|| gpu_err("KV cache layout overflow"))?;
            let v_floats = rows
                .checked_mul(v_row)
                .ok_or_else(|| gpu_err("KV cache layout overflow"))?;
            let k_off = kv_cur;
            let v_off = kv_cur
                .checked_add(k_floats)
                .ok_or_else(|| gpu_err("KV cache layout overflow"))?;
            kv_cur = v_off
                .checked_add(v_floats)
                .ok_or_else(|| gpu_err("KV cache layout overflow"))?;
            kv_info.push((k_off, v_off, k_row, v_row, rows));
        }
        let kv_total_floats = kv_cur;
        let kv_bytes_gpu_slot = kv_total_floats as u64 * 4;
        let kv_bytes_gpu = usize::try_from(kv_bytes_gpu_slot)
            .map_err(|_| gpu_err("mimo2 GPU KV cache size overflow"))?;
        let max_buffer = limits.max_buffer_size;
        let max_binding = limits.max_storage_buffer_binding_size as u64;
        if kv_bytes_gpu_slot > max_buffer || kv_bytes_gpu_slot > max_binding {
            return Err(gpu_err(format!(
                "mimo2 GPU KV cache needs {} MiB per slot for context {} and {} GPU layers, above device buffer limit {} MiB; lower --ctx-size",
                kv_bytes_gpu_slot / MIB,
                capacity,
                layers,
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
        let active_bytes = raw_layout
            .as_ref()
            .map(|l| l.slot_bytes.saturating_mul(topk_u as u64))
            .unwrap_or(0);
        if let Some(layout) = raw_layout.as_ref() {
            let slot_limit = max_buffer.min(max_binding);
            if layout.slot_bytes > slot_limit || active_bytes > slot_limit {
                return Err(gpu_err(format!(
                    "expert slot ({} bytes) or active wave ({} bytes) exceeds device storage binding limit {} bytes; use --gpu-layers 0 or another adapter",
                    layout.slot_bytes, active_bytes, slot_limit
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
        let fixed_other = align_up_u64(act_bytes, 256)
            + align_up_u64(scores_elems as u64 * 4, 256)
            + align_up_u64((topk * cfg.n_ff_expert) as u64 * 4, 256)
            + align_up_u64((topk * cfg.n_embd) as u64 * 4, 256)
            + align_up_u64(aux_layout.bytes, 256)
            + align_up_u64(active_bytes, 256)
            + 2 * MIB;
        let fixed_total = dense_weight_bytes
            .saturating_add(fixed_f32_expert)
            .saturating_add(kv_bytes_gpu_total_u64)
            .saturating_add(fixed_other);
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

        let mut layers_data: Vec<SharedLayer> = Vec::with_capacity(layers);
        let mut raw_needs = (false, false, false); // q3k, q4k, q5k down
        let mut any_f32_expert = false;
        let mut any_dense = false;
        for layer in 0..layers {
            let p = format!("blk.{layer}.");
            let is_swa = cfg.is_swa(layer);
            let is_moe = cfg.is_moe(layer);
            let kv_heads = cfg.kv_heads(layer);
            let (q_rows, k_rows, _v_rows) = cfg.qkv_layout(layer);
            let (k_cache_off, v_cache_off, k_row_stride, v_row_stride, _rows) = kv_info[layer];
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
                    match down_kind {
                        RawDownKind::Q3K => raw_needs.0 = true,
                        RawDownKind::Q4K => raw_needs.1 = true,
                        RawDownKind::Q5K => raw_needs.2 = true,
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
            layers_data.push(SharedLayer {
                is_swa,
                is_moe,
                kv_heads,
                q_rows,
                k_rows,
                inv_off,
                sink_off: aux_layout.sinks[layer],
                k_cache_off,
                v_cache_off,
                k_row_stride,
                v_row_stride,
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
            let make_raw_bind = |label: &str, params: RawDevParams| -> RawBindOp {
                let param = make_uniform(&device, label, bytemuck::bytes_of(&params));
                let bg = bind_group(
                    &device,
                    &layouts.raw,
                    label,
                    &[
                        bind_buf(0, &act),
                        bind_buf(1, &route),
                        bind_buf(2, &param),
                        bind_buf(3, &active_buf),
                        bind_buf(4, &moe_act),
                        bind_buf(5, &moe_tmp),
                    ],
                );
                RawBindOp { param, bg }
            };
            let gate_up = make_raw_bind(
                "mimo2-raw-gate-up-bg",
                RawDevParams {
                    rows: cfg.n_ff_expert as u32,
                    cols: cfg.n_embd as u32,
                    in_off: act_layout.normed,
                    out_off: 0,
                    experts_off: 0,
                    slot_words: layout.slot_words,
                    layer_base_word: 0,
                    mat_off_words: 0,
                    row_words: layout.gate_row_words,
                    topk: topk_u,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                    _p4: 0,
                    _p5: 0,
                },
            );
            let make_down = |label: &str, row_words: u32, need: bool| -> Option<RawBindOp> {
                if !need {
                    return None;
                }
                Some(make_raw_bind(
                    label,
                    RawDevParams {
                        rows: cfg.n_embd as u32,
                        cols: cfg.n_ff_expert as u32,
                        in_off: 0,
                        out_off: 0,
                        experts_off: 0,
                        slot_words: layout.slot_words,
                        layer_base_word: 0,
                        mat_off_words: layout.gate_mat_words.saturating_mul(2),
                        row_words,
                        topk: topk_u,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                        _p4: 0,
                        _p5: 0,
                    },
                ))
            };
            let down_q3k = make_down(
                "mimo2-raw-down-q3k-bg",
                RawDownKind::Q3K.row_words(cfg.n_ff_expert),
                raw_needs.0,
            );
            let down_q4k = make_down(
                "mimo2-raw-down-q4k-bg",
                RawDownKind::Q4K.row_words(cfg.n_ff_expert),
                raw_needs.1,
            );
            let down_q5k = make_down(
                "mimo2-raw-down-q5k-bg",
                RawDownKind::Q5K.row_words(cfg.n_ff_expert),
                raw_needs.2,
            );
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
            Some(RawOps {
                gate_up,
                down_q3k,
                down_q4k,
                down_q5k,
                combine: RawBindOp {
                    param: combine_param,
                    bg: combine_bg,
                },
                shards,
                shard_slots: shard_slots.clone(),
                active: active_buf,
                slot_bytes: layout.slot_bytes,
            })
        } else {
            None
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
        let readback_elems = cfg.n_vocab.max(cfg.n_expert).max(cfg.n_embd).max(4);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mimo2-readback"),
            size: (readback_elems * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = if slot_bytes > 0 && raw_layout.is_some() {
            vec![0u8; topk * slot_bytes as usize]
        } else {
            Vec::new()
        };

        let expert_format = match raw_layout.as_ref() {
            Some(_l) => {
                let mut downs = Vec::new();
                if raw_needs.0 {
                    downs.push("Q3_K");
                }
                if raw_needs.1 {
                    downs.push("Q4_K");
                }
                if raw_needs.2 {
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
            vram_budget_mib: budget_mib,
            prefetch,
        };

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
            }),
            kv_total_floats,
            kv_bytes_gpu,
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
                "gpu (mimo2, {}, {}/{} layers, kv f32, experts {})",
                s.adapter, s.gpu_layers, self.cfg.text_layers, s.expert_format
            )
        } else {
            format!(
                "hybrid (mimo2, {}, {} GPU layers (first) + {} CPU layers, kv f32, experts {})",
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
        let kv_bytes = self.kv_total_floats as u64 * 4;
        let kv = make_storage(
            &self.device,
            "mimo2-kv",
            kv_bytes,
            wgpu::BufferUsages::empty(),
        )?;
        let mut layer_res = Vec::with_capacity(self.layers);
        for layer in 0..self.layers {
            let sl = &self.layers_data[layer];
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
                    k_cache_off: sl.k_cache_off,
                    v_cache_off: sl.v_cache_off,
                    k_row_stride: sl.k_row_stride,
                    v_row_stride: sl.v_row_stride,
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
                    bind_buf(1, &kv),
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
                    k_cache_off: sl.k_cache_off,
                    v_cache_off: sl.v_cache_off,
                    k_row_stride: sl.k_row_stride,
                    v_row_stride: sl.v_row_stride,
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
                    bind_buf(1, &kv),
                    bind_buf(2, &self.aux),
                    bind_buf(3, &self.scores),
                    bind_buf(4, &attn_param),
                ],
            );
            layer_res.push(RunnerLayerRes {
                rope_param,
                rope_bg,
                attn_param,
                attn_bg,
            });
        }
        Ok(Mimo2GpuRunner {
            shared: Arc::clone(self),
            _kv: kv,
            layer_res,
            pos: 0,
            tokens: Vec::new(),
            capacity: self.capacity,
            layers: self.layers,
            logits: vec![0.0f32; self.cfg.n_vocab],
        })
    }
}

struct RunnerLayerRes {
    rope_param: wgpu::Buffer,
    rope_bg: wgpu::BindGroup,
    attn_param: wgpu::Buffer,
    attn_bg: wgpu::BindGroup,
}

// The shared struct carries the expert SiLU op; add it as a field via a small
// wrapper to avoid exposing another mode.

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------

pub struct Mimo2GpuRunner {
    shared: Arc<Mimo2GpuShared>,
    // Kept alive for the runner bind groups' KV storage.
    _kv: wgpu::Buffer,
    layer_res: Vec<RunnerLayerRes>,
    pos: usize,
    tokens: Vec<u32>,
    capacity: usize,
    layers: usize,
    logits: Vec<f32>,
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
        let budget_mib = options.vram_budget_mib.unwrap_or(DEFAULT_VRAM_BUDGET_MIB);
        let prefetch = options.fast_path != MoeFastPath::Off;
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
        )?;
        shared.create_runner()
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.tokens.clear();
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
        self.reset();
        for (i, &token) in prefix.iter().enumerate() {
            if let Err(error) = self.forward_gpu_inner(token, i, false) {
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

    pub fn config(&self) -> &Mimo2Config {
        &self.shared.cfg
    }

    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F32
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f32"
    }

    pub fn kv_bytes(&self) -> usize {
        self.shared.kv_bytes_gpu
    }

    /// Exact per-slot GPU KV bytes at `capacity` positions (matches the CPU
    /// `state_bytes_at` formula and the GPU allocation).
    pub fn kv_bytes_at(&self, capacity: usize) -> usize {
        let bytes = mimo2_kv_layers_bytes(&self.shared.cfg, capacity, 0, self.shared.layers);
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
        self.shared
            .exec
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .cache
            .stats()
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

        // Embedding.
        write_param(
            queue,
            &shared.embed.param,
            &EmbedParams {
                token,
                out_off: act_layout.h,
                hidden: cfg.n_embd as u32,
                _p0: 0,
            },
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mimo2-gpu-token"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mimo2-embed-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(match shared.embed.kind {
                GemvKind::F32 => &shared.pipelines.embed_f32,
                GemvKind::Q8 => &shared.pipelines.embed_q8,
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
                k_cache_off: sl.k_cache_off,
                v_cache_off: sl.v_cache_off,
                k_row_stride: sl.k_row_stride,
                v_row_stride: sl.v_row_stride,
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
                k_cache_off: sl.k_cache_off,
                v_cache_off: sl.v_cache_off,
                k_row_stride: sl.k_row_stride,
                v_row_stride: sl.v_row_stride,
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
                // rope_qk
                if cfg.rope_dim > 0 {
                    let total_pairs = (cfg.n_head + sl.kv_heads) * (cfg.rope_dim / 2);
                    pass.set_pipeline(&shared.pipelines.rope_qk);
                    pass.set_bind_group(0, &lr.rope_bg, &[]);
                    pass.dispatch_workgroups((total_pairs as u32).div_ceil(128), 1, 1);
                }
                // kv_store
                let kv_elems = sl.kv_heads * (cfg.head_dim + cfg.v_head_dim);
                pass.set_pipeline(&shared.pipelines.kv_store);
                pass.set_bind_group(0, &lr.rope_bg, &[]);
                pass.dispatch_workgroups((kv_elems as u32).div_ceil(128), 1, 1);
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
                }
            }

            if sl.is_moe {
                // Router logits must be read back to choose experts and to
                // address the host-mmap / VRAM cache tiers.
                let _ = sl.is_moe;
                queue.submit(Some(encoder.finish()));
                let router_logits =
                    read_act_f32(&shared, &mut exec, act_layout.router, cfg.n_expert)?;
                let bias = shared.aux_layout.bias_host[layer]
                    .as_deref()
                    .ok_or_else(|| gpu_err(format!("missing router bias for layer {layer}")))?;
                let mut top_idx = vec![0usize; cfg.n_expert_used];
                let mut top_w = vec![0.0f32; cfg.n_expert_used];
                moe_route(
                    &router_logits,
                    bias,
                    cfg.n_expert_used,
                    &mut top_idx,
                    &mut top_w,
                );
                write_bytes(queue, &shared.expert_w, 0, bytemuck::cast_slice(&top_w));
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
                Ok(None)
            } else {
                // Blocking readback-map synchronization (also flushes pending
                // queue writes) before the next token reuses scratch/params.
                let _ = read_act_f32(&shared, &mut exec, act_layout.h, 1)?;
                Ok(None)
            }
        } else {
            // Partial GPU prefix: finish layers and return the hidden state.
            queue.submit(Some(encoder.finish()));
            let hidden = read_act_f32(&shared, &mut exec, act_layout.h, cfg.n_embd)?;
            Ok(Some(hidden))
        }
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
            // gate_up_dev over all selected experts at once.
            pass.set_pipeline(&shared.pipelines.raw_gate_up_q3k);
            pass.set_bind_group(0, &raw.gate_up.bg, &[]);
            let gate_rows = meta.gate_rows as u32;
            let gx = gate_rows.div_ceil(8).min(65535);
            let gy = gate_rows.div_ceil(8).div_ceil(65535).max(1);
            pass.dispatch_workgroups(gx, gy, topk as u32);
            // down_dev
            let down_op = match down_kind {
                RawDownKind::Q3K => raw.down_q3k.as_ref(),
                RawDownKind::Q4K => raw.down_q4k.as_ref(),
                RawDownKind::Q5K => raw.down_q5k.as_ref(),
            }
            .ok_or_else(|| gpu_err("raw down op missing for expert type"))?;
            let pipeline = match down_kind {
                RawDownKind::Q3K => &shared.pipelines.raw_down_q3k,
                RawDownKind::Q4K => &shared.pipelines.raw_down_q4k,
                RawDownKind::Q5K => &shared.pipelines.raw_down_q5k,
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &down_op.bg, &[]);
            let down_rows = meta.down_rows as u32;
            let dx = down_rows.div_ceil(8).min(65535);
            let dy = down_rows.div_ceil(8).div_ceil(65535).max(1);
            pass.dispatch_workgroups(dx, dy, topk as u32);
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

fn encode_gemv<'a>(pass: &mut wgpu::ComputePass<'a>, shared: &'a Mimo2GpuShared, op: &'a GemvOp) {
    let pipeline = match op.kind {
        GemvKind::F32 => &shared.pipelines.gemv_f32,
        GemvKind::Q8 => &shared.pipelines.gemv_q8,
    };
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &op.bg, &[]);
    let gx = op.rows.min(65535).max(1);
    let gy = op.rows.div_ceil(65535).max(1);
    pass.dispatch_workgroups(gx, gy, 1);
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

/// Host-materialize the missed experts of one routed wave into `staging`.
/// Pure with respect to the expert cache: callers publish/evict cache
/// entries only after this returns `Ok`.
fn stage_missing_experts(
    gguf: &GgufFile,
    meta: &ExpertLayerMeta,
    top_idx: &[usize],
    initial_hits: &[Option<u32>],
    staging: &mut [u8],
    slot_bytes: u64,
    prefetch: bool,
) -> Result<(), EngineError> {
    let topk = top_idx.len();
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
            .map(|(rank, chunk)| match initial_hits[rank] {
                Some(_) => Ok(()),
                None => {
                    let expert = top_idx[rank];
                    let gate_bytes = gguf.tensor_bytes(trio.0)?;
                    let up_bytes = gguf.tensor_bytes(trio.1)?;
                    let down_bytes = gguf.tensor_bytes(trio.2)?;
                    pack_expert_slot(chunk, meta, expert, gate_bytes, up_bytes, down_bytes)
                }
            })
            .collect();
        results?;
    } else {
        let gate_bytes = gguf.tensor_bytes(&meta.gate_name)?;
        let up_bytes = gguf.tensor_bytes(&meta.up_name)?;
        let down_bytes = gguf.tensor_bytes(&meta.down_name)?;
        for (rank, chunk) in staging.chunks_mut(stride).take(topk).enumerate() {
            if initial_hits[rank].is_none() {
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
        let kv_per_slot = mimo2_kv_layers_bytes(cfg, capacity, 0, layers);
        if kv_per_slot > kv_buffer_limit {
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
    let kv_bytes = mimo2_kv_layers_bytes(cfg, capacity, 0, layers).saturating_mul(slots);
    let raw_layout = raw_slot_layout(gguf, cfg, layers)?;
    let active_bytes = raw_layout
        .as_ref()
        .map(|l| l.slot_bytes * topk as u64)
        .unwrap_or(0);
    Ok(dense
        + f32_expert
        + kv_bytes
        + align_up_u64(act_bytes, 256)
        + align_up_u64(scores_bytes, 256)
        + align_up_u64(moe_act_bytes, 256)
        + align_up_u64(moe_tmp_bytes, 256)
        + align_up_u64(aux_bytes, 256)
        + align_up_u64(active_bytes, 256)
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
        let budget_mib = options.vram_budget_mib.unwrap_or(DEFAULT_VRAM_BUDGET_MIB);
        let prefetch = options.fast_path != MoeFastPath::Off;
        let cpu = Mimo2Runner::new(Arc::clone(&gguf), cfg.clone(), capacity)?;
        let cpu_kv_bytes = cpu.state_bytes_from_layer(capacity, split);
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
        self.reset();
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

    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F32
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f32"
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
        let gguf = tiny_dense_gguf(&cfg);
        let capacity = 8192usize;
        let kv_slot = mimo2_kv_layers_bytes(&cfg, capacity, 0, 1);
        assert_eq!(kv_slot, 8192 * 1 * 24 * 4);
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
        let gguf = Arc::new(tiny_dense_gguf(&cfg));
        let capacity = 16384usize;
        let kv_slot = mimo2_kv_layers_bytes(&cfg, capacity, 0, 1); // ~1.5 MiB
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
        assert!(stage_missing_experts(
            &gguf,
            &bad,
            &[0, 1],
            &[None, None],
            &mut staging,
            slot_bytes,
            false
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
}
