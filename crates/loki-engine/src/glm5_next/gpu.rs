//! wgpu/WGSL GPU/hybrid execution for GLM-5.3-Flash (`glm5-next`).
//!
//! Coverage (honest hybrid; see `docs/GLM5_GPU.md`):
//! - On the GPU: embedding lookup, all dense projections (`Q8_0` / `F32` /
//!   `Q3_K` / `Q4_K` / `Q6_K` / `IQ3_XXS` / `IQ4_XS` raw GEMV kernels,
//!   including the Q6_K output head and per-head MLA `attn_k_b`/`attn_v_b`
//!   absorption/expansion), mHC Sinkhorn planning/collapse/combine, KDA
//!   convolution/decay/delta recurrence/gated norm, NoPE MLA query/kv LoRA
//!   norms, DSA indexer compression/scores/GPU top-k group selection,
//!   absorbed MLA attention, dense clamped SwiGLU, MoE router selection,
//!   shared experts and rank-batched routed expert gate/up/down over raw
//!   quantized weights.
//! - Memory tiers: dense weights, GPU state and the most used routed experts in
//!   VRAM; as many other experts as fit in a host-RAM tier (`host_experts`),
//!   which the CPU evaluates in place; the rest is read from the checkpoint on
//!   demand. With the host tier disabled every routed expert is staged from the
//!   mapped file into a top-8 active buffer per layer and runs on the GPU.
//! - On the CPU (host orchestration): expert selection from a compact router
//!   readback per MoE layer, evaluation of host-tier experts, sampling and
//!   the final logits readback. For a partial GPU prefix (`--gpu-layers N`)
//!   the CPU tail executes layers `N..45` plus output head with the unchanged
//!   CPU kernels (`Glm5NextCpuTailRunner`).

mod prefill;

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use loki_gguf::quant_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS};
use loki_gguf::{GgmlType, GgufFile};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::glm5_next::config::{
    Glm5NextConfig, Glm5NextGpuLayout, Glm5NextSummary, MixerKind, HC_COUNT,
};
use crate::glm5_next::ops::moe_route;
use crate::glm5_next::runner::Glm5NextCpuTailRunner;
use crate::glm5_next::state::SlotState;
use crate::gpu::{
    create_gpu_device, fits_gemv4, gemv4_width, quant_gemv4_source, QUANT_SEGMENTS_WGSL,
};
use crate::gpu_awake::GpuKeepAwake;
use crate::gpu_checkpoint::Checkpoints;
use crate::gpu_context::{Placement, Resize};
use crate::gpu_gemm::{self, DenseParams, Groups};
use crate::gpu_memory::WeightBuffer;
use crate::gpu_stream::OnDemand;
use crate::host_experts::{
    default_host_expert_budget_mib, release_mapping, EvalScratch, ExpertActivation, ExpertLayer,
    ExpertView, HostExperts, RoutedExpert, VramExperts,
};
use crate::keeps::{Both, InVram, Keeps, Marks, Memory, Rows, Vram};
use crate::mimo2::MAX_HOST_EXPERT_CACHE_MIB;
use crate::prompt_images::PromptImages;
use crate::EngineError;

/// Default total VRAM budget (MiB) when `--vram-budget-mib` is not given.
pub const DEFAULT_GLM5_VRAM_BUDGET_MIB: u64 = 12_288;
/// Default VRAM routed-expert cache cap (MiB); the cache fills leftover VRAM
/// up to this cap and the total routed-expert key count.
pub const DEFAULT_GLM5_EXPERT_CACHE_MIB: u64 = 8_192;
/// Maximum accepted `--moe-expert-cache-mib` value (MiB).
pub use crate::glm5_next::MAX_GLM5_EXPERT_CACHE_MIB;
/// Maximum number of attended MLA positions supported by the attention
/// kernel shared score buffer.
pub const MAX_GLM5_ATTENDED: usize = 2056;
/// Words between the attention probabilities of two heads.
const PROBS_STRIDE: usize = MAX_GLM5_ATTENDED.next_multiple_of(64);
const GEMV_UNIFORM_WORDS: usize = 24;
const OPS_UNIFORM_WORDS: usize = 32;
const BATCH_UNIFORM_SLOTS: usize = 2048;
const UNIFORM_ARENA_BYTES: u64 = 32 * 1024 * 1024;
const CHUNK_TARGET_BYTES: u64 = 256 * 1024 * 1024;
const MIN_UNIFORM_STRIDE: u64 = 256;
static NEXT_RUNNER_ID: AtomicU64 = AtomicU64::new(1);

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

fn mib(v: u64) -> u64 {
    v.saturating_mul(1024 * 1024)
}

struct GpuScopeErrors {
    oom: Option<wgpu::Error>,
    validation: Option<wgpu::Error>,
}

fn scope_failure(errors: GpuScopeErrors, context: &str) -> EngineError {
    if let Some(err) = errors.oom {
        return EngineError::Inference(format!(
            "glm5-next gpu: {context}: wgpu out of memory: {err}"
        ));
    }
    if let Some(err) = errors.validation {
        return EngineError::Inference(format!(
            "glm5-next gpu: {context}: wgpu validation error: {err}"
        ));
    }
    EngineError::Inference(format!("glm5-next gpu: {context}: unknown GPU error"))
}

/// RAII validation + out-of-memory error scopes: errors raised while the guard
/// is open are captured instead of hitting wgpu's uncaptured-error handler
/// (which panics). `finish` pops both scopes and returns them; dropping an
/// unfinished guard closes the scopes so they never leak onto the device.
struct DeviceErrorScopes<'a> {
    device: &'a wgpu::Device,
    open: bool,
}

impl<'a> DeviceErrorScopes<'a> {
    fn new(device: &'a wgpu::Device) -> Self {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        Self { device, open: true }
    }

    fn pop(&mut self) -> (Option<wgpu::Error>, Option<wgpu::Error>) {
        if !self.open {
            return (None, None);
        }
        self.open = false;
        let oom = pollster::block_on(self.device.pop_error_scope());
        let validation = pollster::block_on(self.device.pop_error_scope());
        (oom, validation)
    }

    fn check(&mut self) -> Result<(), GpuScopeErrors> {
        let (oom, validation) = self.pop();
        if oom.is_none() && validation.is_none() {
            Ok(())
        } else {
            Err(GpuScopeErrors { oom, validation })
        }
    }

    fn finish(mut self) -> Result<(), GpuScopeErrors> {
        self.check()
    }
}

impl Drop for DeviceErrorScopes<'_> {
    fn drop(&mut self) {
        let _ = self.pop();
    }
}

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

fn storage_rw(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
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

/// `glm5_quant.wgsl` with its expert kernels instantiated per weight type.
fn quant_shader_source() -> String {
    let source = include_str!("../shaders/glm5_quant.wgsl");
    let (common, experts) = source
        .split_once("// ==== KIND kernels ====")
        .expect("glm5_quant.wgsl has a KIND section");
    let mut out = format!("{QUANT_SEGMENTS_WGSL}{common}");
    for kind in ["q8_0", "q3k", "q4k", "q6k", "iq3_xxs", "iq4_xs"] {
        out.push_str(&experts.replace("KIND", kind));
    }
    out
}

const GEMV4_ENTRIES: [&str; 9] = [
    "gemv4_f32_32",
    "gemv4_f32_64",
    "gemv4_f32_128",
    "gemv4_q8_0_32",
    "gemv4_q8_0_64",
    "gemv4_q8_0_128",
    "gemv4_q6k_32",
    "gemv4_q6k_64",
    "gemv4_q6k_128",
];

const QUANT_ENTRIES: [&str; 12] = [
    "experts_gate_up4_q8_0",
    "experts_gate_up4_q3k",
    "experts_gate_up4_q4k",
    "experts_gate_up4_q6k",
    "experts_gate_up4_iq3_xxs",
    "experts_gate_up4_iq4_xs",
    "experts_down4_q8_0",
    "experts_down4_q3k",
    "experts_down4_q4k",
    "experts_down4_q6k",
    "experts_down4_iq3_xxs",
    "experts_down4_iq4_xs",
];

fn row_grid(rows: usize) -> (u32, u32) {
    (rows.min(65535) as u32, rows.div_ceil(65535).max(1) as u32)
}

fn grid_ceil(n: usize, wg: usize) -> u32 {
    n.div_ceil(wg.max(1)) as u32
}

/// Supported raw matrix storage kinds for the GPU kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseKind {
    F32,
    Q8_0,
    Q3K,
    Q4K,
    Q6K,
    Iq3Xxs,
    Iq4Xs,
}

impl DenseKind {
    fn from_ggml(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::F32 => Some(DenseKind::F32),
            GgmlType::Q8_0 => Some(DenseKind::Q8_0),
            GgmlType::Q3_K => Some(DenseKind::Q3K),
            GgmlType::Q4_K => Some(DenseKind::Q4K),
            GgmlType::Q6_K => Some(DenseKind::Q6K),
            GgmlType::IQ3_XXS => Some(DenseKind::Iq3Xxs),
            GgmlType::IQ4_XS => Some(DenseKind::Iq4Xs),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            DenseKind::F32 => "f32",
            DenseKind::Q8_0 => "q8_0",
            DenseKind::Q3K => "q3k",
            DenseKind::Q4K => "q4k",
            DenseKind::Q6K => "q6k",
            DenseKind::Iq3Xxs => "iq3_xxs",
            DenseKind::Iq4Xs => "iq4_xs",
        }
    }

    /// Kernel for the vectors of many tokens.
    fn gemm_entry(self, groups: Groups) -> &'static str {
        let entries = match self {
            DenseKind::F32 => ["gemm_f32", "gemm_large_f32"],
            DenseKind::Q8_0 => ["gemm_q8_0", "gemm_large_q8_0"],
            DenseKind::Q3K => ["gemm_q3k", "gemm_large_q3k"],
            DenseKind::Q4K => ["gemm_q4k", "gemm_large_q4k"],
            DenseKind::Q6K => ["gemm_q6k", "gemm_large_q6k"],
            DenseKind::Iq3Xxs => ["gemm_iq3_xxs", "gemm_large_iq3_xxs"],
            DenseKind::Iq4Xs => ["gemm_iq4_xs", "gemm_large_iq4_xs"],
        };
        entries[groups as usize]
    }

    /// Whether [`Self::gemm_entry`] handles matrices of this shape.
    fn fits_gemm(self, rows: usize, cols: usize) -> bool {
        rows % 4 == 0
            && cols % self.block_size().max(64) == 0
            && self.row_bytes(cols).is_ok_and(|bytes| bytes % 4 == 0)
    }

    fn block_size(self) -> usize {
        match self {
            DenseKind::F32 => 1,
            DenseKind::Q8_0 => 32,
            DenseKind::Q3K
            | DenseKind::Q4K
            | DenseKind::Q6K
            | DenseKind::Iq3Xxs
            | DenseKind::Iq4Xs => 256,
        }
    }

    fn type_size(self) -> usize {
        match self {
            DenseKind::F32 => 4,
            DenseKind::Q8_0 => 34,
            DenseKind::Q3K => 110,
            DenseKind::Q4K => 144,
            DenseKind::Q6K => 210,
            DenseKind::Iq3Xxs => 98,
            DenseKind::Iq4Xs => 136,
        }
    }

    fn row_bytes(self, cols: usize) -> Result<usize, String> {
        let bs = self.block_size();
        if cols == 0 || cols % bs != 0 {
            return Err(format!(
                "{cols} columns is not a multiple of the {} block size {bs}",
                self.label()
            ));
        }
        Ok((cols / bs) * self.type_size())
    }

    fn row_words(self, cols: usize) -> Result<u32, String> {
        let rb = self.row_bytes(cols)?;
        if rb % 4 != 0 {
            return Err(format!(
                "row byte stride {rb} for {} width {cols} is not 4-byte word aligned",
                self.label()
            ));
        }
        Ok((rb / 4) as u32)
    }

    fn gemv_entry(self) -> &'static str {
        match self {
            DenseKind::F32 => "gemv_f32",
            DenseKind::Q8_0 => "gemv_q8_0",
            DenseKind::Q3K => "gemv_q3k",
            DenseKind::Q4K => "gemv_q4k",
            DenseKind::Q6K => "gemv_q6k",
            DenseKind::Iq3Xxs => "gemv_iq3_xxs",
            DenseKind::Iq4Xs => "gemv_iq4_xs",
        }
    }

    /// Four-row dense kernel for a large projection, if this type has one.
    fn gemv4_entry(self, rows: usize) -> Option<&'static str> {
        let width = gemv4_width(rows);
        match self {
            DenseKind::F32 => Some(["gemv4_f32_32", "gemv4_f32_64", "gemv4_f32_128"][width]),
            DenseKind::Q8_0 => Some(["gemv4_q8_0_32", "gemv4_q8_0_64", "gemv4_q8_0_128"][width]),
            DenseKind::Q6K => Some(["gemv4_q6k_32", "gemv4_q6k_64", "gemv4_q6k_128"][width]),
            _ => None,
        }
    }

    fn gate_up4_entry(self) -> Option<&'static str> {
        match self {
            DenseKind::F32 => None,
            DenseKind::Q8_0 => Some("experts_gate_up4_q8_0"),
            DenseKind::Q3K => Some("experts_gate_up4_q3k"),
            DenseKind::Q4K => Some("experts_gate_up4_q4k"),
            DenseKind::Q6K => Some("experts_gate_up4_q6k"),
            DenseKind::Iq3Xxs => Some("experts_gate_up4_iq3_xxs"),
            DenseKind::Iq4Xs => Some("experts_gate_up4_iq4_xs"),
        }
    }

    fn down4_entry(self) -> Option<&'static str> {
        match self {
            DenseKind::F32 => None,
            DenseKind::Q8_0 => Some("experts_down4_q8_0"),
            DenseKind::Q3K => Some("experts_down4_q3k"),
            DenseKind::Q4K => Some("experts_down4_q4k"),
            DenseKind::Q6K => Some("experts_down4_q6k"),
            DenseKind::Iq3Xxs => Some("experts_down4_iq3_xxs"),
            DenseKind::Iq4Xs => Some("experts_down4_iq4_xs"),
        }
    }

    fn head_gemv_entry(self) -> &'static str {
        match self {
            DenseKind::F32 => "head_gemv_f32",
            DenseKind::Q8_0 => "head_gemv_q8_0",
            DenseKind::Q3K => "head_gemv_q3k",
            DenseKind::Q4K => "head_gemv_q4k",
            DenseKind::Q6K => "head_gemv_q6k",
            DenseKind::Iq3Xxs => "head_gemv_iq3_xxs",
            DenseKind::Iq4Xs => "head_gemv_iq4_xs",
        }
    }

    fn gate_up_entry(self) -> &'static str {
        match self {
            DenseKind::F32 => "experts_gate_up_f32",
            DenseKind::Q8_0 => "experts_gate_up_q8_0",
            DenseKind::Q3K => "experts_gate_up_q3k",
            DenseKind::Q4K => "experts_gate_up_q4k",
            DenseKind::Q6K => "experts_gate_up_q6k",
            DenseKind::Iq3Xxs => "experts_gate_up_iq3_xxs",
            DenseKind::Iq4Xs => "experts_gate_up_iq4_xs",
        }
    }

    fn down_entry(self) -> &'static str {
        match self {
            DenseKind::F32 => "experts_down_f32",
            DenseKind::Q8_0 => "experts_down_q8_0",
            DenseKind::Q3K => "experts_down_q3k",
            DenseKind::Q4K => "experts_down_q4k",
            DenseKind::Q6K => "experts_down_q6k",
            DenseKind::Iq3Xxs => "experts_down_iq3_xxs",
            DenseKind::Iq4Xs => "experts_down_iq4_xs",
        }
    }
}

struct DenseW {
    buf: WeightBuffer,
    kind: DenseKind,
    rows: usize,
    cols: usize,
    row_words: u32,
}

fn upload_matrix(
    device: &Arc<wgpu::Device>,
    queue: &wgpu::Queue,
    gguf: &GgufFile,
    name: &str,
    max_binding_bytes: u64,
) -> Result<DenseW, EngineError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let kind = DenseKind::from_ggml(info.ty).ok_or_else(|| {
        EngineError::UnsupportedFeature(format!(
            "glm5-next gpu: matrix tensor '{name}' uses unsupported storage type {:?}; GPU execution supports F32, Q8_0, Q3_K, Q4_K, Q6_K, IQ3_XXS and IQ4_XS",
            info.ty
        ))
    })?;
    if info.dims.len() < 2 {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: matrix tensor '{name}' has {} dimensions",
            info.dims.len()
        )));
    }
    let cols = info.dims[0] as usize;
    let rows = (1..info.dims.len())
        .map(|i| info.dims[i] as usize)
        .try_fold(1usize, |acc, d| acc.checked_mul(d))
        .ok_or_else(|| {
            EngineError::Inference(format!("glm5-next gpu: '{name}' row count overflow"))
        })?;
    let row_bytes = kind
        .row_bytes(cols)
        .map_err(|e| EngineError::Inference(format!("glm5-next gpu: tensor '{name}': {e}")))?;
    let row_words = kind.row_words(cols).map_err(|e| {
        EngineError::UnsupportedFeature(format!("glm5-next gpu: tensor '{name}': {e}"))
    })?;
    let expected = rows.checked_mul(row_bytes).ok_or_else(|| {
        EngineError::Inference(format!("glm5-next gpu: '{name}' byte size overflow"))
    })?;
    let bytes = gguf.tensor_bytes(name)?;
    if bytes.len() != expected {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: tensor '{name}' has {} bytes, expected {expected} ({rows} rows x {row_bytes} bytes)",
            bytes.len()
        )));
    }
    if expected as u64 > max_binding_bytes {
        return Err(EngineError::UnsupportedFeature(format!(
            "glm5-next gpu: dense tensor '{name}' ({expected} bytes) exceeds the adapter buffer/storage-binding limit {max_binding_bytes}"
        )));
    }
    let buf = WeightBuffer::init(device, queue, &format!("loki-glm5-w-{name}"), bytes);
    Ok(DenseW {
        buf,
        kind,
        rows,
        cols,
        row_words,
    })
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

struct AuxBuilder {
    words: Vec<u32>,
}

impl AuxBuilder {
    fn new() -> Self {
        Self { words: Vec::new() }
    }
    fn push_f32(&mut self, values: &[f32]) -> u32 {
        let off = self.words.len() as u32;
        self.words.reserve(values.len());
        for &v in values {
            self.words.push(v.to_bits());
        }
        off
    }
}

#[derive(Clone, Copy)]
struct HcW {
    attn_fn: usize,
    ffn_fn: usize,
    attn_base: u32,
    attn_scale: u32,
    ffn_base: u32,
    ffn_scale: u32,
}

#[derive(Clone)]
struct KdaW {
    q: usize,
    k: usize,
    v: usize,
    out: usize,
    beta: usize,
    f_a: usize,
    f_b: usize,
    g_a: usize,
    g_b: usize,
    conv_taps: u32,
    ssm_a: u32,
    dt_bias: u32,
    ssm_norm: u32,
    conv_off: u32,
    ssm_off: u32,
}

#[derive(Clone)]
struct MlaW {
    q_a: usize,
    q_b: usize,
    kv_a: usize,
    k_b: usize,
    v_b: usize,
    out: usize,
    idx_q_b: usize,
    idx_k: usize,
    idx_proj: usize,
    idx_gate: usize,
    q_a_norm: u32,
    kv_a_norm: u32,
    idx_k_norm_w: u32,
    idx_k_norm_b: u32,
    idx_ape: u32,
    /// Number among the MLA layers.
    cache: usize,
    tail_k_off: u32,
    tail_gate_off: u32,
}

#[derive(Clone)]
enum MixerW {
    Kda(KdaW),
    Mla(MlaW),
}

#[derive(Clone, Copy)]
struct DenseMlpW {
    gate: usize,
    up: usize,
    down: usize,
}

#[derive(Clone)]
struct MoeW {
    router: usize,
    gate_shexp: usize,
    up_shexp: usize,
    down_shexp: usize,
    /// Word offset of the router bias in the aux buffer, and its values.
    router_bias: u32,
    router_bias_values: Vec<f32>,
}

struct LayerW {
    attn_norm_off: u32,
    ffn_norm_off: u32,
    hc: HcW,
    mixer: MixerW,
    dense_mlp: Option<DenseMlpW>,
    moe: Option<MoeW>,
}

#[derive(Clone)]
struct ExpertTensorInfo {
    name: String,
    kind: DenseKind,
    cols: usize,
    rows_per_expert: usize,
    sub_bytes: usize,
    total_bytes: u64,
}

#[derive(Clone)]
struct ExpertMeta {
    gate: ExpertTensorInfo,
    up: ExpertTensorInfo,
    down: ExpertTensorInfo,
    up_off_words: u32,
    down_off_words: u32,
    slot_bytes: usize,
}

fn expert_tensor_info(
    gguf: &GgufFile,
    name: &str,
    experts: usize,
) -> Result<ExpertTensorInfo, EngineError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let kind = DenseKind::from_ggml(info.ty).ok_or_else(|| {
        EngineError::UnsupportedFeature(format!(
            "glm5-next gpu: routed expert tensor '{name}' uses unsupported storage type {:?}",
            info.ty
        ))
    })?;
    if info.dims.len() != 3 {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: routed expert tensor '{name}' has {} dimensions, expected 3",
            info.dims.len()
        )));
    }
    let cols = info.dims[0] as usize;
    let rows_per_expert = info.dims[1] as usize;
    let file_experts = info.dims[2] as usize;
    if file_experts != experts {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: routed expert tensor '{name}' has {file_experts} experts, expected {experts}"
        )));
    }
    let row_bytes = kind
        .row_bytes(cols)
        .map_err(|e| EngineError::Inference(format!("glm5-next gpu: tensor '{name}': {e}")))?;
    let _ = kind.row_words(cols).map_err(|e| {
        EngineError::UnsupportedFeature(format!("glm5-next gpu: tensor '{name}': {e}"))
    })?;
    let sub_bytes = rows_per_expert.checked_mul(row_bytes).ok_or_else(|| {
        EngineError::Inference(format!("glm5-next gpu: '{name}' slice size overflow"))
    })?;
    let total = (sub_bytes as u64)
        .checked_mul(experts as u64)
        .ok_or_else(|| {
            EngineError::Inference(format!("glm5-next gpu: '{name}' total size overflow"))
        })?;
    let bytes = gguf.tensor_bytes(name)?;
    if bytes.len() as u64 != total {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: routed expert tensor '{name}' has {} bytes, expected {total}",
            bytes.len()
        )));
    }
    Ok(ExpertTensorInfo {
        name: name.to_string(),
        kind,
        cols,
        rows_per_expert,
        sub_bytes,
        total_bytes: total,
    })
}

fn expert_meta_for_layer(
    gguf: &GgufFile,
    cfg: &Glm5NextConfig,
    layer: usize,
) -> Result<ExpertMeta, EngineError> {
    let p = format!("blk.{layer}.");
    let experts = cfg.moe.experts;
    let gate = expert_tensor_info(gguf, &format!("{p}ffn_gate_exps.weight"), experts)?;
    let up = expert_tensor_info(gguf, &format!("{p}ffn_up_exps.weight"), experts)?;
    let down = expert_tensor_info(gguf, &format!("{p}ffn_down_exps.weight"), experts)?;
    if gate.kind != up.kind || gate.cols != up.cols || gate.rows_per_expert != up.rows_per_expert {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: layer {layer} routed gate/up expert tensors differ in layout"
        )));
    }
    if gate.cols != cfg.n_embd || gate.rows_per_expert != cfg.moe.ff {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: layer {layer} routed gate/up geometry does not match hidden={} ff={}",
            cfg.n_embd, cfg.moe.ff
        )));
    }
    if down.cols != cfg.moe.ff || down.rows_per_expert != cfg.n_embd {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: layer {layer} routed down geometry does not match ff={} hidden={}",
            cfg.moe.ff, cfg.n_embd
        )));
    }
    let up_off_words = (align4(gate.sub_bytes) / 4) as u32;
    let down_off_words = (align4(gate.sub_bytes) + align4(up.sub_bytes)) / 4;
    let down_off_words = u32::try_from(down_off_words).map_err(|_| {
        EngineError::Inference(format!(
            "glm5-next gpu: layer {layer} expert slot offset overflow"
        ))
    })?;
    let slot_bytes = align4(down_off_words as usize * 4 + down.sub_bytes);
    if slot_bytes == 0 {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: layer {layer} has an empty expert slot"
        )));
    }
    Ok(ExpertMeta {
        gate,
        up,
        down,
        up_off_words,
        down_off_words,
        slot_bytes,
    })
}

/// Lay out one expert in `out` the way the GPU kernels address it.
fn pack_expert_view(
    meta: &ExpertMeta,
    view: ExpertView<'_>,
    out: &mut [u8],
) -> Result<(), EngineError> {
    let up_off = meta.up_off_words as usize * 4;
    let down_off = meta.down_off_words as usize * 4;
    for (offset, bytes) in [(0, view.gate), (up_off, view.up), (down_off, view.down)] {
        out.get_mut(offset..offset + bytes.len())
            .ok_or_else(|| {
                EngineError::Inference(
                    "glm5-next gpu: expert slot is smaller than its packed slices".into(),
                )
            })?
            .copy_from_slice(bytes);
    }
    Ok(())
}

fn pack_expert_slot(
    gguf: &GgufFile,
    meta: &ExpertMeta,
    expert: usize,
    out: &mut [u8],
) -> Result<(), EngineError> {
    let slice = |info: &ExpertTensorInfo| -> Result<&[u8], EngineError> {
        expert
            .checked_mul(info.sub_bytes)
            .and_then(|start| Some(start..start.checked_add(info.sub_bytes)?))
            .and_then(|range| gguf.tensor_bytes(&info.name).ok()?.get(range))
            .ok_or_else(|| {
                EngineError::Inference(format!(
                    "glm5-next gpu: expert {expert} of '{}' is out of range",
                    info.name
                ))
            })
    };
    let view = ExpertView {
        gate: slice(&meta.gate)?,
        up: slice(&meta.up)?,
        down: slice(&meta.down)?,
    };
    pack_expert_view(meta, view, out)
}

type ExpertKey = (usize, usize);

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
    uploads: u64,
    uploaded_bytes: u64,
}

fn expert_cache_chunk_slots(
    total_slots: usize,
    slot_bytes: usize,
    chunk_target_bytes: u64,
) -> Vec<usize> {
    if total_slots == 0 || slot_bytes == 0 {
        return Vec::new();
    }
    let slots_per_chunk = ((chunk_target_bytes / slot_bytes as u64) as usize).max(1);
    let mut out = Vec::new();
    let mut remaining = total_slots;
    while remaining > 0 {
        let here = remaining.min(slots_per_chunk);
        out.push(here);
        remaining -= here;
    }
    out
}

impl ExpertCache {
    fn new(
        device: &wgpu::Device,
        total_slots: usize,
        slot_bytes: usize,
        max_buffer_bytes: u64,
    ) -> Result<Self, EngineError> {
        let slots_per_chunk = ((CHUNK_TARGET_BYTES / slot_bytes.max(1) as u64) as usize).max(1);
        let chunk_slots = expert_cache_chunk_slots(total_slots, slot_bytes, CHUNK_TARGET_BYTES);
        let mut chunks = Vec::with_capacity(chunk_slots.len());
        for (i, slots_here) in chunk_slots.into_iter().enumerate() {
            let chunk_bytes = (slots_here as u64)
                .checked_mul(slot_bytes as u64)
                .ok_or_else(|| {
                    EngineError::Inference("glm5-next gpu: expert cache size overflow".into())
                })?;
            if chunk_bytes == 0 || chunk_bytes > max_buffer_bytes {
                return Err(EngineError::UnsupportedFeature(format!(
                    "glm5-next gpu: expert cache chunk {i} needs {chunk_bytes} bytes, exceeding the adapter buffer limit {max_buffer_bytes}; lower --moe-expert-cache-mib or --vram-budget-mib"
                )));
            }
            chunks.push(storage_rw(
                device,
                &format!("loki-glm5-expert-cache-{i}"),
                chunk_bytes,
            ));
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
            uploads: 0,
            uploaded_bytes: 0,
        })
    }

    fn total_slots(&self) -> usize {
        self.keys.len()
    }

    fn slot_location(&self, slot: usize) -> (usize, u64) {
        let chunk = slot / self.slots_per_chunk;
        let local = slot % self.slots_per_chunk;
        (chunk, (local * self.slot_bytes) as u64)
    }

    fn allocated_bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.size()).sum()
    }

    /// Slot of a cached expert; counts the hit or miss.
    fn touch(&mut self, key: ExpertKey) -> Option<usize> {
        self.tick += 1;
        let slot = self.map.get(&key).copied();
        match slot {
            Some(slot) => {
                self.stamps[slot] = self.tick;
                self.hits += 1;
            }
            None => self.misses += 1,
        }
        slot
    }

    fn free_slots(&self) -> usize {
        self.keys.len() - self.map.len()
    }

    fn evict(&mut self, key: ExpertKey) {
        if let Some(slot) = self.map.remove(&key) {
            self.keys[slot] = None;
            self.stamps[slot] = 0;
        }
    }

    /// Slot for `key`, displacing the least recently used expert on a miss.
    fn acquire(&mut self, layer: usize, expert: usize) -> (usize, bool) {
        let key = (layer, expert);
        if let Some(slot) = self.touch(key) {
            return (slot, true);
        }
        (self.insert(key), false)
    }

    /// Assign a slot to an expert that is not cached.
    fn insert(&mut self, key: ExpertKey) -> usize {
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
        self.stamps[slot] = self.tick;
        slot
    }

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

/// Optional GPU expert cache tuning options for tests/diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glm5NextGpuOptions {
    pub vram_budget_mib: Option<u64>,
    pub expert_cache_mib: Option<u64>,
    pub host_expert_cache_mib: Option<u64>,
    pub prefetch: bool,
    /// Low-memory profile: caps the automatic host cache at 1 GiB and the
    /// default VRAM budget at 8 GiB.
    pub low_memory: bool,
}

impl Default for Glm5NextGpuOptions {
    fn default() -> Self {
        Self {
            vram_budget_mib: None,
            expert_cache_mib: None,
            host_expert_cache_mib: None,
            prefetch: true,
            low_memory: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Glm5NextExpertCacheStats {
    pub vram_hits: u64,
    pub vram_misses: u64,
    pub uploads: u64,
    pub host_hits: u64,
    pub host_misses: u64,
    pub host_prefetches: u64,
    pub host_resident: u32,
}

#[derive(Clone, Copy)]
struct StateLayerOffsets {
    kda_conv: u32,
    kda_ssm: u32,
    mla_tail_k: u32,
    mla_tail_gate: u32,
}

struct StateLayout {
    layers: Vec<StateLayerOffsets>,
    total_words: u64,
}

/// Layout of the state whose size does not depend on the context capacity.
fn state_layout(cfg: &Glm5NextConfig, gpu_layers: usize) -> Result<StateLayout, EngineError> {
    let mut layers = Vec::with_capacity(gpu_layers);
    let mut cur: u64 = 0;
    for layer in 0..gpu_layers {
        match cfg.layer_types.get(layer) {
            Some(MixerKind::Mla) => {
                let tail = cfg
                    .indexer
                    .kpool
                    .checked_mul(cfg.indexer.dim)
                    .ok_or_else(|| {
                        EngineError::Inference("glm5-next gpu: state size overflow".into())
                    })?;
                let tail_k = to_u32_words(cur, "MLA indexer tail keys")?;
                cur += tail as u64;
                let tail_gate = to_u32_words(cur, "MLA indexer tail gates")?;
                cur += tail as u64;
                layers.push(StateLayerOffsets {
                    kda_conv: 0,
                    kda_ssm: 0,
                    mla_tail_k: tail_k,
                    mla_tail_gate: tail_gate,
                });
            }
            _ => {
                let conv = 3usize
                    .checked_mul(cfg.kda.qkv_dim)
                    .and_then(|v| v.checked_mul(3))
                    .ok_or_else(|| {
                        EngineError::Inference("glm5-next gpu: state size overflow".into())
                    })?;
                let ssm = cfg
                    .kda
                    .heads
                    .checked_mul(cfg.kda.head_dim)
                    .and_then(|v| v.checked_mul(cfg.kda.head_dim))
                    .ok_or_else(|| {
                        EngineError::Inference("glm5-next gpu: state size overflow".into())
                    })?;
                let conv_off = to_u32_words(cur, "KDA conv state")?;
                cur += conv as u64;
                let ssm_off = to_u32_words(cur, "KDA delta state")?;
                cur += ssm as u64;
                layers.push(StateLayerOffsets {
                    kda_conv: conv_off,
                    kda_ssm: ssm_off,
                    mla_tail_k: 0,
                    mla_tail_gate: 0,
                });
            }
        }
    }
    Ok(StateLayout {
        layers,
        total_words: cur,
    })
}

impl StateLayout {
    /// Words of the state of `layer`.
    fn range(&self, cfg: &Glm5NextConfig, layer: usize) -> (u64, u64) {
        let start = |layer: usize| {
            self.layers.get(layer).map(|at| match cfg.is_mla(layer) {
                true => u64::from(at.mla_tail_k),
                false => u64::from(at.kda_conv),
            })
        };
        let end = start(layer + 1).unwrap_or(self.total_words);
        (start(layer).unwrap_or(end), end)
    }
}

/// Bytes of the buffers that grow with the context.
#[derive(Clone, Copy, Debug)]
struct PositionBytes {
    /// MLA layers on the GPU.
    layers: usize,
    /// Half-float latents of one layer.
    latent: u64,
    /// Half-float pooled index keys of one layer.
    idx_keys: u64,
    /// Index scores, shared by the layers.
    scores: u64,
}

impl PositionBytes {
    fn new(cfg: &Glm5NextConfig, capacity: usize, gpu_layers: usize) -> Self {
        let groups = index_groups(cfg, capacity) as u64;
        let layers = (0..gpu_layers).filter(|&layer| cfg.is_mla(layer)).count();
        Self {
            layers,
            latent: (capacity as u64).saturating_mul(cfg.mla.kv_lora as u64 * 2),
            idx_keys: groups.saturating_mul(cfg.indexer.dim as u64 * 2),
            scores: groups.saturating_mul(if layers > 0 { 4 } else { 0 }),
        }
    }

    fn total(&self) -> u64 {
        self.latent
            .saturating_add(self.idx_keys)
            .saturating_mul(self.layers as u64)
            .saturating_add(self.scores)
    }

    fn largest(&self) -> u64 {
        self.latent.max(self.idx_keys).max(self.scores)
    }
}

fn index_groups(cfg: &Glm5NextConfig, capacity: usize) -> usize {
    capacity.div_ceil(cfg.indexer.kpool.max(1))
}

/// Attention cache of one MLA layer.
struct MlaCache {
    latent: wgpu::Buffer,
    idx_keys: wgpu::Buffer,
}

/// The buffers whose size depends on the context capacity.
struct PositionBuffers {
    layers: Vec<MlaCache>,
    scores: wgpu::Buffer,
    /// Attended rows of a cache in host memory, see `gather_rows`.
    gathered: Option<wgpu::Buffer>,
}

impl PositionBuffers {
    fn in_vram(device: &wgpu::Device, bytes: &PositionBytes) -> Self {
        Self {
            layers: (0..bytes.layers)
                .map(|_| MlaCache {
                    latent: storage_rw(device, "loki-glm5-latent", bytes.latent),
                    idx_keys: storage_rw(device, "loki-glm5-index-keys", bytes.idx_keys),
                })
                .collect(),
            scores: storage_rw(device, "loki-glm5-index-scores", bytes.scores),
            gathered: None,
        }
    }

    /// Resize to `bytes`, keeping the first `rows` positions. A failure half way
    /// leaves a valid cache of the old capacity when growing.
    fn resize(
        &mut self,
        resize: &Resize<'_>,
        cfg: &Glm5NextConfig,
        bytes: &PositionBytes,
        rows: usize,
        placement: Placement,
    ) -> Result<(), EngineError> {
        let near = Placement::Vram;
        self.gathered = match placement {
            Placement::Vram => None,
            Placement::Host => Some(resize.allocate(
                "loki-glm5-gathered",
                (MAX_GLM5_ATTENDED * cfg.mla.kv_lora * 2) as u64,
                near,
            )?),
        };
        let scores = resize.allocate("loki-glm5-index-scores", bytes.scores, near)?;
        let kept = (rows * cfg.mla.kv_lora * 2) as u64;
        let kept_keys = (index_groups(cfg, rows) * cfg.indexer.dim * 2) as u64;
        for layer in &mut self.layers {
            let label = "loki-glm5-latent";
            resize.replace(&mut layer.latent, label, bytes.latent, kept, placement)?;
            // Every token reads the index keys of all groups: worth some VRAM.
            let (keys, label) = (&mut layer.idx_keys, "loki-glm5-index-keys");
            if resize
                .replace(keys, label, bytes.idx_keys, kept_keys, near)
                .is_err()
            {
                resize.replace(keys, label, bytes.idx_keys, kept_keys, placement)?;
            }
            resize.release_replaced();
        }
        self.scores = scores;
        Ok(())
    }
}

fn to_u32_words(v: u64, what: &str) -> Result<u32, EngineError> {
    if v > u32::MAX as u64 {
        return Err(EngineError::UnsupportedFeature(format!(
            "glm5-next gpu: {what} offset {v} exceeds u32 word offsets; reduce --ctx-size"
        )));
    }
    Ok(v as u32)
}

/// A field of the scratch arena in words, for one token.
#[derive(Clone, Copy)]
struct ScratchField {
    at: u32,
    words: u32,
}

#[derive(Clone, Copy)]
struct ScratchOffsets {
    stack: u32,
    xnorm: u32,
    hc_proj: u32,
    hc_pre: u32,
    hc_post: u32,
    hc_comb: u32,
    hc_collapsed: u32,
    normed: u32,
    attn_out: u32,
    ffn_out: u32,
    kda_qkv: u32,
    kda_conv: u32,
    kda_qn: u32,
    kda_kn: u32,
    kda_fa: u32,
    kda_f: u32,
    kda_decay: u32,
    kda_beta: u32,
    kda_core: u32,
    kda_ga: u32,
    kda_gate: u32,
    kda_normed: u32,
    mla_qa: u32,
    mla_qresid: u32,
    mla_q: u32,
    mla_kva: u32,
    mla_latent: u32,
    mla_kraw: u32,
    mla_knorm: u32,
    mla_gates: u32,
    mla_idxq: u32,
    mla_idxw: u32,
    mla_positions: u32,
    mla_qabs: u32,
    mla_agg: u32,
    mla_probs: u32,
    mla_attnout: u32,
    gate_ff: u32,
    up_ff: u32,
    h_ff: u32,
    shared_out: u32,
    router_logits: u32,
    top_idx: u32,
    top_w: u32,
    exp_h: u32,
    exp_down: u32,
    logits: u32,
    total_words: u32,
}

/// The scratch arena of one token and its fields, by offset. An arena for more
/// tokens has the same fields, each holding all tokens in a row.
/// Whether the shapes suit the kernels of `glm5_attn.wgsl`.
fn attends_by_products(cfg: &Glm5NextConfig) -> bool {
    cfg.mla.heads % 16 == 0 && cfg.mla.kv_lora % 64 == 0
}

fn build_scratch(cfg: &Glm5NextConfig) -> Result<(ScratchOffsets, Vec<ScratchField>), EngineError> {
    let hidden = cfg.n_embd;
    let width = cfg.hc_width();
    let qkv = cfg.kda.qkv_dim;
    let hd = cfg.kda.head_dim;
    let q_lora = cfg.mla.q_lora;
    let kv_lora = cfg.mla.kv_lora;
    let nope = cfg.mla.nope_dim;
    let vdim = cfg.mla.v_head_dim;
    let idx_dim = cfg.indexer.dim;
    let idx_heads = cfg.indexer.heads;
    let top_k = cfg.moe.used.max(1);
    let ff = cfg.dense_ff.max(cfg.moe.shared_ff);
    let mut cur: u64 = 0;
    let mut fields = Vec::new();
    macro_rules! alloc {
        ($n:expr) => {{
            let off = to_u32_words(cur, "scratch arena")?;
            // Offsets are vec4 aligned for the four-row kernels.
            cur = cur
                .checked_add(($n as u64).next_multiple_of(4))
                .ok_or_else(|| {
                    EngineError::Inference("glm5-next gpu: scratch size overflow".into())
                })?;
            if cur > u32::MAX as u64 {
                return Err(EngineError::UnsupportedFeature(
                    "glm5-next gpu: activation scratch arena exceeds u32 word offsets".into(),
                ));
            }
            fields.push(ScratchField {
                at: off,
                words: cur as u32 - off,
            });
            off
        }};
    }
    let offsets = ScratchOffsets {
        stack: alloc!(width),
        xnorm: alloc!(width),
        hc_proj: alloc!(32),
        hc_pre: alloc!(4),
        hc_post: alloc!(4),
        hc_comb: alloc!(16),
        hc_collapsed: alloc!(hidden),
        normed: alloc!(hidden),
        attn_out: alloc!(hidden),
        ffn_out: alloc!(hidden),
        kda_qkv: alloc!(3 * qkv),
        kda_conv: alloc!(3 * qkv),
        kda_qn: alloc!(qkv),
        kda_kn: alloc!(qkv),
        kda_fa: alloc!(hd),
        kda_f: alloc!(qkv),
        kda_decay: alloc!(qkv),
        kda_beta: alloc!(cfg.kda.heads),
        kda_core: alloc!(qkv),
        kda_ga: alloc!(hd),
        kda_gate: alloc!(qkv),
        kda_normed: alloc!(qkv),
        mla_qa: alloc!(q_lora),
        mla_qresid: alloc!(q_lora),
        mla_q: alloc!(cfg.mla.heads * nope),
        mla_kva: alloc!(kv_lora),
        mla_latent: alloc!(kv_lora),
        mla_kraw: alloc!(idx_dim),
        mla_knorm: alloc!(idx_dim),
        mla_gates: alloc!(idx_dim),
        mla_idxq: alloc!(idx_heads * idx_dim),
        mla_idxw: alloc!(idx_heads),
        mla_positions: alloc!(MAX_GLM5_ATTENDED),
        mla_qabs: alloc!(cfg.mla.heads * kv_lora),
        mla_agg: alloc!(cfg.mla.heads * kv_lora),
        mla_probs: alloc!(if attends_by_products(cfg) {
            cfg.mla.heads * PROBS_STRIDE
        } else {
            4
        }),
        mla_attnout: alloc!(cfg.mla.heads * vdim),
        gate_ff: alloc!(ff),
        up_ff: alloc!(ff),
        h_ff: alloc!(ff),
        shared_out: alloc!(hidden),
        router_logits: alloc!(cfg.moe.experts),
        top_idx: alloc!(top_k + 8),
        top_w: alloc!(top_k),
        exp_h: alloc!(top_k * cfg.moe.ff),
        exp_down: alloc!(top_k * hidden),
        logits: alloc!(cfg.n_vocab),
        total_words: u32::try_from(cur).map_err(|_| {
            EngineError::UnsupportedFeature(
                "glm5-next gpu: activation scratch arena exceeds u32 word offsets".into(),
            )
        })?,
    };
    Ok((offsets, fields))
}

fn scratch_total_words(cfg: &Glm5NextConfig) -> Result<u64, EngineError> {
    Ok(build_scratch(cfg)?.0.total_words as u64)
}

/// Uniform parameter helper for `glm5_ops.wgsl`, with a bit for every offset
/// that names a field of the scratch arena.
#[derive(Clone, Copy)]
struct OpParams([u32; OPS_UNIFORM_WORDS], u8);

impl OpParams {
    fn new() -> Self {
        Self([0; OPS_UNIFORM_WORDS], 0)
    }
    fn set(mut self, idx: usize, v: u32) -> Self {
        self.0[idx] = v;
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
    /// An offset that all tokens share.
    fn off(self, idx: usize, v: u32) -> Self {
        self.set(4 + idx, v)
    }
    /// An offset in the scratch arena, where every token has its own words.
    fn at(mut self, idx: usize, v: u32) -> Self {
        self.1 |= 1 << idx;
        self.off(idx, v)
    }
    /// The distance from one token to the next at offset `idx`.
    fn step(self, idx: usize, v: usize) -> Self {
        self.set(24 + idx, v as u32)
    }
    fn n_step(self, v: usize) -> Self {
        self.set(17, v as u32)
    }
    /// Position of the first token and positions per group.
    fn positions(self, pos: usize, group: usize) -> Self {
        self.set(18, pos as u32).set(19, group as u32)
    }
    fn tokens(self, first: u32, count: u32) -> Self {
        self.set(15, first).set(16, count)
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
    fn f0(self, v: f32) -> Self {
        self.set(20, v.to_bits())
    }
    fn f1(self, v: f32) -> Self {
        self.set(21, v.to_bits())
    }
}

/// Uniform parameter helper for `glm5_gemv.wgsl` (24 u32 words).
#[derive(Clone, Copy)]
struct GemvParams([u32; GEMV_UNIFORM_WORDS]);

impl GemvParams {
    fn new(rows: usize, cols: usize, w_word_off: u32, x_off: u32, y_off: u32) -> Self {
        let mut p = Self([0; GEMV_UNIFORM_WORDS]);
        p.0[0] = rows as u32;
        p.0[1] = cols as u32;
        p.0[2] = w_word_off;
        p.0[3] = x_off;
        p.0[4] = y_off;
        p
    }
    fn set(mut self, idx: usize, v: u32) -> Self {
        self.0[idx] = v;
        self
    }
    fn clamp(self, v: f32) -> Self {
        self.set(5, v.to_bits())
    }
    fn w2_off(self, v: u32) -> Self {
        self.set(6, v)
    }
    fn rank_words(self, v: u32) -> Self {
        self.set(7, v)
    }
    fn x_rank_stride(self, v: u32) -> Self {
        self.set(8, v)
    }
    fn y_rank_stride(self, v: u32) -> Self {
        self.set(9, v)
    }
    fn head_words(self, v: u32) -> Self {
        self.set(10, v)
    }
    /// Distances between the inputs and results of the tokens, for the kernels
    /// of `glm5_gemv.wgsl`.
    fn steps(self, first: u32, x_step: u32, y_step: u32) -> Self {
        self.set(11, x_step).set(12, y_step).set(13, first)
    }
    /// The same for `quant_gemv4.wgsl`.
    fn steps4(self, first: u32, x_step: u32, y_step: u32) -> Self {
        self.set(5, x_step).set(6, y_step).set(7, first)
    }
}

/// Smaller matrices and batches do not fill the GPU with workgroups that take 64
/// rows and 16 tokens each.
const GEMM_MIN_ROWS: usize = 256;
const GEMM_MIN_TOKENS: u32 = 8;

/// The binding layout of this backend for the kernels of `gpu_gemm.rs`.
const GEMM_BINDINGS: &str = "
@group(0) @binding(1) var<storage, read_write> B0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> TABLES: array<u32>;
";

struct DispatchRec {
    entry: &'static str,
    bg: Arc<wgpu::BindGroup>,
    /// Byte offset inside the batch's uniform region (made absolute at submit).
    offset: u32,
    grid: (u32, u32, u32),
}

struct Batch<'a> {
    shared: &'a Glm5NextGpuShared,
    scratch: &'a wgpu::Buffer,
    gpu_id: u64,
    uniform: Vec<u8>,
    records: Vec<DispatchRec>,
    encoder: wgpu::CommandEncoder,
    /// Copies after the compute pass.
    copies: Vec<BufferCopy<'a>>,
    error: Option<String>,
    /// Tokens that `scratch` has room for.
    room: u32,
    /// Tokens of the dispatches: the first and their number.
    first: u32,
    len: u32,
}

/// Bytes to copy from one buffer and offset to another.
struct BufferCopy<'a> {
    from: (&'a wgpu::Buffer, u64),
    to: (&'a wgpu::Buffer, u64),
    size: u64,
}

impl<'a> Batch<'a> {
    fn new(shared: &'a Glm5NextGpuShared, gpu_id: u64, scratch: &'a wgpu::Buffer) -> Self {
        Self::many(shared, gpu_id, scratch, 1, 1)
    }

    /// A batch for the first `len` tokens of a scratch arena for `room` tokens.
    fn many(
        shared: &'a Glm5NextGpuShared,
        gpu_id: u64,
        scratch: &'a wgpu::Buffer,
        room: usize,
        len: usize,
    ) -> Self {
        Self {
            room: room as u32,
            first: 0,
            len: len as u32,
            copies: Vec::new(),
            shared,
            scratch,
            gpu_id,
            uniform: Vec::new(),
            records: Vec::new(),
            encoder: shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-glm5-gpu"),
                }),
            error: None,
        }
    }

    /// Where the first token has the scratch word `offset` of a single token, and
    /// how far the tokens are apart.
    fn place(&self, offset: u32) -> (u32, u32) {
        let fields = &self.shared.scratch_fields;
        let field = fields[fields.partition_point(|field| field.at <= offset) - 1];
        (field.at * self.room + (offset - field.at), field.words)
    }

    /// Have the next dispatches handle `len` tokens from `first` on.
    fn select(&mut self, first: usize, len: usize) {
        self.first = first as u32;
        self.len = len as u32;
    }

    /// Encode a buffer-to-buffer copy that runs before the compute pass at
    /// submit time (used for VRAM-cache expert hits/mirrors).
    fn copy_before(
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

    fn dispatch(
        &mut self,
        entry: &'static str,
        uniform: &[u32],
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
                "glm5-next gpu: batch dispatch budget exceeded at '{entry}' ({} dispatches; max {BATCH_UNIFORM_SLOTS})",
                self.records.len()
            ));
            return;
        }
        self.uniform
            .extend_from_slice(bytemuck::cast_slice(uniform));
        self.uniform.resize(slot + stride, 0);
        let bg = self.shared.bind_group_for(self.gpu_id, buffers);
        self.records.push(DispatchRec {
            entry,
            bg,
            offset: slot as u32,
            grid,
        });
    }

    fn ops(
        &mut self,
        entry: &'static str,
        params: OpParams,
        buffers: [&wgpu::Buffer; 8],
        (x, y): (u32, u32),
    ) {
        let params = self.placed(params);
        self.dispatch(entry, &params.0, buffers, (x, y, self.len));
    }

    /// A kernel that passes state from token to token, which takes them itself.
    fn ops_in_order(
        &mut self,
        entry: &'static str,
        params: OpParams,
        buffers: [&wgpu::Buffer; 8],
        (x, y): (u32, u32),
    ) {
        let params = self.placed(params);
        self.dispatch(entry, &params.0, buffers, (x, y, 1));
    }

    fn placed(&self, params: OpParams) -> OpParams {
        let scratch = (0..8).filter(|idx| params.1 >> idx & 1 == 1);
        let placed = scratch.fold(params, |placed, idx| {
            let (at, step) = self.place(params.0[4 + idx]);
            placed.off(idx, at).step(idx, step as usize)
        });
        placed.tokens(self.first, self.len)
    }

    fn gemv(
        &mut self,
        kind: DenseKind,
        weight: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        w_word_off: u32,
        x_off: u32,
        y_off: u32,
    ) {
        if rows >= GEMM_MIN_ROWS
            && self.gemm(kind, weight, (rows, cols), w_word_off, 0, (x_off, y_off), 1)
        {
            return;
        }
        let (x_off, x_step) = self.place(x_off);
        let (y_off, y_step) = self.place(y_off);
        let p = GemvParams::new(rows, cols, w_word_off, x_off, y_off);
        let d = &self.shared.dummy;
        let tables = &self.shared.tables;
        let four_rows = kind
            .gemv4_entry(rows)
            .filter(|_| fits_gemv4(rows, cols, [x_off, y_off]));
        let (entry, p, grid) = match four_rows {
            Some(entry) => {
                let (x, y) = row_grid(rows / 4);
                (
                    entry,
                    p.steps4(self.first, x_step, y_step),
                    (x, y, self.len),
                )
            }
            None => {
                let (x, y) = row_grid(rows);
                let p = p.steps(self.first, x_step, y_step);
                (kind.gemv_entry(), p, (x, y, self.len))
            }
        };
        self.dispatch(
            entry,
            &p.0,
            [weight, self.scratch, self.scratch, tables, d, d, d, d],
            grid,
        );
    }

    /// The products of `heads` matrices, which are `head_words` apart, with the
    /// vectors of all tokens, unless that needs too few tokens or another shape.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &mut self,
        kind: DenseKind,
        weight: &wgpu::Buffer,
        (rows, cols): (usize, usize),
        weights: u32,
        head_words: u32,
        (x, y): (u32, u32),
        heads: usize,
    ) -> bool {
        let (x, x_step) = self.place(x);
        let (y, y_step) = self.place(y);
        let aligned = [x, y, x_step, y_step].iter().all(|word| word % 4 == 0);
        if self.first != 0 || self.len < GEMM_MIN_TOKENS || !aligned || !kind.fits_gemm(rows, cols)
        {
            return false;
        }
        let p = DenseParams {
            rows: rows as u32,
            cols: cols as u32,
            weights,
            x,
            y,
            x_step,
            y_step,
            tokens: self.len,
            head_words,
            padding: [0; 3],
        };
        let (s, d) = (self.scratch, &self.shared.dummy);
        let tables = &self.shared.gemm_tables;
        let groups = Groups::of(rows * heads, self.len as usize);
        self.dispatch(
            kind.gemm_entry(groups),
            bytemuck::cast_slice(&[p]),
            [weight, s, s, tables, d, d, d, d],
            groups.grid(self.len as usize, rows, heads),
        );
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn head_gemv(
        &mut self,
        kind: DenseKind,
        weight: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        head_words: u32,
        x_off: u32,
        y_off: u32,
        heads: usize,
    ) {
        let shape = (rows, cols);
        if self.gemm(kind, weight, shape, 0, head_words, (x_off, y_off), heads) {
            return;
        }
        let (x_off, x_step) = self.place(x_off);
        let (y_off, y_step) = self.place(y_off);
        let p = GemvParams::new(rows, cols, 0, x_off, y_off)
            .head_words(head_words)
            .steps(self.first, x_step, y_step);
        let d = &self.shared.dummy;
        let tables = &self.shared.tables;
        self.dispatch(
            kind.head_gemv_entry(),
            &p.0,
            [weight, self.scratch, self.scratch, tables, d, d, d, d],
            (rows as u32, heads as u32, self.len),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn experts_gate_up(
        &mut self,
        kind: DenseKind,
        active: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        gate_off_words: u32,
        up_off_words: u32,
        slot_words: u32,
        clamp: f32,
        top_k: usize,
        x_off: u32,
        y_off: u32,
    ) {
        let p = GemvParams::new(rows, cols, gate_off_words, x_off, y_off)
            .clamp(clamp)
            .w2_off(up_off_words)
            .rank_words(slot_words)
            .y_rank_stride(rows as u32);
        let d = &self.shared.dummy;
        let tables = &self.shared.tables;
        let (entry, groups) = match kind.gate_up4_entry() {
            Some(entry) if fits_gemv4(rows, cols, [x_off, y_off]) => (entry, rows / 4),
            _ => (kind.gate_up_entry(), rows),
        };
        self.dispatch(
            entry,
            &p.0,
            [active, self.scratch, self.scratch, tables, d, d, d, d],
            (groups as u32, top_k as u32, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn experts_down(
        &mut self,
        kind: DenseKind,
        active: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        down_off_words: u32,
        slot_words: u32,
        top_k: usize,
        x_off: u32,
        y_off: u32,
        x_rank_stride: u32,
    ) {
        let p = GemvParams::new(rows, cols, down_off_words, x_off, y_off)
            .rank_words(slot_words)
            .x_rank_stride(x_rank_stride)
            .y_rank_stride(rows as u32);
        let d = &self.shared.dummy;
        let tables = &self.shared.tables;
        let (entry, groups) = match kind.down4_entry() {
            Some(entry) if fits_gemv4(rows, cols, [x_off, y_off]) => (entry, rows / 4),
            _ => (kind.down_entry(), rows),
        };
        self.dispatch(
            entry,
            &p.0,
            [active, self.scratch, self.scratch, tables, d, d, d, d],
            (groups as u32, top_k as u32, 1),
        );
    }

    /// Start the residual streams of the selected token, with the row of an image
    /// for its embedding if there is one.
    fn embed(&mut self, image: Option<&[f32]>, token: u32, so: ScratchOffsets) {
        let sh = self.shared;
        let hidden = sh.cfg.n_embd;
        if let Some(row) = image {
            // Nothing of this token is submitted yet, so the write comes first.
            let (at, step) = self.place(so.stack);
            let at = (at + self.first * step) as u64 * 4;
            let stack = row.repeat(HC_COUNT);
            sh.queue
                .write_buffer(self.scratch, at, bytemuck::cast_slice(&stack));
            return;
        }
        let emb = &sh.dense[sh.embed];
        let entry = match emb.kind {
            DenseKind::Q8_0 => "embed_q8_0",
            _ => "embed_f32",
        };
        let p = OpParams::new()
            .n(hidden)
            .a(token)
            .groups(HC_COUNT)
            .off(0, 0)
            .at(1, so.stack);
        let d = &sh.dummy;
        self.ops(
            entry,
            p,
            [&emb.buf, self.scratch, d, d, d, d, d, d],
            (grid_ceil(hidden, 256), 1),
        );
    }

    /// The part of a layer up to the output of its feed-forward network or, in a
    /// MoE layer, up to the router and the shared expert.
    fn layer(
        &mut self,
        layer: usize,
        state: &wgpu::Buffer,
        positions: &PositionBuffers,
        pos: usize,
        so: ScratchOffsets,
    ) -> Result<(), EngineError> {
        let sh = self.shared;
        let lw = &sh.layers[layer];
        let hc = &lw.hc;
        self.hc_read(
            so,
            hc.attn_fn,
            hc.attn_base,
            hc.attn_scale,
            lw.attn_norm_off,
            so.normed,
        );
        match &lw.mixer {
            MixerW::Kda(kda) => self.kda_mixer(kda, state, so),
            MixerW::Mla(mla) => self.mla_mixer(mla, state, positions, pos, so)?,
        }
        self.hc_combine(so, so.attn_out);
        self.hc_read(
            so,
            hc.ffn_fn,
            hc.ffn_base,
            hc.ffn_scale,
            lw.ffn_norm_off,
            so.normed,
        );
        if let Some(mlp) = &lw.dense_mlp {
            self.dense_mlp(layer, mlp, so);
            self.hc_combine(so, so.ffn_out);
        } else {
            let moe = lw.moe.as_ref().ok_or_else(|| {
                EngineError::Inference(format!("missing MoE weights for layer {layer}"))
            })?;
            self.moe_shared_and_router(layer, moe, so);
        }
        Ok(())
    }

    /// The logits of the token whose residual streams are finished.
    fn output(&mut self, so: ScratchOffsets) -> Result<(), EngineError> {
        let sh = self.shared;
        let (s, d) = (self.scratch, &sh.dummy);
        let hidden = sh.cfg.n_embd;
        let p = OpParams::new()
            .n(hidden)
            .at(0, so.stack)
            .at(1, so.hc_collapsed);
        self.ops(
            "stream_mean",
            p,
            [s, s, d, d, d, d, d, d],
            (grid_ceil(hidden, 256), 1),
        );
        let out_norm = sh.output_norm_off.ok_or_else(|| {
            EngineError::Inference("missing output_norm weights on the full GPU runner".into())
        })?;
        let p = OpParams::new()
            .n(hidden)
            .groups(1)
            .at(0, so.hc_collapsed)
            .off(1, out_norm)
            .at(2, so.normed)
            .f0(sh.cfg.rms_eps);
        self.ops("rmsnorm", p, [s, &sh.aux, s, d, d, d, d, d], (1, 1));
        let head = sh
            .head
            .ok_or_else(|| EngineError::Inference("missing output head on GPU runner".into()))?;
        let w = &sh.dense[head];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.logits);
        Ok(())
    }

    fn hc_read(
        &mut self,
        so: ScratchOffsets,
        fn_idx: usize,
        base_off: u32,
        scale_off: u32,
        norm_off: u32,
        normed_off: u32,
    ) {
        let sh = self.shared;
        let cfg = &sh.cfg;
        let s = self.scratch;
        let aux = &sh.aux;
        let d = &sh.dummy;
        let width = cfg.hc_width();
        let hidden = cfg.n_embd;
        let p = OpParams::new()
            .n(width)
            .at(0, so.stack)
            .at(1, so.xnorm)
            .f0(cfg.rms_eps);
        self.ops("rmsnorm_unweighted", p, [s, s, d, d, d, d, d, d], (1, 1));
        let fw = &sh.dense[fn_idx];
        self.gemv(fw.kind, &fw.buf, fw.rows, fw.cols, 0, so.xnorm, so.hc_proj);
        let p = OpParams::new()
            .a(cfg.hc_iters as u32)
            .at(0, so.hc_proj)
            .off(1, base_off)
            .off(2, scale_off)
            .at(3, so.hc_pre)
            .at(4, so.hc_post)
            .at(5, so.hc_comb)
            .f0(cfg.hc_eps);
        self.ops("hc_plan", p, [s, aux, d, d, d, d, d, d], (1, 1));
        let p = OpParams::new()
            .n(hidden)
            .at(0, so.stack)
            .at(1, so.hc_pre)
            .at(2, so.hc_collapsed);
        self.ops(
            "hc_collapse",
            p,
            [s, s, s, d, d, d, d, d],
            (grid_ceil(hidden, 256), 1),
        );
        let p = OpParams::new()
            .n(hidden)
            .groups(1)
            .at(0, so.hc_collapsed)
            .off(1, norm_off)
            .at(2, normed_off)
            .f0(cfg.rms_eps);
        self.ops("rmsnorm", p, [s, aux, s, d, d, d, d, d], (1, 1));
    }

    fn hc_combine(&mut self, so: ScratchOffsets, block_out_off: u32) {
        let sh = self.shared;
        let cfg = &sh.cfg;
        let s = self.scratch;
        let d = &sh.dummy;
        let hidden = cfg.n_embd;
        let p = OpParams::new()
            .n(hidden)
            .at(0, so.stack)
            .at(1, block_out_off)
            .at(2, so.hc_post)
            .at(3, so.hc_comb);
        self.ops(
            "hc_combine",
            p,
            [s, s, s, s, d, d, d, d],
            (grid_ceil(hidden, 256), 1),
        );
    }

    fn kda_mixer(&mut self, kda: &KdaW, state: &wgpu::Buffer, so: ScratchOffsets) {
        let sh = self.shared;
        let cfg = &sh.cfg;
        let s = self.scratch;
        let aux = &sh.aux;
        let d = &sh.dummy;
        let qkv = cfg.kda.qkv_dim;
        let heads = cfg.kda.heads;
        let hd = cfg.kda.head_dim;
        for (idx, yoff) in [
            (kda.q, so.kda_qkv),
            (kda.k, so.kda_qkv + qkv as u32),
            (kda.v, so.kda_qkv + 2 * qkv as u32),
        ] {
            let w = &sh.dense[idx];
            self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, yoff);
        }
        let channels = 3 * qkv;
        let p = OpParams::new()
            .n(channels)
            .at(0, so.kda_qkv)
            .off(1, kda.conv_taps)
            .off(2, kda.conv_off)
            .at(3, so.kda_conv);
        self.ops_in_order(
            "kda_conv",
            p,
            [s, aux, state, s, d, d, d, d],
            (grid_ceil(channels, 256), 1),
        );
        let p = OpParams::new()
            .n(heads)
            .k(hd)
            .at(0, so.kda_conv)
            .at(1, so.kda_conv + qkv as u32)
            .at(2, so.kda_qn)
            .at(3, so.kda_kn)
            .f0(1e-6)
            .f1(1.0 / (hd as f32).sqrt());
        self.ops("l2norm_qk", p, [s, d, d, d, d, d, d, d], (heads as u32, 1));
        let w = &sh.dense[kda.f_a];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.kda_fa);
        let w = &sh.dense[kda.f_b];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.kda_fa, so.kda_f);
        let p = OpParams::new()
            .n(qkv)
            .k(hd)
            .a(heads as u32)
            .at(0, so.kda_f)
            .off(1, kda.ssm_a)
            .off(2, kda.dt_bias)
            .at(3, so.kda_decay)
            .f0(cfg.gate_lower_bound);
        self.ops(
            "kda_gate_decay",
            p,
            [s, aux, s, d, d, d, d, d],
            (grid_ceil(qkv, 256), 1),
        );
        let w = &sh.dense[kda.beta];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.kda_beta);
        let p = OpParams::new()
            .n(heads)
            .k(hd)
            .at(0, so.kda_qn)
            .at(1, so.kda_kn)
            .at(2, so.kda_conv + 2 * qkv as u32)
            .at(3, so.kda_decay)
            .at(4, so.kda_beta)
            .at(5, so.kda_core)
            .off(6, kda.ssm_off);
        self.ops_in_order(
            "kda_delta",
            p,
            [s, state, d, d, d, d, d, d],
            (heads as u32, 1),
        );
        let w = &sh.dense[kda.g_a];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.kda_ga);
        let w = &sh.dense[kda.g_b];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.kda_ga, so.kda_gate);
        let p = OpParams::new()
            .n(heads)
            .k(hd)
            .at(0, so.kda_core)
            .at(1, so.kda_gate)
            .off(2, kda.ssm_norm)
            .at(3, so.kda_normed)
            .f0(cfg.rms_eps);
        self.ops(
            "kda_gated_norm",
            p,
            [s, s, aux, d, d, d, d, d],
            (heads as u32, 1),
        );
        let w = &sh.dense[kda.out];
        self.gemv(
            w.kind,
            &w.buf,
            w.rows,
            w.cols,
            0,
            so.kda_normed,
            so.attn_out,
        );
    }

    fn mla_mixer(
        &mut self,
        mla: &MlaW,
        state: &wgpu::Buffer,
        positions: &PositionBuffers,
        pos: usize,
        so: ScratchOffsets,
    ) -> Result<(), EngineError> {
        let sh = self.shared;
        let cfg = &sh.cfg;
        let s = self.scratch;
        let aux = &sh.aux;
        let d = &sh.dummy;
        let cache = &positions.layers[mla.cache];
        let heads = cfg.mla.heads;
        let q_lora = cfg.mla.q_lora;
        let kv_lora = cfg.mla.kv_lora;
        let nope = cfg.mla.nope_dim;
        let vdim = cfg.mla.v_head_dim;
        let idx_dim = cfg.indexer.dim;
        let kpool = cfg.indexer.kpool.max(1);
        let w = &sh.dense[mla.q_a];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.mla_qa);
        let p = OpParams::new()
            .n(q_lora)
            .groups(1)
            .at(0, so.mla_qa)
            .off(1, mla.q_a_norm)
            .at(2, so.mla_qresid)
            .f0(cfg.rms_eps);
        self.ops("rmsnorm", p, [s, aux, s, d, d, d, d, d], (1, 1));
        let w = &sh.dense[mla.q_b];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.mla_qresid, so.mla_q);
        let w = &sh.dense[mla.kv_a];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.mla_kva);
        let p = OpParams::new()
            .n(kv_lora)
            .groups(1)
            .at(0, so.mla_kva)
            .off(1, mla.kv_a_norm)
            .at(2, so.mla_latent)
            .f0(cfg.rms_eps);
        self.ops("rmsnorm", p, [s, aux, s, d, d, d, d, d], (1, 1));
        let row = u32::try_from(pos.saturating_mul(kv_lora))
            .map_err(|_| EngineError::Inference("glm5-next gpu: latent offset overflow".into()))?;
        let p = OpParams::new()
            .n(kv_lora)
            .at(0, so.mla_latent)
            .off(1, row)
            .step(1, kv_lora);
        self.ops(
            "store_halves",
            p,
            [s, &cache.latent, d, d, d, d, d, d],
            (grid_ceil(kv_lora, 512), 1),
        );
        let w = &sh.dense[mla.idx_k];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.mla_kraw);
        let p = OpParams::new()
            .n(idx_dim)
            .at(0, so.mla_kraw)
            .off(1, mla.idx_k_norm_w)
            .off(2, mla.idx_k_norm_b)
            .at(3, so.mla_knorm)
            .f0(cfg.layer_norm_eps);
        self.ops("layernorm", p, [s, aux, aux, s, d, d, d, d], (1, 1));
        let w = &sh.dense[mla.idx_gate];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.mla_gates);
        let p = OpParams::new()
            .n(idx_dim)
            .groups(kpool)
            .a((pos % kpool) as u32)
            .c((pos / kpool) as u32)
            .at(0, so.mla_knorm)
            .at(1, so.mla_gates)
            .off(2, mla.tail_k_off)
            .off(3, mla.tail_gate_off)
            .off(5, mla.idx_ape);
        let keys = &cache.idx_keys;
        self.ops_in_order(
            "indexer_update",
            p,
            [s, state, aux, keys, d, d, d, d],
            (1, 1),
        );
        let w = &sh.dense[mla.idx_q_b];
        self.gemv(
            w.kind,
            &w.buf,
            w.rows,
            w.cols,
            0,
            so.mla_qresid,
            so.mla_idxq,
        );
        let w = &sh.dense[mla.idx_proj];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.mla_idxw);
        let kb = &sh.dense[mla.k_b];
        let kb_head_words = cfg
            .mla
            .kv_lora
            .checked_mul(kb.row_words as usize)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                EngineError::Inference("glm5-next gpu: k_b head stride overflow".into())
            })?;
        self.head_gemv(
            kb.kind,
            &kb.buf,
            kv_lora,
            nope,
            kb_head_words,
            so.mla_q,
            so.mla_qabs,
            heads,
        );
        let attend = OpParams::new()
            .k(kv_lora)
            .a(heads as u32)
            .at(0, so.mla_qabs)
            .at(1, so.mla_positions)
            .at(2, so.mla_agg)
            .f0(1.0 / (nope as f32).sqrt());
        let len = self.len as usize;
        let budget = cfg.indexer_group_budget();
        if attends_by_products(cfg) && positions.gathered.is_none() {
            for token in 0..len {
                self.select(token, 1);
                self.select_positions(positions, mla, pos + token, so);
            }
            self.select(0, len);
            self.attend_by_products(&cache.latent, pos, false, so);
        } else if (pos + len) / kpool <= budget && positions.gathered.is_none() {
            // Every token attends to all positions up to its own.
            self.ops(
                "mla_attention",
                attend.n(pos + 1).n_step(1),
                [s, &cache.latent, d, d, d, d, d, d],
                (heads as u32, 1),
            );
        } else {
            for token in 0..len {
                self.select(token, 1);
                self.attend_selected(positions, mla, pos, attend, so);
            }
            self.select(0, len);
        }
        let vb = &sh.dense[mla.v_b];
        let vb_head_words = cfg
            .mla
            .v_head_dim
            .checked_mul(vb.row_words as usize)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                EngineError::Inference("glm5-next gpu: v_b head stride overflow".into())
            })?;
        self.head_gemv(
            vb.kind,
            &vb.buf,
            vdim,
            kv_lora,
            vb_head_words,
            so.mla_agg,
            so.mla_attnout,
            heads,
        );
        let w = &sh.dense[mla.out];
        self.gemv(
            w.kind,
            &w.buf,
            w.rows,
            w.cols,
            0,
            so.mla_attnout,
            so.attn_out,
        );
        Ok(())
    }

    /// The attention of the selected tokens to `latents`, which holds the attended
    /// rows only if they are `gathered`. Token 0 is at position `pos`.
    fn attend_by_products(
        &mut self,
        latents: &wgpu::Buffer,
        pos: usize,
        gathered: bool,
        so: ScratchOffsets,
    ) {
        let cfg = &self.shared.cfg;
        let kpool = cfg.indexer.kpool.max(1);
        let budget = cfg.indexer_group_budget();
        let (heads, kv) = (cfg.mla.heads, cfg.mla.kv_lora);
        let tokens = self.first as usize..(self.first + self.len) as usize;
        let most = tokens
            .map(|token| (pos + token + 1).min(budget * kpool + (pos + token + 1) % kpool))
            .max()
            .unwrap_or(0);
        let p = OpParams::new()
            .n(most)
            .k(kv)
            .groups(budget)
            .a(heads as u32)
            .b(PROBS_STRIDE as u32)
            .c(u32::from(gathered))
            .positions(pos, kpool)
            .at(0, so.mla_qabs)
            .at(1, so.mla_positions)
            .at(2, so.mla_agg)
            .at(3, so.mla_probs)
            .f0(1.0 / (cfg.mla.nope_dim as f32).sqrt());
        let queries = self.len * heads as u32;
        let (s, d) = (self.scratch, &self.shared.dummy);
        for (entry, x, y) in [
            ("attn_scores", queries / 16, most.div_ceil(64)),
            ("attn_softmax", queries, 1),
            ("attn_values", queries / 16, kv / 64),
        ] {
            let buffers = [s, latents, s, d, d, d, d, d];
            self.ops_in_order(entry, p, buffers, (x, y as u32));
        }
    }

    /// Choose the groups of positions with the best scores for the token at `pos`,
    /// if there are more than the budget. The unfinished group is always attended.
    fn select_positions(
        &mut self,
        positions: &PositionBuffers,
        mla: &MlaW,
        pos: usize,
        so: ScratchOffsets,
    ) -> bool {
        let sh = self.shared;
        let cfg = &sh.cfg;
        let s = self.scratch;
        let d = &sh.dummy;
        let cache = &positions.layers[mla.cache];
        let scores = &positions.scores;
        let (idx_dim, idx_heads) = (cfg.indexer.dim, cfg.indexer.heads);
        let kpool = cfg.indexer.kpool.max(1);
        let budget = cfg.indexer_group_budget();
        let complete_groups = (pos + 1) / kpool;
        let tail_after = (pos + 1) % kpool;
        let indirect = complete_groups > budget;
        if indirect {
            let p = OpParams::new()
                .n(complete_groups)
                .k(idx_dim)
                .a(idx_heads as u32)
                .at(0, so.mla_idxq)
                .at(1, so.mla_idxw)
                .f0(1.0 / (idx_dim as f32).sqrt())
                .f1(1.0 / (idx_heads as f32).sqrt());
            self.ops(
                "indexer_scores",
                p,
                [s, &cache.idx_keys, scores, d, d, d, d, d],
                (
                    complete_groups.min(65535) as u32,
                    complete_groups.div_ceil(65535).max(1) as u32,
                ),
            );
            let p = OpParams::new()
                .n(complete_groups)
                .k(budget)
                .a(kpool as u32)
                .b(tail_after as u32)
                .c((complete_groups * kpool) as u32)
                .at(1, so.mla_positions);
            self.ops(
                "indexer_select_attended",
                p,
                [scores, s, d, d, d, d, d, d],
                (1, 1),
            );
        }
        indirect
    }

    /// The attention of one token, with token 0 at position `start`.
    fn attend_selected(
        &mut self,
        positions: &PositionBuffers,
        mla: &MlaW,
        start: usize,
        attend: OpParams,
        so: ScratchOffsets,
    ) {
        let pos = start + self.first as usize;
        let indirect = self.select_positions(positions, mla, pos, so);
        let sh = self.shared;
        let cfg = &sh.cfg;
        let s = self.scratch;
        let d = &sh.dummy;
        let cache = &positions.layers[mla.cache];
        let kpool = cfg.indexer.kpool.max(1);
        let groups = ((pos + 1) / kpool).min(cfg.indexer_group_budget());
        let n_att = groups * kpool + (pos + 1) % kpool;
        let (rows, indirect) = match &positions.gathered {
            Some(rows) => {
                let p = OpParams::new()
                    .n(n_att)
                    .k(cfg.mla.kv_lora / 2)
                    .c(u32::from(indirect))
                    .at(1, so.mla_positions);
                self.ops(
                    "gather_rows",
                    p,
                    [s, &cache.latent, rows, d, d, d, d, d],
                    (n_att as u32, 1),
                );
                if attends_by_products(cfg) {
                    return self.attend_by_products(rows, start, true, so);
                }
                (rows, false)
            }
            None => (&cache.latent, indirect),
        };
        self.ops(
            "mla_attention",
            attend.n(n_att).c(u32::from(indirect)),
            [s, rows, d, d, d, d, d, d],
            (cfg.mla.heads as u32, 1),
        );
    }

    fn dense_mlp(&mut self, layer: usize, mlp: &DenseMlpW, so: ScratchOffsets) {
        let sh = self.shared;
        let cfg = &sh.cfg;
        let s = self.scratch;
        let d = &sh.dummy;
        let ff = cfg.dense_ff;
        let w = &sh.dense[mlp.gate];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.gate_ff);
        let w = &sh.dense[mlp.up];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.up_ff);
        let p = OpParams::new()
            .n(ff)
            .at(0, so.gate_ff)
            .at(1, so.up_ff)
            .at(2, so.h_ff)
            .f0(cfg.clamp_exp[layer]);
        self.ops(
            "clamped_swiglu",
            p,
            [s, s, s, d, d, d, d, d],
            (grid_ceil(ff, 256), 1),
        );
        let w = &sh.dense[mlp.down];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.h_ff, so.ffn_out);
    }

    fn moe_shared_and_router(&mut self, layer: usize, moe: &MoeW, so: ScratchOffsets) {
        let sh = self.shared;
        let cfg = &sh.cfg;
        let s = self.scratch;
        let aux = &sh.aux;
        let d = &sh.dummy;
        let shared_ff = cfg.moe.shared_ff;
        let w = &sh.dense[moe.gate_shexp];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.gate_ff);
        let w = &sh.dense[moe.up_shexp];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.normed, so.up_ff);
        let p = OpParams::new()
            .n(shared_ff)
            .at(0, so.gate_ff)
            .at(1, so.up_ff)
            .at(2, so.h_ff)
            .f0(cfg.clamp_shexp[layer]);
        self.ops(
            "clamped_swiglu",
            p,
            [s, s, s, d, d, d, d, d],
            (grid_ceil(shared_ff, 256), 1),
        );
        let w = &sh.dense[moe.down_shexp];
        self.gemv(w.kind, &w.buf, w.rows, w.cols, 0, so.h_ff, so.shared_out);
        let w = &sh.dense[moe.router];
        self.gemv(
            w.kind,
            &w.buf,
            w.rows,
            w.cols,
            0,
            so.normed,
            so.router_logits,
        );
        // The host tier selects the experts on the CPU.
        if sh.host.is_none() {
            let p = OpParams::new()
                .n(cfg.moe.experts)
                .a(cfg.moe.used.max(1) as u32)
                .at(0, so.router_logits)
                .off(1, moe.router_bias)
                .at(2, so.top_idx)
                .at(3, so.top_w)
                .f0(cfg.moe.scale);
            self.ops("moe_route", p, [s, aux, s, s, d, d, d, d], (1, 1));
        }
    }

    fn submit(&mut self) -> Result<(), EngineError> {
        if let Some(error) = self.error.take() {
            self.records.clear();
            self.uniform.clear();
            self.encoder =
                self.shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-glm5-gpu"),
                    });
            return Err(EngineError::Inference(error));
        }
        // Allocate the uniform region here from the exact number of dispatches
        // in this batch (never at Batch::new), holding the cursor mutex through
        // queue.submit so the cursor cannot wrap and overwrite a region before
        // that region's command buffer has been submitted. The surrounding
        // forward/reset operation holds `device_op_lock` and an error scope, so
        // when the arena is full poll(Wait) drains every prior submission before
        // resetting the cursor.
        let mut arena_cursor = self
            .shared
            .uniform_cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let stride = self.shared.uniform_stride;
        let needed = self.records.len() as u64 * stride;
        let arena_size = self.shared.uniform_arena.size();
        let mut base = 0u64;
        let result: Result<(), EngineError> = (|| {
            if !self.records.is_empty() {
                if needed > arena_size || needed == 0 {
                    return Err(EngineError::Inference(format!(
                        "glm5-next gpu: batch uniform region {needed} bytes exceeds the {arena_size}-byte uniform arena"
                    )));
                }
                if *arena_cursor + needed > arena_size {
                    let _ = self.shared.device.poll(wgpu::Maintain::Wait);
                    *arena_cursor = 0;
                }
                base = *arena_cursor;
                self.shared
                    .queue
                    .write_buffer(&self.shared.uniform_arena, base, &self.uniform);
                {
                    let mut pass = self
                        .encoder
                        .begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("loki-glm5-gpu"),
                            timestamp_writes: None,
                        });
                    for rec in &self.records {
                        let pipeline = self.shared.pipes.get(rec.entry).unwrap_or_else(|| {
                            panic!("glm5-next gpu: missing pipeline '{}'", rec.entry)
                        });
                        let offset = u32::try_from(base + rec.offset as u64).map_err(|_| {
                            EngineError::Inference(
                                "glm5-next gpu: dynamic uniform offset exceeds u32".into(),
                            )
                        })?;
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, rec.bg.as_ref(), &[offset]);
                        pass.dispatch_workgroups(rec.grid.0, rec.grid.1, rec.grid.2);
                    }
                }
            }
            for copy in self.copies.drain(..) {
                let ((from, at), (to, to_at)) = (copy.from, copy.to);
                self.encoder
                    .copy_buffer_to_buffer(from, at, to, to_at, copy.size);
            }
            let next = self
                .shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-glm5-gpu"),
                });
            let finished = std::mem::replace(&mut self.encoder, next).finish();
            self.shared.queue.submit(Some(finished));
            if !self.records.is_empty() {
                *arena_cursor += needed;
            }
            Ok(())
        })();
        drop(arena_cursor);
        self.records.clear();
        self.uniform.clear();
        if let Err(error) = result {
            self.encoder =
                self.shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-glm5-gpu"),
                    });
            return Err(error);
        }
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

fn table_words() -> Vec<u32> {
    // 32 sign-table words (KSIGNS_IQ2XS) + 256 IQ3_XXS grid words.
    let mut words = vec![0u32; 288];
    for (i, chunk) in KSIGNS_IQ2XS.chunks(4).enumerate() {
        let mut w = 0u32;
        for (b, &v) in chunk.iter().enumerate() {
            w |= u32::from(v) << (8 * b);
        }
        words[i] = w;
    }
    for (i, &v) in IQ3XXS_GRID.iter().enumerate() {
        words[32 + i] = v;
    }
    words
}

fn dense_names_for_layer(cfg: &Glm5NextConfig, layer: usize) -> Vec<String> {
    let p = format!("blk.{layer}.");
    let mut names = vec![
        format!("{p}hc_attn_fn.weight"),
        format!("{p}hc_ffn_fn.weight"),
    ];
    if cfg.is_mla(layer) {
        for n in [
            "attn_q_a.weight",
            "attn_q_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "attn_output.weight",
            "indexer.attn_q_b.weight",
            "indexer.attn_k.weight",
            "indexer.proj.weight",
            "indexer_compressor_gate.weight",
        ] {
            names.push(format!("{p}{n}"));
        }
    } else {
        for n in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ssm_beta.weight",
            "ssm_f_a.weight",
            "ssm_f_b.weight",
            "ssm_g_a.weight",
            "ssm_g_b.weight",
        ] {
            names.push(format!("{p}{n}"));
        }
    }
    if cfg.is_dense(layer) {
        for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
            names.push(format!("{p}{n}"));
        }
    } else {
        for n in [
            "ffn_gate_inp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ] {
            names.push(format!("{p}{n}"));
        }
    }
    names
}

fn aux_names_for_layer(cfg: &Glm5NextConfig, layer: usize) -> Vec<String> {
    let p = format!("blk.{layer}.");
    let mut names = vec![
        format!("{p}attn_norm.weight"),
        format!("{p}ffn_norm.weight"),
        format!("{p}hc_attn_base.weight"),
        format!("{p}hc_attn_scale.weight"),
        format!("{p}hc_ffn_base.weight"),
        format!("{p}hc_ffn_scale.weight"),
    ];
    if cfg.is_mla(layer) {
        for n in [
            "attn_q_a_norm.weight",
            "attn_kv_a_norm.weight",
            "indexer.k_norm.weight",
            "indexer.k_norm.bias",
            "indexer_compressor_ape.weight",
        ] {
            names.push(format!("{p}{n}"));
        }
    } else {
        for n in [
            "ssm_conv1d_q.weight",
            "ssm_conv1d_k.weight",
            "ssm_conv1d_v.weight",
            "ssm_a",
            "ssm_dt.bias",
            "ssm_norm.weight",
        ] {
            names.push(format!("{p}{n}"));
        }
    }
    if !cfg.is_dense(layer) {
        names.push(format!("{p}exp_probs_b.bias"));
    }
    names
}

struct PrefixEstimate {
    dense_bytes: u64,
    aux_bytes: u64,
    state_words: u64,
    positions: PositionBytes,
    scratch_words: u64,
    slot_bytes: usize,
    active_bytes: u64,
    has_moe: bool,
    total_keys: usize,
    routed_total: u64,
    readback_bytes: u64,
}

fn estimate_prefix(
    gguf: &GgufFile,
    cfg: &Glm5NextConfig,
    capacity: usize,
    gpu_layers: usize,
    readback_bytes: u64,
) -> Result<PrefixEstimate, EngineError> {
    if gpu_layers == 0 || gpu_layers > cfg.text_layers {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: GPU layer count {gpu_layers} is outside 1..={}",
            cfg.text_layers
        )));
    }
    let full_gpu = gpu_layers == cfg.text_layers;
    let mut dense_bytes = 0u64;
    let mut add_dense = |name: &str| -> Result<(), EngineError> {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let kind = DenseKind::from_ggml(info.ty).ok_or_else(|| {
            EngineError::UnsupportedFeature(format!(
                "glm5-next gpu: dense tensor '{name}' uses unsupported storage type {:?}",
                info.ty
            ))
        })?;
        let cols = info.dims.first().copied().unwrap_or(0) as usize;
        if cols == 0 {
            return Err(EngineError::Inference(format!(
                "glm5-next gpu: dense tensor '{name}' has no columns"
            )));
        }
        kind.row_words(cols).map_err(|e| {
            EngineError::UnsupportedFeature(format!("glm5-next gpu: dense tensor '{name}': {e}"))
        })?;
        dense_bytes = dense_bytes.saturating_add(info.byte_len as u64);
        Ok(())
    };
    add_dense("token_embd.weight")?;
    if full_gpu {
        add_dense("output.weight")?;
    }
    let mut aux_bytes = 0u64;
    let mut add_aux = |name: &str| -> Result<(), EngineError> {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        if info.ty != GgmlType::F32 {
            return Err(EngineError::Inference(format!(
                "glm5-next gpu: auxiliary tensor '{name}' must be F32"
            )));
        }
        aux_bytes = aux_bytes.saturating_add(info.byte_len as u64);
        Ok(())
    };
    if full_gpu {
        add_aux("output_norm.weight")?;
    }
    for layer in 0..gpu_layers {
        for name in dense_names_for_layer(cfg, layer) {
            add_dense(&name)?;
        }
        for name in aux_names_for_layer(cfg, layer) {
            add_aux(&name)?;
        }
    }
    let state = state_layout(cfg, gpu_layers)?;
    let state_words = state.total_words;
    let positions = PositionBytes::new(cfg, capacity, gpu_layers);
    let scratch_words = scratch_total_words(cfg)?;
    let has_moe = gpu_layers > cfg.dense_layers;
    let mut slot_bytes = 0usize;
    let mut routed_total = 0u64;
    let mut total_keys = 0usize;
    if has_moe {
        for layer in cfg.dense_layers..gpu_layers {
            let meta = expert_meta_for_layer(gguf, cfg, layer)?;
            slot_bytes = slot_bytes.max(meta.slot_bytes);
            routed_total = routed_total
                .saturating_add(meta.gate.total_bytes)
                .saturating_add(meta.up.total_bytes)
                .saturating_add(meta.down.total_bytes);
            total_keys += cfg.moe.experts;
        }
    }
    let top_k = cfg.moe.used.max(1) as u64;
    let active_bytes = if has_moe {
        top_k.checked_mul(slot_bytes as u64).ok_or_else(|| {
            EngineError::Inference("glm5-next gpu: active expert size overflow".into())
        })?
    } else {
        0
    };
    Ok(PrefixEstimate {
        dense_bytes,
        aux_bytes,
        state_words,
        positions,
        scratch_words,
        slot_bytes,
        active_bytes,
        has_moe,
        total_keys,
        routed_total,
        readback_bytes,
    })
}

fn prefix_footprint(
    est: &PrefixEstimate,
    cfg: &Glm5NextConfig,
    slots: usize,
    uniform_arena_bytes: u64,
    extra_fixed: u64,
) -> Option<u64> {
    let per_slot = est
        .scratch_words
        .checked_mul(4)?
        .checked_add(est.state_words.checked_mul(4)?)?
        .checked_add(est.positions.total())?
        .checked_add(est.active_bytes)?
        .checked_add(est.readback_bytes)?;
    let slot_total = per_slot.checked_mul(slots as u64)?;
    let fixed = est
        .dense_bytes
        .checked_add(est.aux_bytes)?
        .checked_add(extra_fixed)?
        .checked_add(uniform_arena_bytes)?;
    let min_cache = if est.has_moe {
        (cfg.moe.used.max(1) as u64).checked_mul(est.slot_bytes as u64)?
    } else {
        0
    };
    fixed.checked_add(slot_total)?.checked_add(min_cache)
}

/// Pure GPU layer-prefix planner for `--gpu-layers auto`: selects the largest
/// prefix `N` whose dense weights, aux tables, per-slot state/scratch/active
/// expert staging and minimum top-k expert cache fit `budget_mib` (with the
/// 32 MiB uniform arena included). Returns 0 when no prefix fits.
pub fn glm5_gpu_plan_layers(
    gguf: &GgufFile,
    cfg: &Glm5NextConfig,
    capacity: usize,
    slots: usize,
    budget_mib: u64,
    explicit_cache_mib: Option<u64>,
) -> Result<usize, EngineError> {
    let budget = mib(budget_mib);
    if budget_mib == 0 {
        return Err(EngineError::UnsupportedFeature(
            "glm5-next gpu: --vram-budget-mib must be positive".into(),
        ));
    }
    let slots = slots.max(1);
    let readback_full = ((cfg.n_vocab + cfg.moe.used + 4) * 4) as u64;
    let mut best = 0usize;
    let mut first_structural_error: Option<EngineError> = None;
    for n in (1..=cfg.text_layers).rev() {
        let readback = if n == cfg.text_layers {
            readback_full
        } else {
            ((cfg.moe.used + cfg.n_vocab + cfg.hc_width() + 4) * 4) as u64
        };
        let est = match estimate_prefix(gguf, cfg, capacity, n, readback) {
            Ok(e) => e,
            Err(e) => {
                // Missing/unsupported tensors or misaligned rows are real
                // configuration errors, not "does not fit the budget": keep
                // the first one for diagnostics instead of silently choosing a
                // smaller prefix or reporting 0/45 layers fit.
                if first_structural_error.is_none() {
                    first_structural_error = Some(e);
                }
                continue;
            }
        };
        let min_needed = match prefix_footprint(&est, cfg, slots, UNIFORM_ARENA_BYTES, 4096) {
            Some(v) => v,
            None => continue,
        };
        if explicit_cache_mib == Some(0) {
            let min_cache = if est.has_moe {
                (cfg.moe.used.max(1) as u64).saturating_mul(est.slot_bytes as u64)
            } else {
                0
            };
            if min_needed.saturating_sub(min_cache) > budget {
                continue;
            }
        } else if min_needed > budget {
            continue;
        }
        if let Some(cache_mib) = explicit_cache_mib {
            if cache_mib > 0 && est.has_moe {
                let cache_bytes = mib(cache_mib);
                if cache_bytes
                    > budget.saturating_sub(min_needed.saturating_sub(
                        (cfg.moe.used.max(1) as u64).saturating_mul(est.slot_bytes as u64),
                    ))
                {
                    continue;
                }
            }
        }
        best = n;
        break;
    }
    if let Some(error) = first_structural_error {
        return Err(error);
    }
    Ok(best)
}

/// Probe the adapter's shared storage-buffer/binding limit for reporting and
/// pre-validation in the engine loader.
pub fn glm5_gpu_storage_limit() -> Result<u64, String> {
    let (_adapter, device, _queue) =
        create_gpu_device().map_err(|e| format!("glm5-next gpu: {e}"))?;
    let limits = device.limits();
    Ok(limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size as u64))
}

fn storage_limit_error(
    label: &str,
    bytes: u64,
    max_buffer_bytes: u64,
    max_binding_bytes: u64,
) -> Result<(), EngineError> {
    let limit = max_buffer_bytes.min(max_binding_bytes);
    if bytes == 0 || bytes > limit {
        return Err(EngineError::UnsupportedFeature(format!(
            "glm5-next gpu: {label} needs {bytes} bytes, exceeding the adapter buffer/storage-binding limit {limit} bytes (max_buffer_size={max_buffer_bytes}, max_storage_buffer_binding_size={max_binding_bytes}); reduce --ctx-size / slots or use --device cpu"
        )));
    }
    Ok(())
}

/// Shared immutable GPU resources and expert caches for one loaded model.
pub struct Glm5NextGpuShared {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    cfg: Glm5NextConfig,
    gguf: Arc<GgufFile>,
    gpu_layers: usize,
    capacity: usize,
    bgl: wgpu::BindGroupLayout,
    _layout: wgpu::PipelineLayout,
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
    dummy: wgpu::Buffer,
    aux: wgpu::Buffer,
    tables: wgpu::Buffer,
    /// Tables of the kernels of `gpu_gemm.rs`.
    gemm_tables: wgpu::Buffer,
    dense: Vec<DenseW>,
    layers: Vec<LayerW>,
    expert_metas: Vec<Option<ExpertMeta>>,
    embed: usize,
    output_norm_off: Option<u32>,
    head: Option<usize>,
    state_words: u64,
    scratch: ScratchOffsets,
    scratch_fields: Vec<ScratchField>,
    /// Buffers of [`prefill`], made for the first long prompt.
    long_chunk: Mutex<OnDemand<prefill::LongChunk>>,
    slot_bytes: usize,
    slot_words: u32,
    cache: Mutex<ExpertCache>,
    /// Host-RAM experts evaluated on the CPU; `None` streams misses to VRAM.
    host: Option<HostExperts>,
    /// Bridges the CPU phases of host-tier passes.
    awake: Option<GpuKeepAwake>,
    layout_info: Glm5NextGpuLayout,
    uniform_arena: wgpu::Buffer,
    uniform_stride: u64,
    /// Byte cursor into the uniform arena; allocated inside `Batch::submit`
    /// under `device_op_lock` from the exact batch size.
    uniform_cursor: Mutex<u64>,
    /// Serializes scoped GPU submissions/readbacks across slots so error scopes
    /// and uniform-region lifetime wrapping stay consistent.
    device_op_lock: Mutex<()>,
    bg_cache: Mutex<HashMap<[usize; 9], Arc<wgpu::BindGroup>>>,
}

fn validate_gpu_geometry(
    cfg: &Glm5NextConfig,
    capacity: usize,
    gpu_layers: usize,
) -> Result<(), EngineError> {
    cfg.validate_layout()?;
    if capacity == 0 {
        return Err(EngineError::Inference(
            "glm5-next context capacity must be positive".into(),
        ));
    }
    if gpu_layers == 0 || gpu_layers > cfg.text_layers {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: GPU layer count {gpu_layers} is outside 1..={}",
            cfg.text_layers
        )));
    }
    if cfg.kda.head_dim == 0 || cfg.kda.head_dim > 128 {
        return Err(EngineError::UnsupportedFeature(format!(
            "glm5-next gpu: KDA head dim {} exceeds the GPU kernel limit 128",
            cfg.kda.head_dim
        )));
    }
    if cfg.indexer.dim == 0 || cfg.indexer.dim > 256 {
        return Err(EngineError::UnsupportedFeature(format!(
            "glm5-next gpu: indexer key dim {} exceeds the GPU kernel limit 256",
            cfg.indexer.dim
        )));
    }
    if cfg.indexer.dim % 2 != 0 || cfg.mla.kv_lora % 2 != 0 || cfg.mla.kv_lora > 512 {
        return Err(EngineError::UnsupportedFeature(format!(
            "glm5-next gpu: indexer key dim {} and latent dim {} must be even, the latter at most 512",
            cfg.indexer.dim, cfg.mla.kv_lora
        )));
    }
    if cfg.moe.experts == 0 || cfg.moe.experts > 512 {
        return Err(EngineError::UnsupportedFeature(format!(
            "glm5-next gpu: expert count {} exceeds the GPU router limit 512",
            cfg.moe.experts
        )));
    }
    let max_attended = cfg
        .indexer_group_budget()
        .saturating_mul(cfg.indexer.kpool)
        .saturating_add(cfg.indexer.kpool.saturating_sub(1));
    if max_attended > MAX_GLM5_ATTENDED {
        return Err(EngineError::UnsupportedFeature(format!(
            "glm5-next gpu: indexer budget attends up to {max_attended} positions, exceeding the GPU attention limit {MAX_GLM5_ATTENDED}"
        )));
    }
    if cfg.hc_iters == 0 || !cfg.hc_eps.is_finite() || cfg.hc_eps <= 0.0 {
        return Err(EngineError::UnsupportedFeature(
            "glm5-next gpu: mHC Sinkhorn settings are invalid".into(),
        ));
    }
    Ok(())
}

impl Glm5NextGpuShared {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: Glm5NextConfig,
        capacity: usize,
        slots: usize,
        gpu_layers: usize,
        options: Glm5NextGpuOptions,
    ) -> Result<Arc<Self>, EngineError> {
        validate_gpu_geometry(&cfg, capacity, gpu_layers)?;
        if slots == 0 {
            return Err(EngineError::Inference(
                "glm5-next GPU runner needs at least one slot".into(),
            ));
        }
        let full_gpu = gpu_layers == cfg.text_layers;
        let (adapter, device, queue) = create_gpu_device()
            .map_err(|e| EngineError::Inference(format!("glm5-next gpu: {e}")))?;
        let limits = device.limits();
        let max_buffer_bytes = limits.max_buffer_size;
        let max_storage_bind = limits.max_storage_buffer_binding_size as u64;
        let max_binding_bytes = max_buffer_bytes.min(max_storage_bind);
        let min_align = limits.min_uniform_buffer_offset_alignment as u64;
        let uniform_stride = ((min_align.max(MIN_UNIFORM_STRIDE) + MIN_UNIFORM_STRIDE - 1)
            / MIN_UNIFORM_STRIDE)
            * MIN_UNIFORM_STRIDE;
        let arena_slots = (UNIFORM_ARENA_BYTES / uniform_stride).max(BATCH_UNIFORM_SLOTS as u64);
        let arena_bytes = arena_slots * uniform_stride;
        let readback_bytes =
            ((cfg.moe.used.max(1) + cfg.n_vocab + if full_gpu { 0 } else { cfg.hc_width() }) * 4)
                as u64;
        let est = estimate_prefix(gguf.as_ref(), &cfg, capacity, gpu_layers, readback_bytes)?;
        let (scratch, scratch_fields) = build_scratch(&cfg)?;
        let scratch_bytes = scratch.total_words as u64 * 4;
        let state_bytes_per_slot = est.state_words * 4 + est.positions.total();
        let table_bytes = 288u64 * 4;
        storage_limit_error(
            "per-slot GPU state buffer",
            (est.state_words * 4).max(est.positions.largest()),
            max_buffer_bytes,
            max_storage_bind,
        )?;
        storage_limit_error(
            "activation scratch/logits arena",
            scratch_bytes,
            max_buffer_bytes,
            max_storage_bind,
        )?;
        if est.active_bytes > 0 {
            storage_limit_error(
                "active routed-expert staging buffer",
                est.active_bytes,
                max_buffer_bytes,
                max_storage_bind,
            )?;
        }
        storage_limit_error(
            "logits readback buffer",
            (cfg.n_vocab as u64) * 4,
            max_buffer_bytes,
            max_storage_bind,
        )?;
        // ---- budget and cache sizing ----
        let effective_budget_mib = options.vram_budget_mib.unwrap_or_else(|| {
            crate::gpu_memory::default_vram_budget_mib(
                DEFAULT_GLM5_VRAM_BUDGET_MIB,
                options.low_memory,
            )
        });
        if effective_budget_mib == 0 {
            return Err(EngineError::UnsupportedFeature(
                "glm5-next gpu: --vram-budget-mib must be positive".into(),
            ));
        }
        let budget = effective_budget_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| {
                EngineError::UnsupportedFeature(
                    "glm5-next gpu: --vram-budget-mib overflows bytes".into(),
                )
            })?;
        if let Some(m) = options.expert_cache_mib {
            if m > MAX_GLM5_EXPERT_CACHE_MIB {
                return Err(EngineError::UnsupportedFeature(format!(
                    "glm5-next gpu: --moe-expert-cache-mib {m} exceeds the supported maximum {MAX_GLM5_EXPERT_CACHE_MIB} MiB"
                )));
            }
        }
        if let Some(m) = options.host_expert_cache_mib {
            if m > MAX_HOST_EXPERT_CACHE_MIB {
                return Err(EngineError::UnsupportedFeature(format!(
                    "glm5-next gpu: host expert cache budget {m} MiB exceeds the supported maximum {MAX_HOST_EXPERT_CACHE_MIB} MiB"
                )));
            }
        }
        if !est.has_moe {
            if options.expert_cache_mib.is_some_and(|m| m > 0) {
                return Err(EngineError::UnsupportedFeature(
                    "glm5-next gpu: --moe-expert-cache-mib is only meaningful when a MoE layer is on the GPU (the selected prefix has dense layers only)".into(),
                ));
            }
            if options.host_expert_cache_mib.is_some_and(|m| m > 0) {
                return Err(EngineError::UnsupportedFeature(
                    "glm5-next gpu: --host-expert-cache-mib requires routed experts on the GPU prefix, but the selected prefix has dense layers only".into(),
                ));
            }
        }
        let slots_u64 = slots as u64;
        let per_slot = scratch_bytes
            .checked_add(state_bytes_per_slot)
            .and_then(|v| v.checked_add(est.active_bytes))
            .and_then(|v| v.checked_add(readback_bytes))
            .ok_or_else(|| {
                EngineError::Inference("glm5-next gpu: per-slot size overflow".into())
            })?;
        let slots_total = per_slot.checked_mul(slots_u64).ok_or_else(|| {
            EngineError::Inference("glm5-next gpu: slot footprint overflow".into())
        })?;
        let fixed = est
            .dense_bytes
            .checked_add(est.aux_bytes)
            .and_then(|v| v.checked_add(table_bytes))
            .and_then(|v| v.checked_add(16))
            .and_then(|v| v.checked_add(arena_bytes))
            .ok_or_else(|| {
                EngineError::Inference("glm5-next gpu: fixed footprint overflow".into())
            })?;
        let top_k = cfg.moe.used.max(1) as u64;
        let min_cache = if est.has_moe {
            top_k.checked_mul(est.slot_bytes as u64).ok_or_else(|| {
                EngineError::Inference("glm5-next gpu: minimum cache overflow".into())
            })?
        } else {
            0
        };
        let floor_no_cache = fixed.checked_add(slots_total).ok_or_else(|| {
            EngineError::Inference("glm5-next gpu: budget arithmetic overflow".into())
        })?;
        let floor_with_cache = floor_no_cache.checked_add(min_cache).ok_or_else(|| {
            EngineError::Inference("glm5-next gpu: budget arithmetic overflow".into())
        })?;
        let floor_error = |floor: u64| -> EngineError {
            let source = if options.vram_budget_mib.is_some() {
                format!("--vram-budget-mib {effective_budget_mib}")
            } else {
                format!(
                    "the default VRAM budget {effective_budget_mib} MiB (--vram-budget-mib not set)"
                )
            };
            EngineError::UnsupportedFeature(format!(
                "glm5-next gpu: {source} is too small: dense weights {:.1} MiB + aux {:.1} MiB + uniform arena {:.1} MiB + {} slot(s) x (state {:.1} + scratch/logits {:.1} + active experts {:.1} + readback {:.1}) MiB + minimum top-{top_k} expert cache {:.1} MiB = {:.1} MiB; raise --vram-budget-mib, lower --ctx-size/slots, or use --device cpu",
                est.dense_bytes as f64 / 1048576.0,
                est.aux_bytes as f64 / 1048576.0,
                arena_bytes as f64 / 1048576.0,
                slots,
                state_bytes_per_slot as f64 / 1048576.0,
                scratch_bytes as f64 / 1048576.0,
                est.active_bytes as f64 / 1048576.0,
                readback_bytes as f64 / 1048576.0,
                min_cache as f64 / 1048576.0,
                floor as f64 / 1048576.0,
            ))
        };
        let cache_bytes = match options.expert_cache_mib {
            Some(0) => {
                if floor_no_cache > budget {
                    return Err(floor_error(floor_no_cache));
                }
                0u64
            }
            Some(c) => {
                if !est.has_moe {
                    return Err(EngineError::UnsupportedFeature(
                        "glm5-next gpu: --moe-expert-cache-mib requires routed experts on the GPU prefix".into(),
                    ));
                }
                if floor_with_cache > budget {
                    return Err(floor_error(floor_with_cache));
                }
                let requested = mib(c);
                let avail = budget - floor_no_cache;
                if requested > avail {
                    return Err(EngineError::UnsupportedFeature(format!(
                        "glm5-next gpu: --moe-expert-cache-mib {c} exceeds the VRAM left after dense weights, aux, arena, per-slot state/scratch and active experts ({:.1} MiB available)",
                        avail as f64 / 1048576.0
                    )));
                }
                if requested < min_cache {
                    return Err(EngineError::UnsupportedFeature(format!(
                        "glm5-next gpu: --moe-expert-cache-mib {c} is too small for the {top_k} slots required by top-{} routing ({:.1} MiB); raise the budget or pass 0 to stream every expert",
                        cfg.moe.used,
                        min_cache as f64 / 1048576.0
                    )));
                }
                requested
            }
            None => {
                if est.has_moe {
                    if floor_with_cache > budget {
                        return Err(floor_error(floor_with_cache));
                    }
                    let avail = budget - floor_no_cache;
                    avail.min(mib(DEFAULT_GLM5_EXPERT_CACHE_MIB))
                } else {
                    if floor_no_cache > budget {
                        return Err(floor_error(floor_no_cache));
                    }
                    0
                }
            }
        };
        let total_slots = if cache_bytes > 0 && est.slot_bytes > 0 {
            ((cache_bytes / est.slot_bytes as u64) as usize).min(est.total_keys)
        } else {
            0
        };
        if est.has_moe && cache_bytes > 0 {
            let need = (cfg.moe.used.max(1)).min(est.total_keys);
            if total_slots < need {
                return Err(EngineError::UnsupportedFeature(format!(
                    "glm5-next gpu: expert cache budget {:.1} MiB yields {total_slots} slot(s), but top-{} routing needs at least {need}",
                    cache_bytes as f64 / 1048576.0,
                    cfg.moe.used
                )));
            }
        }
        // ---- host RAM tier: experts outside VRAM are evaluated on the CPU ----
        let host_layers = (0..gpu_layers)
            .map(|layer| {
                (!cfg.is_dense(layer))
                    .then(|| {
                        ExpertLayer::split_tensors(
                            &gguf,
                            layer,
                            cfg.n_embd,
                            cfg.moe.ff,
                            ExpertActivation::SiluClamped(cfg.clamp_exp[layer]),
                        )
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let explicit_host = options.host_expert_cache_mib.is_some_and(|m| m > 0);
        let min_host_bytes = HostExperts::min_budget_bytes(&gguf, &host_layers)?;
        if explicit_host && min_host_bytes == 0 {
            return Err(EngineError::UnsupportedFeature(
                "glm5-next gpu: --host-expert-cache-mib requires routed experts on the GPU prefix"
                    .into(),
            ));
        }
        let host_mib = options
            .host_expert_cache_mib
            .unwrap_or_else(|| default_host_expert_budget_mib(options.low_memory));
        if explicit_host && mib(host_mib) < min_host_bytes {
            return Err(EngineError::UnsupportedFeature(format!(
                "glm5-next gpu: --host-expert-cache-mib {host_mib} is smaller than one expert ({min_host_bytes} bytes)"
            )));
        }

        // ---- upload dense weights / aux tables / build pipelines ----
        // RAII scopes avoid leaking on an early `?` return; `check()` below
        // maps wgpu errors to clean EngineErrors.
        let mut scopes = DeviceErrorScopes::new(&device);
        let hidden = cfg.n_embd;
        let qkv = cfg.kda.qkv_dim;
        let hd = cfg.kda.head_dim;
        let q_lora = cfg.mla.q_lora;
        let kv_lora = cfg.mla.kv_lora;
        let idx_dim = cfg.indexer.dim;
        let kpool = cfg.indexer.kpool;
        let state_layers = state_layout(&cfg, gpu_layers)?.layers;
        let mut dense: Vec<DenseW> = Vec::new();
        let mut dense_bytes = 0u64;
        let mut add_matrix = |name: &str| -> Result<usize, EngineError> {
            let w = upload_matrix(&device, &queue, gguf.as_ref(), name, max_binding_bytes)?;
            dense_bytes = dense_bytes.saturating_add(w.buf.size());
            let idx = dense.len();
            dense.push(w);
            Ok(idx)
        };
        let mut aux = AuxBuilder::new();
        let mut layers: Vec<LayerW> = Vec::with_capacity(gpu_layers);
        let mut expert_metas: Vec<Option<ExpertMeta>> = Vec::with_capacity(gpu_layers);
        for layer in 0..gpu_layers {
            let p = format!("blk.{layer}.");
            let attn_norm_off = aux.push_f32(&read_vec(
                gguf.as_ref(),
                &format!("{p}attn_norm.weight"),
                hidden,
            )?);
            let ffn_norm_off = aux.push_f32(&read_vec(
                gguf.as_ref(),
                &format!("{p}ffn_norm.weight"),
                hidden,
            )?);
            let hc = HcW {
                attn_fn: add_matrix(&format!("{p}hc_attn_fn.weight"))?,
                ffn_fn: add_matrix(&format!("{p}hc_ffn_fn.weight"))?,
                attn_base: aux.push_f32(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}hc_attn_base.weight"),
                    24,
                )?),
                attn_scale: aux.push_f32(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}hc_attn_scale.weight"),
                    3,
                )?),
                ffn_base: aux.push_f32(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}hc_ffn_base.weight"),
                    24,
                )?),
                ffn_scale: aux.push_f32(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}hc_ffn_scale.weight"),
                    3,
                )?),
            };
            let st = state_layers[layer];
            let mixer = if cfg.is_mla(layer) {
                let q_a_norm = aux.push_f32(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}attn_q_a_norm.weight"),
                    q_lora,
                )?);
                let kv_a_norm = aux.push_f32(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}attn_kv_a_norm.weight"),
                    kv_lora,
                )?);
                let idx_k_norm_w = aux.push_f32(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}indexer.k_norm.weight"),
                    idx_dim,
                )?);
                let idx_k_norm_b = aux.push_f32(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}indexer.k_norm.bias"),
                    idx_dim,
                )?);
                let idx_ape = aux.push_f32(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}indexer_compressor_ape.weight"),
                    kpool * idx_dim,
                )?);
                MixerW::Mla(MlaW {
                    q_a: add_matrix(&format!("{p}attn_q_a.weight"))?,
                    q_b: add_matrix(&format!("{p}attn_q_b.weight"))?,
                    kv_a: add_matrix(&format!("{p}attn_kv_a_mqa.weight"))?,
                    k_b: add_matrix(&format!("{p}attn_k_b.weight"))?,
                    v_b: add_matrix(&format!("{p}attn_v_b.weight"))?,
                    out: add_matrix(&format!("{p}attn_output.weight"))?,
                    idx_q_b: add_matrix(&format!("{p}indexer.attn_q_b.weight"))?,
                    idx_k: add_matrix(&format!("{p}indexer.attn_k.weight"))?,
                    idx_proj: add_matrix(&format!("{p}indexer.proj.weight"))?,
                    idx_gate: add_matrix(&format!("{p}indexer_compressor_gate.weight"))?,
                    q_a_norm,
                    kv_a_norm,
                    idx_k_norm_w,
                    idx_k_norm_b,
                    idx_ape,
                    cache: (0..layer).filter(|&before| cfg.is_mla(before)).count(),
                    tail_k_off: st.mla_tail_k,
                    tail_gate_off: st.mla_tail_gate,
                })
            } else {
                let raw_a = read_vec(gguf.as_ref(), &format!("{p}ssm_a"), cfg.kda.heads)?;
                for (h, value) in raw_a.iter().enumerate() {
                    if !value.is_finite() || *value >= 0.0 {
                        return Err(EngineError::UnsupportedFeature(format!(
                            "{p}ssm_a[{h}] = {value}; expected a strictly negative stored decay rate"
                        )));
                    }
                }
                let dt_bias = read_vec(gguf.as_ref(), &format!("{p}ssm_dt.bias"), qkv)?;
                let norm = read_vec(gguf.as_ref(), &format!("{p}ssm_norm.weight"), hd)?;
                let kernel = cfg.kda.conv_kernel;
                let conv_len = qkv * kernel;
                let mut conv = Vec::with_capacity(3 * conv_len);
                conv.extend_from_slice(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}ssm_conv1d_q.weight"),
                    conv_len,
                )?);
                conv.extend_from_slice(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}ssm_conv1d_k.weight"),
                    conv_len,
                )?);
                conv.extend_from_slice(&read_vec(
                    gguf.as_ref(),
                    &format!("{p}ssm_conv1d_v.weight"),
                    conv_len,
                )?);
                let ssm_a = aux.push_f32(&raw_a);
                let dt_bias = aux.push_f32(&dt_bias);
                let ssm_norm = aux.push_f32(&norm);
                let conv_taps = aux.push_f32(&conv);
                MixerW::Kda(KdaW {
                    q: add_matrix(&format!("{p}attn_q.weight"))?,
                    k: add_matrix(&format!("{p}attn_k.weight"))?,
                    v: add_matrix(&format!("{p}attn_v.weight"))?,
                    out: add_matrix(&format!("{p}attn_output.weight"))?,
                    beta: add_matrix(&format!("{p}ssm_beta.weight"))?,
                    f_a: add_matrix(&format!("{p}ssm_f_a.weight"))?,
                    f_b: add_matrix(&format!("{p}ssm_f_b.weight"))?,
                    g_a: add_matrix(&format!("{p}ssm_g_a.weight"))?,
                    g_b: add_matrix(&format!("{p}ssm_g_b.weight"))?,
                    conv_taps,
                    ssm_a,
                    dt_bias,
                    ssm_norm,
                    conv_off: st.kda_conv,
                    ssm_off: st.kda_ssm,
                })
            };
            let (dense_mlp, moe, expert_meta) = if cfg.is_dense(layer) {
                (
                    Some(DenseMlpW {
                        gate: add_matrix(&format!("{p}ffn_gate.weight"))?,
                        up: add_matrix(&format!("{p}ffn_up.weight"))?,
                        down: add_matrix(&format!("{p}ffn_down.weight"))?,
                    }),
                    None,
                    None,
                )
            } else {
                let router = add_matrix(&format!("{p}ffn_gate_inp.weight"))?;
                let gate_shexp = add_matrix(&format!("{p}ffn_gate_shexp.weight"))?;
                let up_shexp = add_matrix(&format!("{p}ffn_up_shexp.weight"))?;
                let down_shexp = add_matrix(&format!("{p}ffn_down_shexp.weight"))?;
                let bias = read_vec(
                    gguf.as_ref(),
                    &format!("{p}exp_probs_b.bias"),
                    cfg.moe.experts,
                )?;
                let meta = expert_meta_for_layer(gguf.as_ref(), &cfg, layer)?;
                (
                    None,
                    Some(MoeW {
                        router,
                        gate_shexp,
                        up_shexp,
                        down_shexp,
                        router_bias: aux.push_f32(&bias),
                        router_bias_values: bias,
                    }),
                    Some(meta),
                )
            };
            layers.push(LayerW {
                attn_norm_off,
                ffn_norm_off,
                hc,
                mixer,
                dense_mlp,
                moe,
            });
            expert_metas.push(expert_meta);
        }
        let embed = add_matrix("token_embd.weight")?;
        let (output_norm_off, head) = if full_gpu {
            let off = aux.push_f32(&read_vec(gguf.as_ref(), "output_norm.weight", hidden)?);
            (Some(off), Some(add_matrix("output.weight")?))
        } else {
            (None, None)
        };
        drop(add_matrix);
        if dense[embed].kind != DenseKind::Q8_0 && dense[embed].kind != DenseKind::F32 {
            return Err(EngineError::UnsupportedFeature(format!(
                "glm5-next gpu: token_embd.weight kind {} is not supported by the GPU embedding kernel (only Q8_0 and F32)",
                dense[embed].kind.label()
            )));
        }
        let aux_bytes = aux.words.len() as u64 * 4;
        if aux_bytes > max_binding_bytes {
            return Err(EngineError::UnsupportedFeature(format!(
                "glm5-next gpu: aux tables ({aux_bytes} bytes) exceed the adapter binding limit {max_binding_bytes}"
            )));
        }
        // Check updated exact budget after upload.
        let actual_fixed = dense_bytes
            .checked_add(aux_bytes)
            .and_then(|v| v.checked_add(table_bytes))
            .and_then(|v| v.checked_add(16))
            .and_then(|v| v.checked_add(arena_bytes))
            .ok_or_else(|| {
                EngineError::Inference("glm5-next gpu: fixed footprint overflow".into())
            })?;
        let actual_floor = actual_fixed
            .checked_add(slots_total)
            .and_then(|v| {
                v.checked_add(if cache_bytes > 0 || min_cache > 0 {
                    0
                } else {
                    0
                })
            })
            .ok_or_else(|| EngineError::Inference("glm5-next gpu: budget overflow".into()))?;
        if actual_floor > budget {
            return Err(floor_error(actual_floor));
        }
        let aux_buf = storage_init(&device, "loki-glm5-aux", bytemuck::cast_slice(&aux.words));
        let table_data = table_words();
        let tables = storage_init(
            &device,
            "loki-glm5-iq-tables",
            bytemuck::cast_slice(&table_data),
        );
        let gemm_tables = storage_init(
            &device,
            "loki-glm5-gemm-tables",
            bytemuck::cast_slice(&gpu_gemm::table_words()),
        );
        let dummy = storage_init(&device, "loki-glm5-dummy", &[0u8; 16]);
        let slot_bytes = est.slot_bytes.max(4);
        let slot_words = u32::try_from(slot_bytes / 4).map_err(|_| {
            EngineError::Inference("glm5-next gpu: expert slot words overflow".into())
        })?;
        let cache = ExpertCache::new(
            &device,
            total_slots,
            slot_bytes,
            max_buffer_bytes.min(max_storage_bind),
        )?;
        // The CPU tail and the streaming path keep reading from the mapping.
        let gguf = if mib(host_mib) >= min_host_bytes.max(1) && gpu_layers == cfg.text_layers {
            release_mapping(&gguf, |_| false)?
        } else {
            gguf
        };
        let host = HostExperts::new(
            Arc::clone(&gguf),
            host_layers,
            cfg.moe.experts,
            mib(host_mib),
            options.prefetch,
        )?;
        let prefetch = options.prefetch && host.is_some();
        let uniform_arena = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-glm5-uniform-arena"),
            size: arena_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // ---- bind group layout + pipelines ----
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
            label: Some("loki-glm5-bgl"),
            entries: &bgl_entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-glm5-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let gemv_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-glm5-gemv"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glm5_gemv.wgsl").into()),
        });
        let gemv4_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-glm5-gemv4"),
            source: wgpu::ShaderSource::Wgsl(quant_gemv4_source(&["f32", "q8_0", "q6k"]).into()),
        });
        let quant_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-glm5-quant"),
            source: wgpu::ShaderSource::Wgsl(quant_shader_source().into()),
        });
        let ops_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-glm5-ops"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glm5_ops.wgsl").into()),
        });
        let mut pipes: HashMap<&'static str, wgpu::ComputePipeline> = HashMap::new();
        for entry in GEMV4_ENTRIES {
            pipes.insert(entry, make_pipe(&device, &layout, &gemv4_module, entry));
        }
        let gemms = dense
            .iter()
            .flat_map(|w| Groups::ALL.map(|groups| (w.kind, groups)));
        for (kind, groups) in gemms {
            let entry = kind.gemm_entry(groups);
            if pipes.contains_key(entry) {
                continue;
            }
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(
                    gpu_gemm::dense(kind.label(), groups, GEMM_BINDINGS).into(),
                ),
            });
            pipes.insert(entry, make_pipe(&device, &layout, &module, "dense"));
        }
        for entry in QUANT_ENTRIES {
            pipes.insert(entry, make_pipe(&device, &layout, &quant_module, entry));
        }
        for entry in [
            "gemv_q8_0",
            "gemv_f32",
            "gemv_q3k",
            "gemv_q4k",
            "gemv_q6k",
            "gemv_iq3_xxs",
            "gemv_iq4_xs",
            "head_gemv_q8_0",
            "head_gemv_f32",
            "head_gemv_q3k",
            "head_gemv_q4k",
            "head_gemv_q6k",
            "head_gemv_iq3_xxs",
            "head_gemv_iq4_xs",
            "experts_gate_up_q8_0",
            "experts_gate_up_f32",
            "experts_gate_up_q3k",
            "experts_gate_up_q4k",
            "experts_gate_up_q6k",
            "experts_gate_up_iq3_xxs",
            "experts_gate_up_iq4_xs",
            "experts_down_q8_0",
            "experts_down_f32",
            "experts_down_q3k",
            "experts_down_q4k",
            "experts_down_q6k",
            "experts_down_iq3_xxs",
            "experts_down_iq4_xs",
        ] {
            pipes.insert(entry, make_pipe(&device, &layout, &gemv_module, entry));
        }
        let attn_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-glm5-attn"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glm5_attn.wgsl").into()),
        });
        for entry in ["attn_scores", "attn_softmax", "attn_values"] {
            pipes.insert(entry, make_pipe(&device, &layout, &attn_module, entry));
        }
        for entry in [
            "embed_q8_0",
            "embed_f32",
            "rmsnorm",
            "rmsnorm_unweighted",
            "layernorm",
            "l2norm_qk",
            "kda_conv",
            "kda_gate_decay",
            "kda_delta",
            "kda_gated_norm",
            "indexer_update",
            "indexer_scores",
            "indexer_select_attended",
            "gather_rows",
            "mla_attention",
            "moe_route",
            "clamped_swiglu",
            "moe_combine",
            "hc_plan",
            "hc_collapse",
            "hc_combine",
            "stream_mean",
            "add",
            "store_halves",
            "zero_f32",
        ] {
            pipes.insert(entry, make_pipe(&device, &layout, &ops_module, entry));
        }
        let _ = device.poll(wgpu::Maintain::Wait);
        if let Err(errors) = scopes.check() {
            if errors.oom.is_some() {
                return Err(EngineError::UnsupportedFeature(format!(
                    "glm5-next gpu: GPU VRAM allocation failed while uploading weights/expert cache ({}); lower --moe-expert-cache-mib/--vram-budget-mib, lower --ctx-size, or use --device cpu",
                    scope_failure(errors, "model upload")
                )));
            }
            return Err(scope_failure(errors, "preparing the model"));
        }
        let cache_alloc = cache.allocated_bytes();
        if cache_alloc != (total_slots as u64).saturating_mul(slot_bytes as u64) && total_slots > 0
        {
            return Err(EngineError::Inference(
                "glm5-next gpu: expert cache allocated size mismatch".into(),
            ));
        }
        let host_layout_slots = host.as_ref().map_or(0, HostExperts::capacity);
        let host_layout_bytes = host.as_ref().map_or(0, HostExperts::budget_bytes);
        let gpu_state_bytes_per_slot = state_bytes_per_slot;
        let cpu_state_bytes_per_slot = (gpu_layers..cfg.text_layers)
            .map(|layer| SlotState::layer_byte_size(&cfg, capacity, layer) as u64)
            .sum::<u64>();
        let backend_tag = if full_gpu { "gpu" } else { "hybrid" };
        let layout_info = Glm5NextGpuLayout {
            backend: backend_tag.to_string(),
            adapter: adapter.name.clone(),
            device_type: adapter.device_type.clone(),
            api: adapter.backend.clone(),
            gpu_layers,
            cpu_layers: cfg.text_layers - gpu_layers,
            slots,
            dense_vram_bytes: dense_bytes,
            aux_vram_bytes: aux_bytes,
            state_vram_bytes_per_slot: gpu_state_bytes_per_slot,
            cpu_state_bytes_per_slot,
            scratch_vram_bytes_per_slot: scratch_bytes,
            active_expert_bytes_per_slot: est.active_bytes,
            expert_cache_slots: total_slots,
            expert_cache_slot_bytes: if est.has_moe { slot_bytes as u64 } else { 0 },
            expert_cache_bytes: cache_alloc,
            expert_cache_shards: cache.chunks.len() as u32,
            routed_expert_bytes_total: est.routed_total,
            host_expert_cache_slots: host_layout_slots,
            host_expert_cache_bytes: host_layout_bytes,
            host_expert_cache_slot_bytes: if est.has_moe {
                slot_bytes as u64
            } else {
                0
            },
            vram_budget_mib: effective_budget_mib,
            configured_capacity: capacity,
            prefetch,
            gpu_ops: vec![
                "embedding lookup and 4-stream expansion (Q8_0/F32)".into(),
                "all dense GEMV projections: raw Q8_0/F32/Q3_K/Q4_K/Q6_K/IQ3_XXS/IQ4_XS kernels (mHC fn, KDA q/k/v/f/g/beta/out, MLA q_a/q_b/kv_a/out, per-head k_b/v_b, indexer q/k/proj/gate, shared experts, router logits, dense FFN, untied output head)".into(),
                "mHC Sinkhorn planning (20 iterations), collapse, residual combine and RMS norms".into(),
                "KDA causal depthwise convolution + SiLU, per-key-dim decay gate, delta-rule recurrence and gated per-head RMS norm".into(),
                "NoPE MLA q/kv LoRA norms, indexer LayerNorm/compression/scoring, GPU radix top-k group selection and attended-position expansion, absorbed attention and value expansion".into(),
                "clamped SwiGLU, sigmoid MoE router top-8 selection with unbiased normalized weights, shared expert, rank-batched routed gate/up (fused clamped SwiGLU) and down over raw quantized expert slots, weighted combine".into(),
            ],
            cpu_ops: vec![
                "routed experts outside the VRAM cache, evaluated in place from the host-RAM expert tier with the CPU kernels (missing experts are read from the checkpoint with parallel unbuffered I/O)".into(),
                "frequency-based promotion of routed experts into the VRAM cache".into(),
                "per-MoE-layer readback of the router selection and the expert input".into(),
                "sampling, tokenizer, chat templating and the final logits readback".into(),
            ],
        };
        let shared = Arc::new(Self {
            device: Arc::clone(&device),
            queue: Arc::clone(&queue),
            cfg,
            gguf,
            gpu_layers,
            capacity,
            bgl,
            _layout: layout,
            pipes,
            dummy,
            aux: aux_buf,
            tables,
            gemm_tables,
            dense,
            layers,
            expert_metas,
            embed,
            output_norm_off,
            head,
            state_words: est.state_words,
            scratch,
            scratch_fields,
            long_chunk: Mutex::default(),
            slot_bytes,
            slot_words,
            cache: Mutex::new(cache),
            awake: host
                .as_ref()
                .and_then(|_| GpuKeepAwake::new(&device, &queue)),
            host,
            layout_info,
            uniform_arena,
            uniform_stride,
            uniform_cursor: Mutex::new(0),
            device_op_lock: Mutex::new(()),
            bg_cache: Mutex::new(HashMap::new()),
        });
        Ok(shared)
    }

    pub fn layout(&self) -> &Glm5NextGpuLayout {
        &self.layout_info
    }

    pub fn config(&self) -> &Glm5NextConfig {
        &self.cfg
    }

    pub fn gpu_layers(&self) -> usize {
        self.layers.len()
    }

    /// Test hook: place the arena cursor so the next non-empty submit wraps.
    #[doc(hidden)]
    pub fn force_uniform_arena_wrap(&self) {
        let mut cur = self
            .uniform_cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *cur = self
            .uniform_arena
            .size()
            .saturating_sub(self.uniform_stride);
    }

    /// Test hook: current byte cursor into the uniform arena.
    #[doc(hidden)]
    pub fn uniform_cursor_bytes(&self) -> u64 {
        *self
            .uniform_cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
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
            label: Some("loki-glm5-bg"),
            layout: &self.bgl,
            entries: &entries,
        }));
        cache.insert(key, Arc::clone(&bg));
        bg
    }

    #[doc(hidden)]
    pub fn cached_bind_group_count(&self) -> usize {
        self.bg_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    fn purge_runner_bind_groups(&self, gpu_id: u64) {
        if let Ok(mut cache) = self.bg_cache.lock() {
            cache.retain(|key, _| key[0] != gpu_id as usize);
        }
    }

    fn cache_stats(&self) -> Glm5NextExpertCacheStats {
        let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        let host = self
            .host
            .as_ref()
            .map(HostExperts::stats)
            .unwrap_or_default();
        Glm5NextExpertCacheStats {
            vram_hits: cache.hits,
            vram_misses: cache.misses,
            uploads: cache.uploads,
            host_hits: host.hits,
            host_misses: host.misses,
            host_prefetches: host.warmed,
            host_resident: host.resident,
        }
    }
}

/// Human-readable backend label for a loaded GLM-5.3-Flash GPU/hybrid layout.
pub fn glm5_gpu_shared_label(layout: &Glm5NextGpuLayout) -> String {
    let kind = if layout.cpu_layers == 0 {
        "gpu"
    } else {
        "hybrid"
    };
    let layers = if layout.cpu_layers == 0 {
        format!("{}/{} GPU layers", layout.gpu_layers, layout.gpu_layers)
    } else {
        format!(
            "{} GPU layers (first) + {} CPU layers",
            layout.gpu_layers, layout.cpu_layers
        )
    };
    format!(
        "{} (glm5-next {}: {} {}; {}; dense {:.2} GiB + aux {:.1} MiB + expert cache {} slots/{:.2} GiB in VRAM, host tier {} experts/{:.2} GiB (CPU-evaluated), GPU routing)",
        kind,
        kind,
        layout.adapter,
        layout.api,
        layers,
        layout.dense_vram_bytes as f64 / 1073741824.0,
        layout.aux_vram_bytes as f64 / 1048576.0,
        layout.expert_cache_slots,
        layout.expert_cache_bytes as f64 / 1073741824.0,
        layout.host_expert_cache_slots,
        layout.host_expert_cache_bytes as f64 / 1073741824.0,
    )
}

fn map_read_u32(
    device: &wgpu::Device,
    rb: &wgpu::Buffer,
    bytes: u64,
) -> Result<Vec<u32>, EngineError> {
    let (tx, rx) = std::sync::mpsc::channel();
    let scopes = DeviceErrorScopes::new(device);
    rb.slice(0..bytes)
        .map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    let _ = device.poll(wgpu::Maintain::Wait);
    let scope_result = scopes.finish();
    if let Err(errors) = scope_result {
        if let Ok(Ok(())) = rx.try_recv() {
            rb.unmap();
        }
        return Err(scope_failure(errors, "readback map/poll"));
    }
    let map_result = match rx.try_recv() {
        Ok(result) => result,
        Err(_) => {
            let _ = device.poll(wgpu::Maintain::Wait);
            rx.recv().map_err(|_| {
                EngineError::Inference("glm5-next gpu: readback callback dropped".into())
            })?
        }
    };
    map_result
        .map_err(|e| EngineError::Inference(format!("glm5-next gpu: readback map failed: {e}")))?;
    let out = bytemuck::cast_slice(&rb.slice(0..bytes).get_mapped_range()).to_vec();
    rb.unmap();
    Ok(out)
}

fn read_words_from_inner(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    src_word_off: u32,
    count: usize,
    rb: &wgpu::Buffer,
) -> Result<Vec<u32>, EngineError> {
    read_regions(device, queue, src, &[(src_word_off, count)], rb)
}

/// Read several `(word offset, word count)` regions of `src`, concatenated,
/// with a single map.
fn read_regions(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    regions: &[(u32, usize)],
    rb: &wgpu::Buffer,
) -> Result<Vec<u32>, EngineError> {
    let count: usize = regions.iter().map(|&(_, count)| count).sum();
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = (count * 4) as u64;
    if bytes > rb.size() {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: readback of {bytes} bytes exceeds buffer {} bytes",
            rb.size()
        )));
    }
    for &(offset, count) in regions {
        let end = (offset as u64 + count as u64) * 4;
        if end > src.size() {
            return Err(EngineError::Inference(format!(
                "glm5-next gpu: readback range [{}, {end}) exceeds scratch buffer {} bytes",
                offset as u64 * 4,
                src.size()
            )));
        }
    }
    let scopes = DeviceErrorScopes::new(device);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("loki-glm5-readback"),
    });
    let mut at = 0;
    for &(offset, count) in regions {
        let bytes = count as u64 * 4;
        encoder.copy_buffer_to_buffer(src, offset as u64 * 4, rb, at, bytes);
        at += bytes;
    }
    queue.submit(Some(encoder.finish()));
    let _ = device.poll(wgpu::Maintain::Wait);
    let scope_result = scopes.finish();
    if let Err(errors) = scope_result {
        return Err(scope_failure(errors, "readback copy submit"));
    }
    map_read_u32(device, rb, bytes)
}

#[cfg(test)]
fn read_words_from(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    src_word_off: u32,
    count: usize,
    rb: &wgpu::Buffer,
) -> Result<Vec<u32>, EngineError> {
    read_words_from_inner(device, queue, src, src_word_off, count, rb)
}

fn read_f32_from_inner(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    src_word_off: u32,
    count: usize,
    rb: &wgpu::Buffer,
) -> Result<Vec<f32>, EngineError> {
    Ok(
        read_words_from_inner(device, queue, src, src_word_off, count, rb)?
            .into_iter()
            .map(f32::from_bits)
            .collect(),
    )
}

#[allow(clippy::too_many_arguments)]
fn stage_and_encode_experts(
    shared: &Glm5NextGpuShared,
    scratch: &wgpu::Buffer,
    active: &wgpu::Buffer,
    gpu_id: u64,
    staging: &mut [u8],
    so: ScratchOffsets,
    layer: usize,
    meta: &ExpertMeta,
    ids: &[u32],
) -> Result<(), EngineError> {
    let cfg = &shared.cfg;
    let experts = cfg.moe.experts;
    let top_k = cfg.moe.used.max(1);
    if ids.len() != top_k {
        return Err(EngineError::Inference(format!(
            "glm5-next gpu: router returned {} ids, expected {top_k}",
            ids.len()
        )));
    }
    for &id in ids {
        if id as usize >= experts {
            return Err(EngineError::Inference(format!(
                "glm5-next gpu: routed expert {id} out of range {experts} at layer {layer}"
            )));
        }
    }
    let slot_bytes = shared.slot_bytes;
    if staging.len() != top_k * slot_bytes {
        return Err(EngineError::Inference(
            "glm5-next gpu: expert staging arena has the wrong size".into(),
        ));
    }
    let mut rb = Batch::new(shared, gpu_id, scratch);
    let mut cache = shared
        .cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let cache_enabled = cache.total_slots() > 0;
    let mut miss_slots: Vec<Option<usize>> = vec![None; top_k];
    let mut is_miss = vec![false; top_k];
    let mut miss_count = 0usize;
    for rank in 0..top_k {
        let expert = ids[rank] as usize;
        if cache_enabled {
            let (slot, hit) = cache.acquire(layer, expert);
            if hit {
                let (shard, off) = cache.slot_location(slot);
                rb.copy_before(
                    &cache.chunks[shard],
                    off,
                    active,
                    (rank * slot_bytes) as u64,
                    slot_bytes as u64,
                );
                continue;
            }
            miss_slots[rank] = Some(slot);
        }
        is_miss[rank] = true;
        miss_count += 1;
    }
    let stage_result: Result<(), EngineError> = if miss_count == 0 {
        Ok(())
    } else {
        let staged = staging.par_chunks_mut(slot_bytes).enumerate().try_for_each(
            |(rank, chunk)| -> Result<(), EngineError> {
                if !is_miss[rank] {
                    return Ok(());
                }
                pack_expert_slot(shared.gguf.as_ref(), meta, ids[rank] as usize, chunk)?;
                Ok(())
            },
        );
        match staged {
            Ok(()) => {
                if miss_count == top_k {
                    shared.queue.write_buffer(active, 0, staging);
                } else {
                    for rank in 0..top_k {
                        if is_miss[rank] {
                            shared.queue.write_buffer(
                                active,
                                (rank * slot_bytes) as u64,
                                &staging[rank * slot_bytes..(rank + 1) * slot_bytes],
                            );
                        }
                    }
                }
                for rank in 0..top_k {
                    if let Some(slot) = miss_slots[rank] {
                        let (shard, off) = cache.slot_location(slot);
                        rb.copy_before(
                            active,
                            (rank * slot_bytes) as u64,
                            &cache.chunks[shard],
                            off,
                            slot_bytes as u64,
                        );
                    }
                }
                Ok(())
            }
            Err(error) => Err(error),
        }
    };
    if let Err(error) = stage_result {
        cache.invalidate();
        return Err(error);
    }
    if cache_enabled && miss_count > 0 {
        cache.uploads += miss_count as u64;
        cache.uploaded_bytes += miss_count as u64 * slot_bytes as u64;
    }
    rb.experts_gate_up(
        meta.gate.kind,
        active,
        meta.gate.rows_per_expert,
        meta.gate.cols,
        0,
        meta.up_off_words,
        shared.slot_words,
        cfg.clamp_exp[layer],
        top_k,
        so.normed,
        so.exp_h,
    );
    rb.experts_down(
        meta.down.kind,
        active,
        meta.down.rows_per_expert,
        meta.down.cols,
        meta.down_off_words,
        shared.slot_words,
        top_k,
        so.exp_h,
        so.exp_down,
        cfg.moe.ff as u32,
    );
    combine_experts(&mut rb, scratch, so, top_k);
    let submit = rb.submit();
    if let Err(error) = submit {
        cache.invalidate();
        return Err(error);
    }
    Ok(())
}

/// Add the shared expert and `count` weighted expert outputs to the residual
/// streams.
fn combine_experts(
    batch: &mut Batch<'_>,
    scratch: &wgpu::Buffer,
    so: ScratchOffsets,
    count: usize,
) {
    let hidden = batch.shared.cfg.n_embd;
    let d = &batch.shared.dummy;
    let p = OpParams::new()
        .n(hidden)
        .a(count as u32)
        .at(0, so.shared_out)
        .at(1, so.exp_down)
        .at(2, so.top_w)
        .at(3, so.ffn_out);
    batch.ops(
        "moe_combine",
        p,
        [scratch, scratch, scratch, scratch, d, d, d, d],
        (grid_ceil(hidden, 256), 1),
    );
    batch.hc_combine(so, so.ffn_out);
}

/// Router selection and expert input of one MoE layer.
struct RoutedInputs {
    ids: Vec<u32>,
    weights: Vec<f32>,
    x: Vec<f32>,
}

/// Evaluate the routed experts of one layer: VRAM-cached experts on the GPU,
/// the others on the CPU from the host tier. Returns the batch that adds their
/// weighted sum to the residual streams.
fn hybrid_experts<'a>(
    shared: &'a Glm5NextGpuShared,
    host: &HostExperts,
    scratch: &'a wgpu::Buffer,
    gpu_id: u64,
    so: ScratchOffsets,
    layer: usize,
    inputs: &RoutedInputs,
    exec: &mut HostExec,
) -> Result<Batch<'a>, EngineError> {
    let cfg = &shared.cfg;
    let hidden = cfg.n_embd;
    let meta = shared.expert_metas[layer].as_ref().ok_or_else(|| {
        EngineError::Inference(format!("missing routed-expert metadata for layer {layer}"))
    })?;
    host.touch(layer, &inputs.ids);
    let mut weights: Vec<f32> = Vec::with_capacity(inputs.ids.len());
    let mut routes: Vec<RoutedExpert> = Vec::with_capacity(inputs.ids.len());
    {
        let mut cache = shared
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut batch = Batch::new(shared, gpu_id, scratch);
        for (&expert, &weight) in inputs.ids.iter().zip(&inputs.weights) {
            let Some(slot) = cache.touch((layer, expert as usize)) else {
                exec.computed
                    .push((layer * cfg.moe.experts) as u32 + expert);
                routes.push(RoutedExpert {
                    token: 0,
                    expert,
                    weight,
                });
                continue;
            };
            let (shard, offset) = cache.slot_location(slot);
            let base = (offset / 4) as u32;
            let rank = weights.len();
            let act = so.exp_h + (rank * cfg.moe.ff) as u32;
            batch.experts_gate_up(
                meta.gate.kind,
                &cache.chunks[shard],
                meta.gate.rows_per_expert,
                meta.gate.cols,
                base,
                meta.up_off_words,
                shared.slot_words,
                cfg.clamp_exp[layer],
                1,
                so.normed,
                act,
            );
            batch.experts_down(
                meta.down.kind,
                &cache.chunks[shard],
                meta.down.rows_per_expert,
                meta.down.cols,
                base + meta.down_off_words,
                shared.slot_words,
                1,
                act,
                so.exp_down + (rank * hidden) as u32,
                cfg.moe.ff as u32,
            );
            weights.push(weight);
        }
        if !weights.is_empty() {
            batch.submit()?;
        }
    }
    if !routes.is_empty() {
        exec.out.resize(hidden, 0.0);
        host.evaluate(layer, &inputs.x, &routes, &mut exec.out, &mut exec.scratch)?;
        // The CPU sum joins the combine as one more unit-weight expert.
        shared.queue.write_buffer(
            scratch,
            (so.exp_down as u64 + (weights.len() * hidden) as u64) * 4,
            bytemuck::cast_slice(&exec.out),
        );
        weights.push(1.0);
    }
    shared
        .queue
        .write_buffer(scratch, so.top_w as u64 * 4, bytemuck::cast_slice(&weights));
    let mut batch = Batch::new(shared, gpu_id, scratch);
    combine_experts(&mut batch, scratch, so, weights.len());
    Ok(batch)
}

/// Per-runner buffers of the CPU-evaluated experts.
#[derive(Default)]
struct HostExec {
    /// Keys the current pass evaluated on the CPU.
    computed: Vec<u32>,
    out: Vec<f32>,
    scratch: EvalScratch,
}

/// The VRAM expert cache as the target of host-tier promotions.
struct CachedExperts<'a> {
    shared: &'a Glm5NextGpuShared,
    cache: &'a mut ExpertCache,
}

impl CachedExperts<'_> {
    fn key(&self, key: u32) -> ExpertKey {
        let experts = self.shared.cfg.moe.experts;
        (key as usize / experts, key as usize % experts)
    }
}

impl VramExperts for CachedExperts<'_> {
    fn slot_bytes(&self) -> u64 {
        self.cache.slot_bytes as u64
    }

    fn free_slots(&self) -> usize {
        self.cache.free_slots()
    }

    fn cached_keys(&self) -> Vec<u32> {
        let experts = self.shared.cfg.moe.experts;
        self.cache
            .map
            .keys()
            .map(|&(layer, expert)| (layer * experts + expert) as u32)
            .collect()
    }

    fn evict(&mut self, key: u32) {
        let key = self.key(key);
        self.cache.evict(key);
    }

    fn upload(&mut self, key: u32, layer: usize, view: ExpertView<'_>) -> Result<(), EngineError> {
        let meta = self.shared.expert_metas[layer].as_ref().ok_or_else(|| {
            EngineError::Inference(format!("missing routed-expert metadata for layer {layer}"))
        })?;
        let key = self.key(key);
        let slot = self.cache.insert(key);
        let (shard, offset) = self.cache.slot_location(slot);
        let packed = std::num::NonZeroU64::new(meta.slot_bytes as u64)
            .and_then(|size| {
                self.shared
                    .queue
                    .write_buffer_with(&self.cache.chunks[shard], offset, size)
            })
            .ok_or_else(|| {
                EngineError::Inference("glm5-next gpu: cannot stage an expert upload".into())
            })
            .and_then(|mut target| pack_expert_view(meta, view, &mut target));
        if packed.is_err() {
            self.cache.evict(key);
            return packed;
        }
        self.cache.uploads += 1;
        self.cache.uploaded_bytes += meta.slot_bytes as u64;
        Ok(())
    }
}

impl InVram for Glm5NextGpuRunner {
    fn gpu(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.shared.device, &self.shared.queue)
    }

    fn rows(&self) -> Vec<Rows<'_>> {
        let cfg = &self.shared.cfg;
        let latent = cfg.mla.kv_lora as u64 * 2;
        let keys = cfg.indexer.dim as u64 * 2;
        self.positions
            .layers
            .iter()
            .flat_map(|cache| {
                [
                    Rows::new(&cache.latent, latent),
                    Rows::of_groups(&cache.idx_keys, keys, cfg.indexer.kpool),
                ]
            })
            .collect()
    }

    fn state(&self, _pos: usize, _marks: Marks) -> Vec<(&wgpu::Buffer, u64)> {
        vec![(&self.state, self.state.size())]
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

/// GPU/hybrid runner for one sequence slot of GLM-5.3-Flash.
pub struct Glm5NextGpuRunner {
    shared: Arc<Glm5NextGpuShared>,
    gpu_id: u64,
    capacity: usize,
    pos: usize,
    tokens: Vec<u32>,
    logits: Vec<f32>,
    scratch: wgpu::Buffer,
    state: wgpu::Buffer,
    checkpoints: Checkpoints,
    /// Position at which the next long prompt leaves a checkpoint.
    mark: Option<usize>,
    positions: PositionBuffers,
    active_experts: wgpu::Buffer,
    router_rb: wgpu::Buffer,
    logits_rb: wgpu::Buffer,
    stack_rb: wgpu::Buffer,
    staging: Vec<u8>,
    host_exec: HostExec,
    fail_next_readback: Cell<bool>,
    fail_next_gpu_op: Cell<bool>,
    images: PromptImages,
}

impl Drop for Glm5NextGpuRunner {
    fn drop(&mut self) {
        self.shared.purge_runner_bind_groups(self.gpu_id);
    }
}

impl Glm5NextGpuRunner {
    pub fn from_shared(
        shared: Arc<Glm5NextGpuShared>,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "glm5-next context capacity must be positive".into(),
            ));
        }
        if capacity > shared.capacity {
            return Err(EngineError::Inference(format!(
                "glm5-next gpu: runner capacity {capacity} exceeds the shared model capacity {} accounted for by the VRAM budget; start with that capacity and call `resize`",
                shared.capacity
            )));
        }
        let cfg = shared.cfg.clone();
        let device = &shared.device;
        let limits = device.limits();
        let max_buffer_bytes = limits.max_buffer_size;
        let max_storage_bind = limits.max_storage_buffer_binding_size as u64;
        let state_words = shared.state_words;
        let scratch_bytes = shared.scratch.total_words as u64 * 4;
        let active_bytes = shared.layout_info.active_expert_bytes_per_slot;
        storage_limit_error(
            "per-slot GPU state buffer",
            state_words * 4,
            max_buffer_bytes,
            max_storage_bind,
        )?;
        storage_limit_error(
            "activation scratch/logits arena",
            scratch_bytes,
            max_buffer_bytes,
            max_storage_bind,
        )?;
        if active_bytes > 0 {
            storage_limit_error(
                "active routed-expert staging buffer",
                active_bytes,
                max_buffer_bytes,
                max_storage_bind,
            )?;
        }
        let top_k = cfg.moe.used.max(1);
        let width = cfg.hc_width();
        let mut scopes = DeviceErrorScopes::new(device);
        let scratch = storage_rw(device, "loki-glm5-scratch", scratch_bytes);
        let state = storage_rw(device, "loki-glm5-state", state_words * 4);
        let bytes = PositionBytes::new(&cfg, capacity, shared.gpu_layers);
        let positions = PositionBuffers::in_vram(device, &bytes);
        let active_experts = storage_rw(device, "loki-glm5-active-experts", active_bytes);
        let router_rb = readback_buffer(
            device,
            "loki-glm5-router-rb",
            top_k.max(cfg.moe.experts + cfg.n_embd),
        );
        let logits_rb = readback_buffer(device, "loki-glm5-logits-rb", cfg.n_vocab);
        let stack_rb = readback_buffer(
            device,
            "loki-glm5-stack-rb",
            if shared.gpu_layers == cfg.text_layers {
                4
            } else {
                width
            },
        );
        let _ = device.poll(wgpu::Maintain::Wait);
        if let Err(errors) = scopes.check() {
            if errors.oom.is_some() {
                return Err(EngineError::UnsupportedFeature(format!(
                    "glm5-next gpu: GPU VRAM allocation failed while creating runner state ({}); lower --ctx-size / slots or use --device cpu",
                    scope_failure(errors, "runner state allocation")
                )));
            }
            return Err(scope_failure(errors, "allocating runner state"));
        }
        drop(scopes);
        // Only the streaming path packs experts into the staging arena.
        let staging =
            if shared.host.is_none() && shared.layout_info.active_expert_bytes_per_slot > 0 {
                crate::host_cache::try_zeroed_bytes(
                    top_k * shared.slot_bytes,
                    "glm5-next expert staging",
                )
                .map_err(|e| EngineError::Inference(format!("glm5-next gpu: {e}")))?
            } else {
                Vec::new()
            };
        let mut runner = Self {
            gpu_id: NEXT_RUNNER_ID.fetch_add(1, Ordering::Relaxed),
            shared,
            capacity,
            pos: 0,
            tokens: Vec::new(),
            logits: vec![0.0f32; cfg.n_vocab],
            scratch,
            state,
            checkpoints: Checkpoints::default(),
            mark: None,
            positions,
            active_experts,
            router_rb,
            logits_rb,
            stack_rb,
            staging,
            host_exec: HostExec::default(),
            fail_next_readback: Cell::new(false),
            fail_next_gpu_op: Cell::new(false),
            images: PromptImages::default(),
        };
        if let Err(error) = runner.reset_state_gpu() {
            return Err(error);
        }
        Ok(runner)
    }

    pub fn inject_readback_failure(&mut self) {
        self.fail_next_readback.set(true);
    }

    /// Test hook: inject an invalid command-buffer copy into the next GPU
    /// submission so the error scope / reset path is exercised.
    #[doc(hidden)]
    pub fn inject_gpu_validation_failure(&mut self) {
        self.fail_next_gpu_op.set(true);
    }

    pub fn reset(&mut self) {
        let _ = self.reset_state_gpu();
        self.images = PromptImages::default();
    }

    fn reset_state_gpu(&mut self) -> Result<(), EngineError> {
        self.checkpoints.forget_after(0);
        let shared = Arc::clone(&self.shared);
        let op_guard = shared
            .device_op_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let scopes = DeviceErrorScopes::new(&shared.device);
        let result = (|| -> Result<(), EngineError> {
            let mut batch = Batch::new(&shared, self.gpu_id, &self.scratch);
            let words = shared.state_words;
            if words > 0 {
                let n = u32::try_from(words).map_err(|_| {
                    EngineError::Inference("glm5-next gpu: state buffer exceeds u32 words".into())
                })?;
                let grid_x = (n.div_ceil(256)).min(1024).max(1);
                let stride = grid_x * 256;
                let p = OpParams::new().n(words as usize).a(stride).off(0, 0);
                batch.ops(
                    "zero_f32",
                    p,
                    [
                        &self.state,
                        &shared.dummy,
                        &shared.dummy,
                        &shared.dummy,
                        &shared.dummy,
                        &shared.dummy,
                        &shared.dummy,
                        &shared.dummy,
                    ],
                    (grid_x, 1),
                );
            }
            batch.submit()?;
            self.pos = 0;
            self.tokens.clear();
            self.host_exec.computed.clear();
            Ok(())
        })();
        let scope_result = scopes.finish();
        drop(op_guard);
        match result {
            Err(error) => Err(error),
            Ok(()) => match scope_result {
                Ok(()) => Ok(()),
                Err(errors) => Err(scope_failure(errors, "GPU state reset")),
            },
        }
    }

    pub fn config(&self) -> &Glm5NextConfig {
        &self.shared.cfg
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn kv_type(&self) -> crate::config::KvCacheType {
        crate::config::KvCacheType::F16
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f16"
    }

    pub fn kv_bytes(&self) -> usize {
        self.state_bytes_at(self.capacity)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        let shared = &self.shared;
        let bytes = PositionBytes::new(&shared.cfg, capacity, shared.gpu_layers);
        (shared.state_words * 4).saturating_add(bytes.total()) as usize
    }

    /// Make room for `capacity` positions, keeping the current sequence. More
    /// positions than reserved at load time live in host memory.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity == self.capacity || capacity < self.pos {
            return Ok(());
        }
        let shared = Arc::clone(&self.shared);
        let bytes = PositionBytes::new(&shared.cfg, capacity, shared.gpu_layers);
        let placement = if capacity <= shared.capacity {
            Placement::Vram
        } else {
            Placement::Host
        };
        let old = self.capacity;
        // While shrinking, some buffers may already be small.
        self.capacity = old.min(capacity);
        let _ops = shared
            .device_op_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Bind groups are found by the address of their buffers and keep the
        // replaced ones alive.
        shared.purge_runner_bind_groups(self.gpu_id);
        let resize = Resize::begin(&shared.device, &shared.queue);
        self.positions
            .resize(&resize, &shared.cfg, &bytes, self.pos, placement)?;
        self.capacity = capacity;
        Ok(())
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn gpu_layout(&self) -> Glm5NextGpuLayout {
        self.shared.layout_info.clone()
    }

    pub fn expert_cache_stats(&self) -> Glm5NextExpertCacheStats {
        self.shared.cache_stats()
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        let cfg = &self.shared.cfg;
        if self.shared.gpu_layers != cfg.text_layers {
            return Err(EngineError::Inference(
                "glm5-next gpu: GPU prefix runner has a CPU tail; use Glm5NextHybridRunner".into(),
            ));
        }
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "glm5-next position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if let Err(error) = self.forward_inner(token, pos, true, false) {
            self.reset();
            return Err(error);
        }
        Ok(&self.logits)
    }

    /// Run the GPU prefix (embedding + GPU layers) for one token and return
    /// the 4-stream residual stack for the CPU tail.
    pub fn forward_prefix_stack(
        &mut self,
        token: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let cfg = &self.shared.cfg;
        if self.shared.gpu_layers == cfg.text_layers {
            return Err(EngineError::Inference(
                "glm5-next gpu: full-GPU runner has no CPU tail".into(),
            ));
        }
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "glm5-next position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        match self.forward_inner(token, pos, false, true) {
            Ok(Some(stack)) => Ok(stack),
            Ok(None) => Err(EngineError::Inference(
                "glm5-next gpu: prefix forward did not return a residual stack".into(),
            )),
            Err(error) => {
                self.reset();
                Err(error)
            }
        }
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
                "glm5-next images need a prompt that starts at position 0".into(),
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
        let cfg = &self.shared.cfg;
        if need_last_logits && self.shared.gpu_layers != cfg.text_layers {
            return Err(EngineError::Inference(
                "glm5-next gpu: hybrid prefix prefill cannot produce logits".into(),
            ));
        }
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "glm5-next position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(EngineError::Inference(
                    "glm5-next prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("glm5-next position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        if tokens.len() >= prefill::MIN_TOKENS && self.long_chunk_tokens().is_some() {
            if let Some(result) = self.prefill_long(tokens, need_last_logits) {
                if result.is_err() {
                    self.reset();
                }
                return result;
            }
        }
        for (i, &token) in tokens.iter().enumerate() {
            let want = need_last_logits && i + 1 == tokens.len();
            if let Err(error) = self.forward_inner(token, start_pos + i, want, false) {
                self.reset();
                return Err(error);
            }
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
                "glm5-next rewind position {pos} exceeds current position {}",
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
                    "glm5-next rewind prefix of {pos} tokens is unavailable"
                ))
            })?
            .to_vec();
        let mut images = self.images.clone();
        images.truncate(pos);
        let start = self.wind_back(pos)?;
        self.images = images;
        for (i, &token) in prefix.iter().enumerate().skip(start) {
            if let Err(error) = self.forward_inner(token, i, false, false) {
                self.reset();
                return Err(error);
            }
        }
        Ok(())
    }

    /// Keep a copy of the state at this position, so that [`Self::wind_back`] can
    /// return to it.
    pub fn checkpoint(&mut self) {
        let shared = Arc::clone(&self.shared);
        let _ops = shared
            .device_op_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.checkpoints.save(
            &shared.device,
            &shared.queue,
            self.pos,
            &[&self.state],
            Marks::default(),
        );
    }

    /// Go back to `pos` or, if its state is gone, to the last checkpoint before
    /// it, or to the start. Returns the position reached.
    pub fn wind_back(&mut self, pos: usize) -> Result<usize, EngineError> {
        if pos >= self.pos {
            return Ok(self.pos);
        }
        let shared = &self.shared;
        let restored = self
            .checkpoints
            .restore(&shared.device, &shared.queue, pos, &[&self.state]);
        let Some((reached, _)) = restored else {
            self.reset_state_gpu()?;
            self.images = PromptImages::default();
            return Ok(0);
        };
        self.pos = reached;
        self.tokens.truncate(reached);
        self.images.truncate(pos);
        Ok(reached)
    }

    fn forward_inner(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
        want_stack: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let op_guard = shared
            .device_op_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let scopes = DeviceErrorScopes::new(&shared.device);
        let result = self.forward_inner_unscoped(token, pos, need_logits, want_stack);
        let scope_result = scopes.finish();
        drop(op_guard);
        match result {
            Err(error) => Err(error),
            Ok(value) => match scope_result {
                Ok(()) => Ok(value),
                Err(errors) => Err(scope_failure(errors, "GPU forward")),
            },
        }
    }

    fn forward_inner_unscoped(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
        want_stack: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        if token as usize >= cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "glm5-next position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        let so = shared.scratch;
        let hidden = cfg.n_embd;
        let width = cfg.hc_width();
        let full_gpu = shared.gpu_layers == cfg.text_layers;
        let scratch = &self.scratch;
        let state = &self.state;
        let active = &self.active_experts;
        if let Some(host) = &shared.host {
            host.begin_pass();
        }
        self.host_exec.computed.clear();
        let _awake = shared.awake.as_ref().map(GpuKeepAwake::hold);
        let mut batch = Batch::new(&shared, self.gpu_id, scratch);
        if self.fail_next_gpu_op.replace(false) {
            batch.copy_before(scratch, 0, scratch, 0, scratch.size().saturating_add(4));
        }
        batch.embed(self.images.row(pos), token, so);
        let mut out_stack: Option<Vec<f32>> = None;
        for layer in 0..shared.gpu_layers {
            batch.layer(layer, state, &self.positions, pos, so)?;
            if let Some(moe) = &shared.layers[layer].moe {
                batch.submit()?;
                if self.fail_next_readback.replace(false) {
                    return Err(EngineError::Inference(
                        "glm5-next gpu: injected router-index readback failure".into(),
                    ));
                }
                if let Some(host) = &shared.host {
                    let words = read_regions(
                        &shared.device,
                        &shared.queue,
                        scratch,
                        &[(so.router_logits, cfg.moe.experts), (so.normed, hidden)],
                        &self.router_rb,
                    )?;
                    let (logits, x) =
                        bytemuck::cast_slice::<u32, f32>(&words).split_at(cfg.moe.experts);
                    let (experts, weights) = moe_route(
                        logits,
                        &moe.router_bias_values,
                        cfg.moe.used.max(1),
                        cfg.moe.scale,
                        cfg.moe.weights_norm,
                    );
                    let inputs = RoutedInputs {
                        ids: experts.iter().map(|&expert| expert as u32).collect(),
                        weights,
                        x: x.to_vec(),
                    };
                    batch = hybrid_experts(
                        &shared,
                        host,
                        scratch,
                        self.gpu_id,
                        so,
                        layer,
                        &inputs,
                        &mut self.host_exec,
                    )?;
                    continue;
                }
                let ids = read_words_from_inner(
                    &shared.device,
                    &shared.queue,
                    scratch,
                    so.top_idx,
                    cfg.moe.used.max(1),
                    &self.router_rb,
                )?;
                let meta = shared.expert_metas[layer].as_ref().ok_or_else(|| {
                    EngineError::Inference(format!(
                        "missing routed-expert metadata for layer {layer}"
                    ))
                })?;
                stage_and_encode_experts(
                    &shared,
                    scratch,
                    active,
                    self.gpu_id,
                    &mut self.staging,
                    so,
                    layer,
                    meta,
                    &ids,
                )?;
                batch = Batch::new(&shared, self.gpu_id, scratch);
            }
        }
        if want_stack {
            batch.submit()?;
            if self.fail_next_readback.replace(false) {
                return Err(EngineError::Inference(
                    "glm5-next gpu: injected stack readback failure".into(),
                ));
            }
            let stack = read_f32_from_inner(
                &shared.device,
                &shared.queue,
                scratch,
                so.stack,
                width,
                &self.stack_rb,
            )?;
            out_stack = Some(stack);
        } else if need_logits {
            if !full_gpu {
                return Err(EngineError::Inference(
                    "glm5-next gpu: hybrid prefix cannot produce logits".into(),
                ));
            }
            batch.output(so)?;
            batch.submit()?;
            if self.fail_next_readback.replace(false) {
                return Err(EngineError::Inference(
                    "glm5-next gpu: injected logits readback failure".into(),
                ));
            }
            let logits = read_f32_from_inner(
                &shared.device,
                &shared.queue,
                scratch,
                so.logits,
                cfg.n_vocab,
                &self.logits_rb,
            )?;
            self.logits = logits;
        } else {
            batch.submit()?;
        }
        self.pos = pos + 1;
        self.tokens.push(token);
        if let Some(host) = &shared.host {
            let mut cache = shared
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            host.promote(
                &self.host_exec.computed,
                &mut CachedExperts {
                    shared: &shared,
                    cache: &mut cache,
                },
            )?;
        }
        Ok(out_stack)
    }
}

/// Hybrid GLM-5.3-Flash runner: GPU executes layers `0..gpu_layers` from the
/// embedding and returns the 4-stream residual stack; the CPU tail executes
/// layers `gpu_layers..45` plus the output head with the unchanged CPU kernels.
pub struct Glm5NextHybridRunner {
    shared: Arc<Glm5NextGpuShared>,
    gpu: Glm5NextGpuRunner,
    cpu: Glm5NextCpuTailRunner,
    capacity: usize,
    pos: usize,
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

impl Glm5NextHybridRunner {
    /// Copies of the conversation.
    pub(crate) fn keeps<R>(&mut self, then: impl FnOnce(&mut dyn Keeps) -> R) -> R {
        let result = then(&mut Both(
            &mut Vram(&mut self.gpu),
            &mut Memory(&mut self.cpu),
        ));
        self.pos = self.gpu.pos;
        self.tokens.clone_from(&self.gpu.tokens);
        result
    }

    pub fn new(shared: Arc<Glm5NextGpuShared>, capacity: usize) -> Result<Self, EngineError> {
        let cfg = shared.cfg.clone();
        let gpu = Glm5NextGpuRunner::from_shared(Arc::clone(&shared), capacity)?;
        let cpu = Glm5NextCpuTailRunner::new(
            Arc::clone(&shared.gguf),
            cfg.clone(),
            capacity,
            shared.gpu_layers,
        )?;
        Ok(Self {
            shared,
            gpu,
            cpu,
            capacity,
            pos: 0,
            tokens: Vec::new(),
            logits: vec![0.0f32; cfg.n_vocab],
        })
    }

    pub fn reset(&mut self) {
        self.gpu.reset();
        self.cpu.reset();
        self.pos = 0;
        self.tokens.clear();
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn config(&self) -> &Glm5NextConfig {
        &self.shared.cfg
    }

    pub fn kv_type(&self) -> crate::config::KvCacheType {
        crate::config::KvCacheType::F16
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f16"
    }

    pub fn kv_bytes(&self) -> usize {
        self.state_bytes_at(self.capacity)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        self.gpu
            .state_bytes_at(capacity)
            .saturating_add(self.cpu.state_bytes_at(capacity))
    }

    /// Make room for `capacity` positions, keeping the current sequence.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity == self.capacity || capacity < self.pos {
            return Ok(());
        }
        self.capacity = self.capacity.min(capacity);
        self.cpu.resize(capacity)?;
        self.gpu.resize(capacity)?;
        self.capacity = capacity;
        Ok(())
    }

    /// Per-slot GPU-prefix state bytes at the runner capacity.
    pub fn gpu_state_bytes(&self) -> usize {
        self.gpu.state_bytes_at(self.capacity)
    }

    /// Per-slot host CPU-tail state bytes at the runner capacity.
    pub fn cpu_state_bytes(&self) -> usize {
        self.cpu.state_bytes_at(self.capacity)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn gpu_layout(&self) -> Glm5NextGpuLayout {
        self.shared.layout_info.clone()
    }

    pub fn expert_cache_stats(&self) -> Glm5NextExpertCacheStats {
        self.shared.cache_stats()
    }

    pub fn inject_readback_failure(&mut self) {
        self.gpu.inject_readback_failure();
    }

    #[doc(hidden)]
    pub fn inject_gpu_validation_failure(&mut self) {
        self.gpu.inject_gpu_validation_failure();
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "glm5-next position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        let result = (|| -> Result<(), EngineError> {
            let stack = self.gpu.forward_prefix_stack(token, pos)?;
            let mut stack = stack;
            self.cpu.forward_stack(&mut stack, pos, true)?;
            self.logits.clear();
            self.logits.extend_from_slice(self.cpu.logits());
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.pos = pos + 1;
                self.tokens.push(token);
                Ok(&self.logits)
            }
            Err(error) => {
                self.reset();
                Err(error)
            }
        }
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
                "glm5-next images need a prompt that starts at position 0".into(),
            ));
        }
        self.gpu.images = PromptImages::new(embeds, &[], self.shared.cfg.n_embd)?;
        self.prefill_batch(tokens, start_pos, need_last_logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "glm5-next position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(EngineError::Inference(
                    "glm5-next prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("glm5-next position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        let mut last = None;
        for (i, &token) in tokens.iter().enumerate() {
            let pos = start_pos + i;
            let result = (|| -> Result<(), EngineError> {
                let mut stack = self.gpu.forward_prefix_stack(token, pos)?;
                let want = need_last_logits && i + 1 == tokens.len();
                self.cpu.forward_stack(&mut stack, pos, want)?;
                if want {
                    self.logits.clear();
                    self.logits.extend_from_slice(self.cpu.logits());
                }
                Ok(())
            })();
            if let Err(error) = result {
                self.reset();
                return Err(error);
            }
            self.pos = pos + 1;
            self.tokens.push(token);
            if need_last_logits && i + 1 == tokens.len() {
                last = Some(self.logits.clone());
            }
        }
        Ok(last)
    }

    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Inference(format!(
                "glm5-next rewind position {pos} exceeds current position {}",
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
                    "glm5-next rewind prefix of {pos} tokens is unavailable"
                ))
            })?
            .to_vec();
        let mut images = std::mem::take(&mut self.gpu.images);
        images.truncate(pos);
        self.reset();
        self.gpu.images = images;
        for (i, &token) in prefix.iter().enumerate() {
            if let Err(error) = self.forward_token(token, i) {
                self.reset();
                return Err(error);
            }
        }
        Ok(())
    }
}

/// Build the `Glm5NextSummary` with GPU layout attached.
pub fn glm5_summary_with_gpu(cfg: &Glm5NextConfig, layout: Glm5NextGpuLayout) -> Glm5NextSummary {
    let mut summary = cfg.summary();
    summary.gpu = Some(layout);
    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm5_next::ops;

    struct TestGpu {
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        bgl: wgpu::BindGroupLayout,
        layout: wgpu::PipelineLayout,
        ops_module: wgpu::ShaderModule,
        gemv_module: wgpu::ShaderModule,
        dummy: wgpu::Buffer,
        stride: u64,
    }

    impl TestGpu {
        fn new(skip_label: &str) -> Option<Self> {
            if !gpu_available() {
                eprintln!("skipping {skip_label}: no non-CPU GPU adapter");
                return None;
            }
            let (_adapter, device, queue) = match create_gpu_device() {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("skipping {skip_label}: {e}");
                    return None;
                }
            };
            let mut bgl_entries: Vec<wgpu::BindGroupLayoutEntry> = Vec::with_capacity(9);
            bgl_entries.push(wgpu::BindGroupLayoutEntry {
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
                label: Some("loki-glm5-test-bgl"),
                entries: &bgl_entries,
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("loki-glm5-test-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let ops_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("loki-glm5-test-ops"),
                source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glm5_ops.wgsl").into()),
            });
            let gemv_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("loki-glm5-test-gemv"),
                source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glm5_gemv.wgsl").into()),
            });
            let dummy = storage_init(&device, "loki-glm5-test-dummy", &[0u8; 16]);
            let min_align = device.limits().min_uniform_buffer_offset_alignment as u64;
            let stride = (min_align.max(256) + 255) / 256 * 256;
            Some(Self {
                device,
                queue,
                bgl,
                layout,
                ops_module,
                gemv_module,
                dummy,
                stride,
            })
        }

        fn run(
            &self,
            module: &wgpu::ShaderModule,
            entry: &'static str,
            uniform_words: &[u32],
            bufs: [&wgpu::Buffer; 8],
            grid: (u32, u32),
        ) {
            let mut bytes = vec![0u8; self.stride as usize];
            let src = bytemuck::cast_slice(uniform_words);
            bytes[..src.len()].copy_from_slice(src);
            let ubuf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("loki-glm5-test-u"),
                    contents: &bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let mut entries = Vec::with_capacity(9);
            entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            });
            for (i, b) in bufs.iter().enumerate() {
                entries.push(wgpu::BindGroupEntry {
                    binding: i as u32 + 1,
                    resource: b.as_entire_binding(),
                });
            }
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("loki-glm5-test-bg"),
                layout: &self.bgl,
                entries: &entries,
            });
            let pipe = make_pipe(&self.device, &self.layout, module, entry);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-glm5-test-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-glm5-test-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(grid.0, grid.1, 1);
            }
            self.queue.submit(Some(encoder.finish()));
        }

        fn ops(
            &self,
            entry: &'static str,
            p: OpParams,
            bufs: [&wgpu::Buffer; 8],
            grid: (u32, u32),
        ) {
            self.run(&self.ops_module, entry, &p.0, bufs, grid);
        }

        fn gemv(
            &self,
            entry: &'static str,
            p: GemvParams,
            bufs: [&wgpu::Buffer; 8],
            grid: (u32, u32),
        ) {
            self.run(&self.gemv_module, entry, &p.0, bufs, grid);
        }

        fn read(&self, src: &wgpu::Buffer, word_off: u32, count: usize) -> Vec<u32> {
            let rb = readback_buffer(&self.device, "loki-glm5-test-rb", count);
            read_words_from(&self.device, &self.queue, src, word_off, count, &rb).unwrap()
        }

        fn read_f32(&self, src: &wgpu::Buffer, word_off: u32, count: usize) -> Vec<f32> {
            self.read(src, word_off, count)
                .into_iter()
                .map(f32::from_bits)
                .collect()
        }
    }

    fn write_words(buffer: &wgpu::Buffer, queue: &wgpu::Queue, words: &[u32]) {
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(words));
    }

    fn f32_words(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*state >> 40) as f32) / 16_777_216.0;
        u * 2.0 - 1.0
    }

    #[test]
    fn gpu_hc_plan_matches_cpu_sinkhorn() {
        let Some(t) = TestGpu::new("gpu_hc_plan_matches_cpu_sinkhorn") else {
            return;
        };
        let mut state = 7u64;
        let proj: Vec<f32> = (0..24).map(|_| lcg(&mut state) * 2.0).collect();
        let base: Vec<f32> = (0..24).map(|_| lcg(&mut state) * 0.5).collect();
        let scale = [0.7f32, 1.1, 0.4];
        let want = ops::hc_plan(&proj, &base, &scale, 1e-6, 20);
        let b0 = storage_rw(&t.device, "hc0", 128 * 4);
        let b1 = storage_rw(&t.device, "hc1", 64 * 4);
        let mut w0 = vec![0u32; 128];
        w0[..24].copy_from_slice(&f32_words(&proj));
        let mut w1 = vec![0u32; 64];
        w1[..24].copy_from_slice(&f32_words(&base));
        w1[24..27].copy_from_slice(&f32_words(&scale));
        write_words(&b0, &t.queue, &w0);
        write_words(&b1, &t.queue, &w1);
        let d = &t.dummy;
        let p = OpParams::new()
            .a(20)
            .f0(1e-6)
            .off(0, 0)
            .off(1, 0)
            .off(2, 24)
            .off(3, 32)
            .off(4, 36)
            .off(5, 40);
        t.ops("hc_plan", p, [&b0, &b1, d, d, d, d, d, d], (1, 1));
        let got = t.read_f32(&b0, 32, 24);
        for s in 0..4 {
            assert!((got[s] - want.pre[s]).abs() < 1e-5, "pre {s}");
            assert!((got[4 + s] - want.post[s]).abs() < 1e-5, "post {s}");
        }
        for r in 0..4 {
            for c in 0..4 {
                let g = got[8 + r * 4 + c];
                let e = want.comb[r][c];
                assert!((g - e).abs() < 1e-5, "comb {r},{c}: {g} vs {e}");
            }
        }
    }

    #[test]
    fn gpu_kda_delta_and_decay_match_cpu() {
        let Some(t) = TestGpu::new("gpu_kda_delta_and_decay_match_cpu") else {
            return;
        };
        let heads = 2usize;
        let dim = 8usize;
        let total = heads * dim;
        let mut state = 11u64;
        let q: Vec<f32> = (0..total).map(|_| lcg(&mut state) * 0.5).collect();
        let k: Vec<f32> = (0..total).map(|_| lcg(&mut state) * 0.5).collect();
        let v: Vec<f32> = (0..total).map(|_| lcg(&mut state) * 0.5).collect();
        let g: Vec<f32> = (0..total)
            .map(|_| -0.2 - lcg(&mut state).abs() * 0.5)
            .collect();
        let beta_raw: Vec<f32> = (0..heads).map(|_| lcg(&mut state) * 2.0).collect();
        let init_state: Vec<f32> = (0..heads * dim * dim)
            .map(|_| lcg(&mut state) * 0.1)
            .collect();
        let beta: Vec<f32> = beta_raw.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
        let mut cpu_state = init_state.clone();
        let mut cpu_out = vec![0.0f32; total];
        ops::kda_step(
            &q,
            &k,
            &v,
            &g,
            &beta,
            &mut cpu_state,
            &mut cpu_out,
            heads,
            dim,
        );
        // Scratch B0 layout: q off0=0, k off1=dim, v off2=2*dim,
        // decay off3=3*dim, beta_raw off4=4*dim, out off5=5*dim.
        let mut scratch = vec![0u32; 6 * total + 16];
        scratch[0..total].copy_from_slice(&f32_words(&q));
        scratch[total..2 * total].copy_from_slice(&f32_words(&k));
        scratch[2 * total..3 * total].copy_from_slice(&f32_words(&v));
        let decay: Vec<f32> = g.iter().map(|&x| x.exp()).collect();
        scratch[3 * total..4 * total].copy_from_slice(&f32_words(&decay));
        scratch[4 * total..4 * total + heads].copy_from_slice(&f32_words(&beta_raw));
        let b0 = storage_rw(&t.device, "kda-scratch", scratch.len() as u64 * 4);
        let b1 = storage_rw(&t.device, "kda-state", cpu_state.len() as u64 * 4);
        write_words(&b0, &t.queue, &scratch);
        write_words(&b1, &t.queue, &f32_words(&init_state));
        let d = &t.dummy;
        let p = OpParams::new()
            .n(heads)
            .k(dim)
            .off(0, 0)
            .off(1, total as u32)
            .off(2, 2 * total as u32)
            .off(3, 3 * total as u32)
            .off(4, 4 * total as u32)
            .off(5, 5 * total as u32)
            .off(6, 0);
        t.ops(
            "kda_delta",
            p,
            [&b0, &b1, d, d, d, d, d, d],
            (heads as u32, 1),
        );
        let out = t.read_f32(&b0, 5 * total as u32, total);
        let st = t.read_f32(&b1, 0, cpu_state.len());
        for i in 0..total {
            assert!(
                (out[i] - cpu_out[i]).abs() < 2e-4,
                "kda out {i}: {} vs {}",
                out[i],
                cpu_out[i]
            );
        }
        for i in 0..cpu_state.len() {
            assert!(
                (st[i] - cpu_state[i]).abs() < 2e-4,
                "kda state {i}: {} vs {}",
                st[i],
                cpu_state[i]
            );
        }
        // Decay gate kernel: lower_bound * sigmoid((-a) * (f + dt_bias)).
        let a_neg: Vec<f32> = vec![-0.5, -1.3];
        let f: Vec<f32> = (0..total).map(|_| lcg(&mut state)).collect();
        let dt: Vec<f32> = (0..total).map(|_| lcg(&mut state) * 0.3).collect();
        let mut cpu_g = vec![0.0f32; total];
        ops::kda_decay(&a_neg, &f, &dt, -5.0, &mut cpu_g);
        let mut fb = vec![0u32; total];
        fb.copy_from_slice(&f32_words(&f));
        let mut ab = vec![0u32; total + heads];
        ab[..heads].copy_from_slice(&f32_words(&a_neg));
        ab[heads..heads + total].copy_from_slice(&f32_words(&dt));
        let bf = storage_rw(&t.device, "kda-f", fb.len() as u64 * 4);
        let ba = storage_rw(&t.device, "kda-a", ab.len() as u64 * 4);
        let bo = storage_rw(&t.device, "kda-g", fb.len() as u64 * 4);
        write_words(&bf, &t.queue, &fb);
        write_words(&ba, &t.queue, &ab);
        let p = OpParams::new()
            .n(total)
            .k(dim)
            .a(heads as u32)
            .off(0, 0)
            .off(1, 0)
            .off(2, heads as u32)
            .off(3, 0)
            .f0(-5.0);
        t.ops("kda_gate_decay", p, [&bf, &ba, &bo, d, d, d, d, d], (1, 1));
        let got_g = t.read_f32(&bo, 0, total);
        for i in 0..total {
            let want = cpu_g[i].exp();
            assert!(
                (got_g[i] - want).abs() < 1e-4,
                "decay {i}: {} vs {want}",
                got_g[i]
            );
        }
    }

    #[test]
    fn gpu_mla_attention_matches_cpu_dense_and_sparse() {
        let Some(t) = TestGpu::new("gpu_mla_attention_matches_cpu_dense_and_sparse") else {
            return;
        };
        let heads = 2usize;
        let kv = 16usize;
        let positions = 6usize;
        let mut state = 23u64;
        let q_abs: Vec<f32> = (0..heads * kv).map(|_| lcg(&mut state) * 0.5).collect();
        // The cache holds half floats.
        let halves: Vec<half::f16> = (0..positions * kv)
            .map(|_| half::f16::from_f32(lcg(&mut state) * 0.5))
            .collect();
        let latents: Vec<f32> = halves.iter().map(|v| v.to_f32()).collect();
        let attended: Vec<usize> = vec![0, 2, 3, 5];
        let scale = 1.0 / (16.0f32).sqrt();
        let mut cpu_out = vec![0.0f32; heads * kv];
        ops::mla_attention(&q_abs, &latents, &attended, heads, kv, scale, &mut cpu_out);
        // B0 scratch layout: q_abs off0=0, positions u32 off1=heads*kv, agg
        // off2=heads*kv+8; B1 latents.
        let q_words = heads * kv;
        let mut b0w = vec![0u32; q_words + 8 + q_words];
        b0w[..q_words].copy_from_slice(&f32_words(&q_abs));
        for (j, &p) in attended.iter().enumerate() {
            b0w[q_words + j] = p as u32;
        }
        let b0 = storage_rw(&t.device, "mla-b0", b0w.len() as u64 * 4);
        let b1 = storage_rw(&t.device, "mla-b1", halves.len() as u64 * 2);
        write_words(&b0, &t.queue, &b0w);
        let words: Vec<u32> = halves
            .chunks_exact(2)
            .map(|pair| pair[0].to_bits() as u32 | (pair[1].to_bits() as u32) << 16)
            .collect();
        write_words(&b1, &t.queue, &words);
        let d = &t.dummy;
        let p = OpParams::new()
            .n(attended.len())
            .k(kv)
            .a(heads as u32)
            .c(1)
            .off(0, 0)
            .off(1, q_words as u32)
            .off(2, (q_words + 8) as u32)
            .f0(scale);
        t.ops(
            "mla_attention",
            p,
            [&b0, &b1, d, d, d, d, d, d],
            (heads as u32, 1),
        );
        let got = t.read_f32(&b0, (q_words + 8) as u32, q_words);
        for i in 0..q_words {
            assert!(
                (got[i] - cpu_out[i]).abs() < 1e-5,
                "mla sparse attn {i}: {} vs {}",
                got[i],
                cpu_out[i]
            );
        }
        // Dense direct-position mode over positions 0..4.
        let dense_attended: Vec<usize> = (0..4).collect();
        let mut cpu_dense = vec![0.0f32; q_words];
        ops::mla_attention(
            &q_abs,
            &latents,
            &dense_attended,
            heads,
            kv,
            scale,
            &mut cpu_dense,
        );
        let p = OpParams::new()
            .n(4)
            .k(kv)
            .a(heads as u32)
            .c(0)
            .off(0, 0)
            .off(1, q_words as u32)
            .off(2, (q_words + 8) as u32)
            .f0(scale);
        t.ops(
            "mla_attention",
            p,
            [&b0, &b1, d, d, d, d, d, d],
            (heads as u32, 1),
        );
        let got = t.read_f32(&b0, (q_words + 8) as u32, q_words);
        for i in 0..q_words {
            assert!(
                (got[i] - cpu_dense[i]).abs() < 1e-5,
                "mla dense attn {i}: {} vs {}",
                got[i],
                cpu_dense[i]
            );
        }
    }

    /// Several tokens at once, before and after the point from which on they only
    /// attend to selected groups.
    #[test]
    fn gpu_attention_by_products_matches_cpu() {
        let Some(t) = TestGpu::new("gpu_attention_by_products_matches_cpu") else {
            return;
        };
        const HEADS: usize = 32;
        const KV: usize = 128;
        const TOKENS: usize = 5;
        const GROUP: usize = 4;
        const BUDGET: usize = 20;
        const STRIDE: usize = 128;
        const ROWS: usize = 400;
        let mut state = 31u64;
        let halves: Vec<half::f16> = (0..ROWS * KV)
            .map(|_| half::f16::from_f32(lcg(&mut state)))
            .collect();
        let latents: Vec<f32> = halves.iter().map(|v| v.to_f32()).collect();
        let words: Vec<u32> = halves
            .chunks_exact(2)
            .map(|pair| pair[0].to_bits() as u32 | (pair[1].to_bits() as u32) << 16)
            .collect();
        let cache = storage_rw(&t.device, "products-cache", words.len() as u64 * 4);
        write_words(&cache, &t.queue, &words);
        let module = t.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glm5_attn.wgsl").into()),
        });
        // Per token: queries, positions, results, probabilities.
        let list = BUDGET * GROUP + GROUP;
        let fields = [HEADS * KV, list, HEADS * KV, HEADS * STRIDE];
        let at = [0, 1, 2, 3].map(|i| fields[..i].iter().sum::<usize>());
        let step = fields.iter().sum::<usize>();
        let scale = 0.7f32;
        for pos in [0, 61, 77, 200] {
            let mut scratch: Vec<u32> = (0..TOKENS * step)
                .map(|_| lcg(&mut state).to_bits())
                .collect();
            let mut want = Vec::new();
            let mut most = 0;
            for token in 0..TOKENS {
                let end = pos + token + 1;
                let mut attended: Vec<usize> = (0..end).collect();
                if end / GROUP > BUDGET {
                    // Every other group, and the unfinished one.
                    attended = (0..BUDGET)
                        .flat_map(|g| (0..GROUP).map(move |i| g * 2 * GROUP + i))
                        .chain(end / GROUP * GROUP..end)
                        .collect();
                }
                let base = token * step;
                for (slot, &position) in scratch[base + at[1]..].iter_mut().zip(&attended) {
                    *slot = position as u32;
                }
                let queries: Vec<f32> = scratch[base..base + HEADS * KV]
                    .iter()
                    .map(|&v| f32::from_bits(v))
                    .collect();
                let mut out = vec![0.0f32; HEADS * KV];
                ops::mla_attention(&queries, &latents, &attended, HEADS, KV, scale, &mut out);
                want.push(out);
                most = most.max(attended.len());
            }
            let b0 = storage_rw(&t.device, "products-scratch", scratch.len() as u64 * 4);
            write_words(&b0, &t.queue, &scratch);
            let mut p = OpParams::new()
                .n(most)
                .k(KV)
                .groups(BUDGET)
                .a(HEADS as u32)
                .b(STRIDE as u32)
                .positions(pos, GROUP)
                .tokens(0, TOKENS as u32)
                .f0(scale);
            for (idx, at) in at.into_iter().enumerate() {
                p = p.off(idx, at as u32).step(idx, step);
            }
            let d = &t.dummy;
            let queries = (TOKENS * HEADS) as u32;
            for (entry, grid) in [
                ("attn_scores", (queries / 16, most.div_ceil(64) as u32)),
                ("attn_softmax", (queries, 1)),
                ("attn_values", (queries / 16, (KV / 64) as u32)),
            ] {
                let buffers = [&b0, &cache, &b0, d, d, d, d, d];
                t.run(&module, entry, &p.0, buffers, grid);
            }
            for (token, want) in want.iter().enumerate() {
                let got = t.read_f32(&b0, (token * step + at[2]) as u32, HEADS * KV);
                for (i, (got, want)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (got - want).abs() < 2e-5,
                        "position {}, value {i}: {got} instead of {want}",
                        pos + token
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_indexer_select_matches_cpu_ties_and_tails() {
        let Some(t) = TestGpu::new("gpu_indexer_select_matches_cpu_ties_and_tails") else {
            return;
        };
        for (label, scores) in [
            ("ties", vec![0.5f32, 0.5, 0.2, 0.9, 0.9, 0.1]),
            ("zeros", vec![0.0f32; 8]),
            ("extreme", vec![-1e30, 3.0, 3.0, -1e30, 2.0, 0.0, -5.0, 3.0]),
        ] {
            let n = scores.len();
            let budget = 3usize;
            let ratio = 2usize;
            let complete = n / ratio;
            let tail = n % ratio;
            let tail_start = complete * ratio;
            let selected = ops::select_groups(&scores[..complete], budget);
            let want = ops::attended_positions(&selected, complete, tail, ratio, true);
            let _ = tail_start;
            let b0 = storage_rw(&t.device, "isel-scores", (n * 4) as u64);
            let b1 = storage_rw(&t.device, "isel-pos", (n * 4) as u64);
            write_words(&b0, &t.queue, &f32_words(&scores));
            let d = &t.dummy;
            let p = OpParams::new()
                .n(complete)
                .k(budget)
                .a(ratio as u32)
                .b(tail as u32)
                .c(tail_start as u32)
                .off(0, 0)
                .off(1, 0);
            t.ops(
                "indexer_select_attended",
                p,
                [&b0, &b1, d, d, d, d, d, d],
                (1, 1),
            );
            let got_words = t.read(&b1, 0, want.len());
            let got: Vec<usize> = got_words.iter().map(|&v| v as usize).collect();
            assert_eq!(got, want, "{label}");
        }
    }

    #[test]
    fn gpu_moe_route_matches_cpu_ties_bias_and_extremes() {
        let Some(t) = TestGpu::new("gpu_moe_route_matches_cpu_ties_bias_and_extremes") else {
            return;
        };
        let experts = 16usize;
        let top_k = 4usize;
        let mut state = 31u64;
        let cases: Vec<(&str, Vec<f32>, Vec<f32>)> = vec![
            (
                "random",
                (0..experts).map(|_| lcg(&mut state) * 5.0).collect(),
                (0..experts).map(|_| lcg(&mut state) * 0.2).collect(),
            ),
            ("all-zero", vec![0.0; experts], vec![0.0; experts]),
            (
                "bias",
                (0..experts)
                    .map(|i| if i % 3 == 0 { 0.1 } else { -1.0 })
                    .collect(),
                (0..experts)
                    .map(|i| if i % 5 == 0 { 0.9 } else { 0.0 })
                    .collect(),
            ),
            (
                "extreme",
                (0..experts)
                    .map(|i| if i % 2 == 0 { -1e30 } else { -1e30 + i as f32 })
                    .collect(),
                vec![0.0; experts],
            ),
        ];
        for (label, logits, bias) in cases {
            let (want_idx, want_w) = ops::moe_route(&logits, &bias, top_k, 2.5, true);
            let b0 = storage_rw(&t.device, "route-logits", (experts * 4) as u64);
            let b1 = storage_rw(&t.device, "route-bias", (experts * 4) as u64);
            let b2 = storage_rw(&t.device, "route-idx", (top_k * 4) as u64);
            let b3 = storage_rw(&t.device, "route-w", (top_k * 4) as u64);
            write_words(&b0, &t.queue, &f32_words(&logits));
            write_words(&b1, &t.queue, &f32_words(&bias));
            let d = &t.dummy;
            let p = OpParams::new()
                .n(experts)
                .a(top_k as u32)
                .f0(2.5)
                .off(0, 0)
                .off(1, 0)
                .off(2, 0)
                .off(3, 0);
            t.ops("moe_route", p, [&b0, &b1, &b2, &b3, d, d, d, d], (1, 1));
            let got_idx: Vec<usize> = t
                .read(&b2, 0, top_k)
                .into_iter()
                .map(|v| v as usize)
                .collect();
            let got_w = t.read_f32(&b3, 0, top_k);
            assert_eq!(got_idx, want_idx, "{label}: indices");
            for i in 0..top_k {
                assert!(
                    (got_w[i] - want_w[i]).abs() < 1e-4,
                    "{label}: weight {i} {} vs {}",
                    got_w[i],
                    want_w[i]
                );
            }
        }
    }

    /// Random blocks of `ty` whose scale fields are finite.
    fn random_rows(ty: GgmlType, rows: usize, cols: usize, state: &mut u64) -> Vec<u8> {
        let block = ty.block_size() as usize;
        let size = ty.type_size() as usize;
        let scale_at: &[usize] = match ty {
            GgmlType::Q8_0 | GgmlType::IQ3_XXS | GgmlType::IQ4_XS => &[0],
            GgmlType::Q3_K => &[108],
            GgmlType::Q4_K => &[0, 2],
            GgmlType::Q6_K => &[208],
            other => panic!("no test blocks for {other:?}"),
        };
        let mut out = Vec::with_capacity(rows * cols / block * size);
        for _ in 0..rows * cols / block {
            let start = out.len();
            out.extend((0..size).map(|_| (lcg(state) * 128.0) as i8 as u8));
            for &at in scale_at {
                // f16 in [2^-9, 2^-8)
                let bits = 0x1800u16 | ((lcg(state) * 512.0) as i32 & 0x3ff) as u16;
                out[start + at..start + at + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn gpu_four_row_kernels_match_cpu_rows() {
        let Some(t) = TestGpu::new("gpu_four_row_kernels_match_cpu_rows") else {
            return;
        };
        let module = t.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-glm5-test-quant"),
            source: wgpu::ShaderSource::Wgsl(quant_shader_source().into()),
        });
        let gemv4 = t.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-glm5-test-gemv4"),
            source: wgpu::ShaderSource::Wgsl(quant_gemv4_source(&["f32", "q8_0", "q6k"]).into()),
        });
        let tables = table_words();
        let table_buf = storage_rw(&t.device, "q-tables", tables.len() as u64 * 4);
        write_words(&table_buf, &t.queue, &tables);
        let (rows, cols, ranks) = (8usize, 768usize, 2usize);
        let mut state = 77u64;
        let x: Vec<f32> = (0..ranks * cols).map(|_| lcg(&mut state)).collect();
        for ty in [
            GgmlType::Q8_0,
            GgmlType::Q3_K,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            GgmlType::IQ3_XXS,
            GgmlType::IQ4_XS,
        ] {
            let kind = DenseKind::from_ggml(ty).unwrap();
            // Rows of odd word-unaligned blocks are padded in no container, so
            // use a column count whose rows are whole words.
            let cols = if kind.row_words(cols).is_ok() {
                cols
            } else {
                512
            };
            let row_bytes = kind.row_bytes(cols).unwrap();
            // Per rank: gate rows, then up rows.
            let bytes = random_rows(ty, ranks * 2 * rows, cols, &mut state);
            let row = |index: usize, x: &[f32]| -> f32 {
                let bytes = &bytes[index * row_bytes..(index + 1) * row_bytes];
                loki_gguf::quant::dot_row(ty, bytes, x).unwrap()
            };
            let weights = storage_init(&t.device, "q-weights", &bytes);
            let mut words = f32_words(&x);
            words.resize(ranks * 768 + 64, 0);
            let sbuf = storage_rw(&t.device, "q-scratch", words.len() as u64 * 4);
            let y_off = (ranks * 768) as u32;
            let d = &t.dummy;
            let check = |module: &wgpu::ShaderModule,
                         entry: &'static str,
                         p: GemvParams,
                         grid,
                         want: Vec<f32>| {
                write_words(&sbuf, &t.queue, &words);
                t.run(
                    module,
                    entry,
                    &p.0,
                    [&weights, &sbuf, &sbuf, &table_buf, d, d, d, d],
                    grid,
                );
                let got = t.read_f32(&sbuf, y_off, want.len());
                let peak = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
                for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (got - want).abs() <= 2e-4 * peak,
                        "{entry} value {i}: {got} vs {want}"
                    );
                }
            };
            let words_per_rank = (2 * rows * row_bytes / 4) as u32;
            if kind.gemv4_entry(rows).is_some() {
                for lanes in crate::gpu::GEMV4_LANES {
                    let entry = GEMV4_ENTRIES
                        .into_iter()
                        .find(|e| *e == format!("gemv4_{}_{lanes}", kind.label()))
                        .unwrap();
                    check(
                        &gemv4,
                        entry,
                        GemvParams::new(rows, cols, words_per_rank, 0, y_off),
                        (rows as u32 / 4, 1),
                        (0..rows).map(|r| row(2 * rows + r, &x[..cols])).collect(),
                    );
                }
            }
            for limit in [0.0f32, 0.05] {
                let mut want = Vec::new();
                for rank in 0..ranks {
                    for r in 0..rows {
                        let mut g = row(2 * rank * rows + r, &x[..cols]);
                        let mut u = row((2 * rank + 1) * rows + r, &x[..cols]);
                        if limit > 0.0 {
                            g = g.min(limit);
                            u = u.clamp(-limit, limit);
                        }
                        want.push(g / (1.0 + (-g).exp()) * u);
                    }
                }
                check(
                    &module,
                    kind.gate_up4_entry().unwrap(),
                    GemvParams::new(rows, cols, 0, 0, y_off)
                        .clamp(limit)
                        .w2_off(words_per_rank / 2)
                        .rank_words(words_per_rank)
                        .y_rank_stride(rows as u32),
                    (rows as u32 / 4, ranks as u32),
                    want,
                );
            }
            check(
                &module,
                kind.down4_entry().unwrap(),
                GemvParams::new(rows, cols, 0, 0, y_off)
                    .rank_words(words_per_rank)
                    .x_rank_stride(cols as u32)
                    .y_rank_stride(rows as u32),
                (rows as u32 / 4, ranks as u32),
                (0..ranks)
                    .flat_map(|rank| {
                        let x = &x[rank * cols..(rank + 1) * cols];
                        (0..rows).map(move |r| (2 * rank * rows + r, x))
                    })
                    .map(|(index, x)| row(index, x))
                    .collect(),
            );
        }
    }

    #[test]
    fn gpu_experts_gate_up_clamped_swiglu_matches_cpu() {
        let Some(t) = TestGpu::new("gpu_experts_gate_up_clamped_swiglu_matches_cpu") else {
            return;
        };
        let rows = 4usize;
        let cols = 8usize;
        let top_k = 2usize;
        let slot_words = rows * cols * 2;
        let mut state = 41u64;
        let gate: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut state) * 2.0).collect();
        let up: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut state) * 2.0).collect();
        let active_words: Vec<u32> =
            f32_words(&[gate.clone(), up.clone(), gate.clone(), up.clone()].concat());
        let x: Vec<f32> = (0..cols).map(|_| lcg(&mut state)).collect();
        let limit = 0.75f32;
        let mut want = vec![0.0f32; top_k * rows];
        for rank in 0..top_k {
            for r in 0..rows {
                let g0 = &gate[r * cols..(r + 1) * cols];
                let u0 = &up[r * cols..(r + 1) * cols];
                let mut gv = 0.0f32;
                let mut uv = 0.0f32;
                for k in 0..cols {
                    gv += g0[k] * x[k];
                    uv += u0[k] * x[k];
                }
                let g = gv.min(limit);
                let u = uv.clamp(-limit, limit);
                let sig = 1.0 / (1.0 + (-g).exp());
                want[rank * rows + r] = g * sig * u;
            }
        }
        let active = storage_rw(&t.device, "ex-active", active_words.len() as u64 * 4);
        write_words(&active, &t.queue, &active_words);
        let mut scratch = vec![0u32; cols + top_k * rows + 8];
        scratch[..cols].copy_from_slice(&f32_words(&x));
        let sbuf = storage_rw(&t.device, "ex-scratch", scratch.len() as u64 * 4);
        write_words(&sbuf, &t.queue, &scratch);
        let d = &t.dummy;
        let p = GemvParams::new(rows, cols, 0, 0, cols as u32)
            .clamp(limit)
            .w2_off((rows * cols) as u32)
            .rank_words(slot_words as u32)
            .y_rank_stride(rows as u32);
        t.gemv(
            "experts_gate_up_f32",
            p,
            [&active, &sbuf, &sbuf, d, d, d, d, d],
            (rows as u32, top_k as u32),
        );
        let got = t.read_f32(&sbuf, cols as u32, top_k * rows);
        for i in 0..want.len() {
            assert!(
                (got[i] - want[i]).abs() < 1e-4,
                "expert gate_up {i}: {} vs {}",
                got[i],
                want[i]
            );
        }
    }
}
