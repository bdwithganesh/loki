//! GPU/hybrid forward pass for the Muse-Glimmer (`muse-glimmer`) dense text
//! model.
//!
//! The host reads one embedding row per token (dequantize + weightless RMSNorm,
//! the CPU runner's own code) so the table does not occupy VRAM. The wgpu/WGSL
//! runner executes the dense IQ4_XS/Q5_K/Q6_K/F32 GEMVs, centered RMSNorm / per-head QK norm, interleaved RoPE (sliding
//! layers only; full-attention layers are NoPE), GQA attention over half-float
//! full tables and bounded sliding rings, the sigmoid attention gate, SwiGLU MLP,
//! post-norm residuals and (for full-GPU runs) the final norm + untied output
//! head + logit scale/softcap on the GPU.
//!
//! A layer-prefix hybrid (`MuseGlimmerHybridRunner`) runs layers `0..split`
//! on the GPU, reads back the hidden residual stream and finishes layers
//! `split..n_layer` plus the output head with the unchanged CPU kernels. The
//! pure CPU runner is untouched.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use bytemuck::{Pod, Zeroable};
use loki_gguf::{GgmlType, GgufFile, Value};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::config::{join_rotary_pairs, KvCacheType};
use crate::gpu_attention::{self, AttendParams};
use crate::gpu_checkpoint::Checkpoints;
use crate::gpu_context::{Placement, Resize};
use crate::gpu_draft::{DraftCache, DraftFile, DraftModel};
use crate::gpu_errors::{ErrorScope, GpuErrors};
use crate::gpu_gemm;
use crate::gpu_layers::{
    bind_group, bind_group_layout, make_pipeline, read_floats, ParamWriter, ATTENTION,
    ATTENTION_I8, FEW_TO, UNIFORM_BYTES,
};
use crate::gpu_memory::WeightBuffer;
use crate::keeps::{Both, InVram, Keeps, Marks, Memory, Rows, Vram};
use crate::lookahead::{Draft, Need, Speculation, SpeculativeRunner};
use crate::muse_glimmer::config::{
    source_rotary_split_half, MuseGlimmerConfig, MuseGlimmerGpuSummary,
};
use crate::muse_glimmer::ops::{rms_norm_none, rope_inv_freq, window_start};
use crate::muse_glimmer::runner::MuseGlimmerRunner;
use crate::muse_glimmer::state::SlotState;
use crate::on_demand::OnDemand;
use crate::planner::{budget_bytes_from_mib, MIB};
use crate::prompt_images::PromptImages;
use crate::sampler::{argmax, Taste};
use crate::EngineError;

mod prompt;
mod rounds;
use rounds::{Found, Wanted};

fn gpu_err(msg: impl Into<String>) -> EngineError {
    EngineError::Inference(format!("muse-glimmer gpu: {}", msg.into()))
}

/// Default VRAM budget (MiB) for Muse-Glimmer when `--vram-budget-mib` is
/// omitted: 15 GiB lets a 16 GB card hold all 52 layers plus the untied head
/// (~13.5 GiB of IQ4_XS/Q5_K/Q6_K weights). A CPU tail costs more per token
/// than the whole GPU prefix, so full residency matters more than spare VRAM.
pub const DEFAULT_MUSE_VRAM_BUDGET_MIB: u64 = 15_360;

/// Headroom kept inside the budget. This planner counts every buffer it will
/// allocate exactly, so it only has to cover driver/pipeline overhead.
pub(crate) const MUSE_VRAM_HEADROOM_PERCENT: u64 = 4;

fn align_up_u64(n: u64, align: u64) -> u64 {
    if n == 0 {
        0
    } else {
        n.saturating_add(align - 1) / align * align
    }
}

/// Layers recorded per queue submission. Recording a whole token takes about
/// 2 ms of CPU time; submitting in parts lets the GPU run meanwhile.
const MUSE_SUBMIT_LAYERS: usize = 4;

/// Prompt tokens queued on the GPU at a time. Two already keep it busy; an
/// unbounded queue makes the driver give up on long prompts.
const MUSE_QUEUED_TOKENS: usize = 3;

/// Maximum accepted device `min_uniform_buffer_offset_alignment`. The uniform
/// arena reserves 2 MiB for 2048 slots; alignments above 1024 bytes would
/// exceed that reservation.
const MUSE_UNIFORM_ALIGN_LIMIT: u32 = 1024;
/// Uniform arena reservation accounted by the planner (2048 slots x up to
/// 1024-byte alignment).
const MUSE_UNIFORM_ARENA_RESERVE_BYTES: u64 = 2 * MIB;

/// Per-tensor padded GPU buffer bytes (4-byte alignment + one trailing zero
/// word so unaligned byte reads never touch the next allocation).
fn gpu_matrix_buffer_bytes(raw_len: u64) -> u64 {
    align_up_u64(raw_len, 4).saturating_add(4)
}

/// Maximum bytes staged by `queue.write_buffer` before submitting an empty
/// batch to release wgpu's growable staging buffers.
const UPLOAD_FLUSH_BYTES: u64 = 256 * MIB;

/// Bounded weight/table uploader: `queue.write_buffer` in wgpu 0.20 keeps the
/// full allocation in `pending_writes` until the next `queue.submit`, so a
/// 15 GB model load would otherwise retain ~15 GB of staging memory. Flush
/// every `UPLOAD_FLUSH_BYTES` and at the end of (or error out of) the build.
struct UploadQueue<'a> {
    queue: &'a wgpu::Queue,
    pending: u64,
}

impl<'a> UploadQueue<'a> {
    fn new(queue: &'a wgpu::Queue) -> Self {
        Self { queue, pending: 0 }
    }

    fn write(&mut self, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
        write_bytes(self.queue, buffer, offset, data);
        self.pending = self
            .pending
            .saturating_add(align_up_u64(data.len() as u64, 4));
        if self.pending >= UPLOAD_FLUSH_BYTES {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.pending > 0 {
            self.queue.submit(None::<wgpu::CommandBuffer>);
            self.pending = 0;
        }
    }
}

impl Drop for UploadQueue<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}

fn scope_failure(
    errors: GpuErrors,
    oom: impl FnOnce(&wgpu::Error) -> String,
    validation: impl FnOnce(&wgpu::Error) -> String,
) -> EngineError {
    if let Some(err) = errors.oom {
        gpu_err(oom(&err))
    } else if let Some(err) = errors.validation {
        gpu_err(validation(&err))
    } else {
        gpu_err("unknown GPU error")
    }
}

fn oom_allocation_message(
    layers: usize,
    n_layer: usize,
    capacity: usize,
    budget_mib: u64,
    err: &str,
) -> String {
    let card_hint = if budget_mib == DEFAULT_MUSE_VRAM_BUDGET_MIB {
        "the default 15,360 MiB VRAM budget assumes a 16 GB card, but this adapter/driver could not satisfy the allocation"
    } else {
        "the selected layer/budget plan exceeds what this adapter/driver could allocate"
    };
    format!(
        "out of memory while allocating GPU buffers for {layers}/{n_layer} layers at ctx {capacity} ({card_hint}): {err}; lower --gpu-layers/--ctx-size/--max-slots, use --device cpu, or on an automatic plan lower --vram-budget-mib so the planner selects a smaller prefix (raising --vram-budget-mib cannot fix an out-of-memory allocation)"
    )
}

/// True for the clean out-of-memory error returned by the Muse GPU shared
/// builder (used by the `Device::Auto` reduced-prefix retry).
pub(crate) fn is_out_of_memory_error(error: &EngineError) -> bool {
    error
        .to_string()
        .to_ascii_lowercase()
        .contains("out of memory")
}

/// Next smaller prefix to try after an automatic-plan OOM (`None` once a
/// single GPU layer was already attempted).
pub(crate) fn reduced_prefix_layers(layers: usize) -> Option<usize> {
    if layers <= 1 {
        None
    } else {
        Some((layers / 2).max(1))
    }
}

/// Number of KV rows for one Muse-Glimmer layer at `capacity` positions
/// (sliding layers keep [`MuseGlimmerConfig::ring_rows`]).
pub(crate) fn muse_glimmer_gpu_kv_rows(
    cfg: &MuseGlimmerConfig,
    layer: usize,
    capacity: usize,
) -> usize {
    if cfg.sliding.get(layer).copied().unwrap_or(false) {
        cfg.ring_rows(capacity)
    } else {
        capacity
    }
}

/// Bytes of one K/V row of a layer: K and V rows followed by their f32 scales.
/// `F16` stores K and V as half floats (`kv_dim * 2 * 2` bytes); `Int8` packs
/// four signed bytes per word and adds `n_head_kv` K and `n_head_kv` V f32
/// absmax scales per position (`kv_dim * 2 + 8 * n_head_kv` bytes).
pub(crate) fn muse_glimmer_gpu_kv_row_bytes(cfg: &MuseGlimmerConfig, kv_type: KvCacheType) -> u64 {
    match kv_type {
        KvCacheType::F16 => (cfg.kv_dim() as u64).saturating_mul(4),
        KvCacheType::Int8 => (cfg.kv_dim() as u64)
            .saturating_mul(2)
            .saturating_add((cfg.n_head_kv as u64).saturating_mul(8)),
        _ => 0,
    }
}

/// Exact K+V (+ int8 scales) KV bytes for one layer of one slot at `capacity`.
pub(crate) fn muse_glimmer_gpu_kv_layer_bytes(
    cfg: &MuseGlimmerConfig,
    layer: usize,
    capacity: usize,
    kv_type: KvCacheType,
) -> u64 {
    let rows = muse_glimmer_gpu_kv_rows(cfg, layer, capacity) as u64;
    rows.saturating_mul(muse_glimmer_gpu_kv_row_bytes(cfg, kv_type))
}

/// Exact KV bytes for layers `start..end` of one slot at `capacity`.
pub(crate) fn muse_glimmer_gpu_kv_bytes(
    cfg: &MuseGlimmerConfig,
    capacity: usize,
    start: usize,
    end: usize,
    kv_type: KvCacheType,
) -> u64 {
    let start = start.min(cfg.n_layer);
    let end = end.min(cfg.n_layer).max(start);
    (start..end).fold(0u64, |acc, layer| {
        acc.saturating_add(muse_glimmer_gpu_kv_layer_bytes(
            cfg, layer, capacity, kv_type,
        ))
    })
}

fn validate_gpu_kv_type(cfg: &MuseGlimmerConfig, kv_type: KvCacheType) -> Result<(), EngineError> {
    match kv_type {
        KvCacheType::F16 => Ok(()),
        KvCacheType::Int8 if cfg.head_dim % 4 == 0 => Ok(()),
        KvCacheType::Int8 => Err(EngineError::UnsupportedFeature(format!(
            "muse-glimmer gpu: --kv-type int8 requires head_dim to be a multiple of 4 (got {})",
            cfg.head_dim
        ))),
        other => Err(EngineError::UnsupportedFeature(format!(
            "muse-glimmer gpu: unsupported KV cache type {other}; use f16 or int8"
        ))),
    }
}

/// True when a non-CPU wgpu adapter matches the optional `LOKI_GPU_ADAPTER`
/// filter (same rule the device picker uses).
pub(crate) fn gpu_available() -> bool {
    let needle = std::env::var("LOKI_GPU_ADAPTER")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    crate::gpu::list_adapters()
        .iter()
        .any(|a| needle.is_empty() || a.name.to_ascii_lowercase().contains(&needle))
}

pub(crate) fn storage_limit() -> Result<u64, EngineError> {
    #[cfg(test)]
    {
        let (_, device, _) = crate::gpu::test_shared_device().map_err(gpu_err)?;
        let limits = device.limits();
        Ok(limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size as u64))
    }
    #[cfg(not(test))]
    {
        crate::gpu::adapter_storage_limit().map_err(gpu_err)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatrixKind {
    F32 = 0,
    Iq4Xs = 1,
    Q5K = 2,
    Q6K = 3,
}

impl MatrixKind {
    fn from_type(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::F32 => Some(Self::F32),
            GgmlType::IQ4_XS => Some(Self::Iq4Xs),
            GgmlType::Q5_K => Some(Self::Q5K),
            GgmlType::Q6_K => Some(Self::Q6K),
            _ => None,
        }
    }

    fn index(self) -> usize {
        self as usize
    }

    /// Output rows computed by one workgroup of the matching GEMV kernel.
    fn rows_per_workgroup(self) -> usize {
        match self {
            Self::Q5K => 2,
            Self::Iq4Xs => 4,
            Self::F32 | Self::Q6K => 8,
        }
    }
}

/// Bytes of a row of `cols` values of the tensor `name`, if the GPU has kernels for them.
fn matrix_row_bytes(name: &str, ty: GgmlType, cols: usize) -> Result<usize, EngineError> {
    if gpu_gemm::kind(ty).is_none() {
        return Err(EngineError::UnsupportedFeature(format!(
            "muse-glimmer gpu: tensor '{name}' uses {ty:?}, for which there are no GPU kernels; use --device cpu"
        )));
    }
    let block = ty.block_size();
    if cols == 0 || cols % block != 0 {
        return Err(gpu_err(format!(
            "tensor '{name}': matrix columns {cols} are not a positive multiple of the {ty:?} block size {block}"
        )));
    }
    (cols / block)
        .checked_mul(ty.type_size())
        .ok_or_else(|| gpu_err("matrix row byte size overflow"))
}

struct GpuMatrix {
    buffer: Arc<WeightBuffer>,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    buffer_len: u64,
}

struct GpuLayer {
    /// Attention input projections, one matrix per dispatch. Their results follow each
    /// other.
    attn_in: Vec<GpuMatrix>,
    /// Where those of each of `ATTN_INPUTS` begin among them, in floats.
    attn_at: [usize; 4],
    attn_output: GpuMatrix,
    /// `ffn_gate`, then `ffn_up`; a single matrix when the two are fused.
    ffn_in: Vec<GpuMatrix>,
    ffn_down: GpuMatrix,
    attn_norm: u32,
    q_norm: u32,
    k_norm: u32,
    post_attn: u32,
    ffn_norm: u32,
    post_ffw: u32,
    sliding: bool,
}

impl GpuLayer {
    /// Every weight matrix in dispatch order; bind groups use the same order.
    fn matrices(&self) -> impl Iterator<Item = &GpuMatrix> {
        self.attn_in
            .iter()
            .chain([&self.attn_output])
            .chain(&self.ffn_in)
            .chain([&self.ffn_down])
    }
}

struct AuxLayout {
    layers: Vec<LayerAux>,
    output_norm: Option<u32>,
    inv_freq: u32,
    /// Floats, but the tables of the IQ types come first.
    values: Vec<u32>,
    bytes: u64,
}

struct LayerAux {
    attn_norm: u32,
    q_norm: u32,
    k_norm: u32,
    post_attn: u32,
    ffn_norm: u32,
    post_ffw: u32,
}

#[derive(Clone, Copy)]
struct ActLayout {
    x: u32,
    h: u32,
    q: u32,
    k: u32,
    v: u32,
    gate: u32,
    attn_out: u32,
    proj: u32,
    ffn_gate: u32,
    ffn_up: u32,
    scores: u32,
    logits: Option<u32>,
    score_stride: usize,
    bytes: u64,
}

fn read_aux_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>, EngineError> {
    let values = gguf.tensor_f32(name)?;
    if values.len() != expected {
        return Err(gpu_err(format!(
            "tensor '{name}' has {} values, expected {expected}",
            values.len()
        )));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(gpu_err(format!(
            "tensor '{name}' contains non-finite values"
        )));
    }
    Ok(values)
}

fn build_aux(
    gguf: &GgufFile,
    cfg: &MuseGlimmerConfig,
    layers: usize,
) -> Result<AuxLayout, EngineError> {
    let mut values = gpu_gemm::table_words();
    // Norm gains are read as vec4s.
    values.resize(values.len().next_multiple_of(4), 0);
    let mut push = |vals: &[f32]| -> u32 {
        let off = values.len() as u32;
        values.extend(vals.iter().map(|value| value.to_bits()));
        values.resize(values.len().next_multiple_of(4), 0);
        off
    };
    let hidden = cfg.n_embd;
    let hd = cfg.head_dim;
    let mut layer_aux = Vec::with_capacity(layers);
    for layer in 0..layers {
        let p = format!("blk.{layer}.");
        layer_aux.push(LayerAux {
            attn_norm: push(&read_aux_vec(
                gguf,
                &format!("{p}attn_norm.weight"),
                hidden,
            )?),
            q_norm: push(&read_aux_vec(gguf, &format!("{p}attn_q_norm.weight"), hd)?),
            k_norm: push(&read_aux_vec(gguf, &format!("{p}attn_k_norm.weight"), hd)?),
            post_attn: push(&read_aux_vec(
                gguf,
                &format!("{p}post_attention_norm.weight"),
                hidden,
            )?),
            ffn_norm: push(&read_aux_vec(gguf, &format!("{p}ffn_norm.weight"), hidden)?),
            post_ffw: push(&read_aux_vec(
                gguf,
                &format!("{p}post_ffw_norm.weight"),
                hidden,
            )?),
        });
    }
    let output_norm = if layers == cfg.n_layer {
        Some(push(&read_aux_vec(gguf, "output_norm.weight", hidden)?))
    } else {
        None
    };
    let inv_freq = push(&rope_inv_freq(cfg.rope_theta, cfg.rope_dim));
    let bytes = values.len() as u64 * 4;
    Ok(AuxLayout {
        layers: layer_aux,
        output_norm,
        inv_freq,
        values,
        bytes,
    })
}

fn act_layout(
    cfg: &MuseGlimmerConfig,
    capacity: usize,
    full_gpu: bool,
) -> Result<ActLayout, EngineError> {
    let hidden = cfg.n_embd;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let n_ff = cfg.n_ff;
    let score_stride = if cfg.sliding.iter().any(|&s| !s) {
        capacity
    } else {
        capacity.min(cfg.sliding_window.max(1))
    };
    let scores_len = cfg
        .n_head
        .checked_mul(score_stride)
        .ok_or_else(|| gpu_err("attention score scratch overflow"))?
        .max(gpu_attention::part_floats(
            cfg.head_dim,
            cfg.n_head,
            score_stride,
        ));
    let mut off: u64 = 0;
    let mut take = |len: usize, align: u64| -> Result<u32, EngineError> {
        let start = align_up_u64(off, align);
        off = start
            .checked_add(len as u64)
            .ok_or_else(|| gpu_err("activation scratch layout overflow"))?;
        u32::try_from(start).map_err(|_| gpu_err("activation scratch offset exceeds u32"))
    };
    // Matrix inputs are read as vec4s, so their regions start on a multiple of
    // four floats. Fused projections write the four `ATTN_INPUTS`, whose order depends
    // on the layer, and `ffn_gate|ffn_up` as one output, so those regions stay contiguous.
    let x = take(hidden, 4)?;
    let h = take(hidden, 4)?;
    let v = take(kv_dim, 4)?;
    let q = take(q_dim, 1)?;
    let k = take(kv_dim, 1)?;
    let gate = take(q_dim, 1)?;
    let attn_out = take(q_dim, 4)?;
    let proj = take(hidden, 4)?;
    let ffn_gate = take(n_ff, 4)?;
    let ffn_up = take(n_ff, 1)?;
    let logits = if full_gpu {
        Some(take(cfg.n_vocab, 4)?)
    } else {
        None
    };
    // Last, because its size depends on the context capacity.
    let scores = take(scores_len, 4)?;
    let total_floats = align_up_u64(off, 4);
    let bytes = total_floats
        .checked_mul(4)
        .ok_or_else(|| gpu_err("activation scratch byte size overflow"))?;
    Ok(ActLayout {
        x,
        h,
        q,
        k,
        v,
        gate,
        attn_out,
        proj,
        ffn_gate,
        ffn_up,
        scores,
        logits,
        score_stride,
        bytes,
    })
}

fn readback_elems(cfg: &MuseGlimmerConfig, full_gpu: bool) -> u64 {
    if full_gpu {
        cfg.n_vocab as u64
    } else {
        cfg.n_embd as u64
    }
}

fn aux_float_count(cfg: &MuseGlimmerConfig, layers: usize) -> u64 {
    let layers = layers.min(cfg.n_layer) as u64;
    let padded = |n: usize| align_up_u64(n as u64, 4);
    let per_layer = 4u64
        .saturating_mul(padded(cfg.n_embd))
        .saturating_add(2u64.saturating_mul(padded(cfg.head_dim)));
    let tables = padded(gpu_gemm::table_words().len());
    let mut total = tables.saturating_add(layers.saturating_mul(per_layer));
    if layers as usize == cfg.n_layer {
        total = total.saturating_add(padded(cfg.n_embd));
    }
    total.saturating_add(padded(cfg.rope_dim / 2))
}

fn weight_bytes_for(
    gguf: &GgufFile,
    cfg: &MuseGlimmerConfig,
    layers: usize,
) -> Result<(u64, u64), EngineError> {
    let tensor = |name: &str| -> Result<u64, EngineError> {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        Ok(gpu_matrix_buffer_bytes(info.byte_len))
    };
    let mut weights = 0u64;
    let full = layers == cfg.n_layer;
    if full {
        weights = weights.saturating_add(tensor("output.weight")?);
    }
    for layer in 0..layers {
        let p = format!("blk.{layer}.");
        for suffix in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_gate.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            weights = weights.saturating_add(tensor(&format!("{p}{suffix}"))?);
        }
    }
    let aux = align_up_u64(aux_float_count(cfg, layers) * 4, 256);
    Ok((weights, aux))
}

/// Planner estimate for the fixed GPU footprint (weights + aux + KV for all
/// slots + per-slot scratch including the uniform-arena reserve).
pub(crate) fn estimate_fixed_bytes(
    gguf: &GgufFile,
    cfg: &MuseGlimmerConfig,
    capacity: usize,
    slots: usize,
    layers: usize,
    kv_type: KvCacheType,
) -> Result<(u64, u64, u64, u64), EngineError> {
    let slots = slots.max(1) as u64;
    let (weights, aux) = weight_bytes_for(gguf, cfg, layers)?;
    let kv_slot = muse_glimmer_gpu_kv_bytes(cfg, capacity, 0, layers, kv_type);
    let kv_total = kv_slot.saturating_mul(slots);
    let full = layers == cfg.n_layer;
    let act = act_layout(cfg, capacity, full)?;
    let scratch_slot = align_up_u64(act.bytes, 256)
        .saturating_add(align_up_u64(readback_elems(cfg, full) * 4, 256))
        .saturating_add(MUSE_UNIFORM_ARENA_RESERVE_BYTES);
    let prompts = prompt::estimated_bytes(cfg, full);
    let scratch_total = scratch_slot.saturating_mul(slots).saturating_add(prompts);
    let _total = weights
        .saturating_add(aux)
        .saturating_add(kv_total)
        .saturating_add(scratch_total);
    Ok((weights, aux, kv_total, scratch_total))
}

fn max_kv_layer_bytes(
    cfg: &MuseGlimmerConfig,
    capacity: usize,
    layers: usize,
    kv_type: KvCacheType,
) -> u64 {
    (0..layers.min(cfg.n_layer))
        .map(|l| muse_glimmer_gpu_kv_layer_bytes(cfg, l, capacity, kv_type))
        .max()
        .unwrap_or(0)
}

fn planner_tensor_raw_len(gguf: &GgufFile, name: &str) -> Result<u64, EngineError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    Ok(info.byte_len)
}

/// Whether [`try_fuse_matrices`] puts these tensors into one GPU buffer: they have the
/// same type and columns.
fn planner_fusable(gguf: &GgufFile, names: &[&str]) -> Result<bool, EngineError> {
    let shape = |name: &&str| {
        let info = gguf.tensor(name);
        let info = info.ok_or_else(|| EngineError::MissingTensor((*name).to_string()))?;
        Ok((info.ty, info.dims.first().copied()))
    };
    let shapes: Result<Vec<_>, EngineError> = names.iter().map(shape).collect();
    let shapes = shapes?;
    let supported = |ty| gpu_gemm::kind(ty).is_some();
    Ok(shapes
        .iter()
        .all(|shape| shape == &shapes[0] && supported(shape.0)))
}

/// Attention input projections. All four read the same normalized hidden state, so those
/// of one storage type run as a single dispatch over concatenated rows.
const ATTN_INPUTS: [&str; 4] = [
    "attn_v.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_gate.weight",
];

/// Which of `ATTN_INPUTS` share a matrix in the layer with the tensor name prefix
/// `prefix`, in the order of their results.
fn attn_groups(gguf: &GgufFile, prefix: &str) -> Result<Vec<Vec<usize>>, EngineError> {
    let names = ATTN_INPUTS.map(|suffix| format!("{prefix}{suffix}"));
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let mut together = None;
        for group in &mut groups {
            if planner_fusable(gguf, &[&names[group[0]], name])? {
                together = Some(group);
                break;
            }
        }
        match together {
            Some(group) => group.push(i),
            None => groups.push(vec![i]),
        }
    }
    Ok(groups)
}

/// Check every storage buffer the planner's `layers` selection will upload:
/// each layer's (possibly fused attention input / gate+up) matrices, and
/// `output.weight` only for full-GPU runs. Returns false when any single
/// buffer exceeds `buffer_limit` so the planner can try a shorter prefix.
fn matrix_buffers_fit(
    gguf: &GgufFile,
    cfg: &MuseGlimmerConfig,
    layers: usize,
    buffer_limit: u64,
) -> Result<bool, EngineError> {
    let tensor_fits = |name: &str| -> Result<bool, EngineError> {
        Ok(gpu_matrix_buffer_bytes(planner_tensor_raw_len(gguf, name)?) <= buffer_limit)
    };
    if layers == cfg.n_layer && !tensor_fits("output.weight")? {
        return Ok(false);
    }
    for layer in 0..layers {
        let p = format!("blk.{layer}.");
        let gate = format!("{p}ffn_gate.weight");
        let up = format!("{p}ffn_up.weight");
        for group in attn_groups(gguf, &p)? {
            let mut raw = 0u64;
            for i in group {
                let name = format!("{p}{}", ATTN_INPUTS[i]);
                raw = raw.saturating_add(planner_tensor_raw_len(gguf, &name)?);
            }
            if gpu_matrix_buffer_bytes(raw) > buffer_limit {
                return Ok(false);
            }
        }
        for suffix in ["attn_output.weight", "ffn_down.weight"] {
            if !tensor_fits(&format!("{p}{suffix}"))? {
                return Ok(false);
            }
        }
        let gate_up = [gate.as_str(), up.as_str()];
        if planner_fusable(gguf, &gate_up)? {
            let raw = planner_tensor_raw_len(gguf, &gate)?
                .saturating_add(planner_tensor_raw_len(gguf, &up)?);
            if gpu_matrix_buffer_bytes(raw) > buffer_limit {
                return Ok(false);
            }
        } else {
            for name in gate_up {
                if !tensor_fits(name)? {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// Choose the largest GPU prefix `1..=cfg.n_layer` that fits the VRAM budget
/// after headroom and the adapter's per-buffer storage limit (per-layer
/// KV buffers, per-layer/fused matrices, and the untied head when
/// all layers are selected). Returns 0 when not even one layer fits.
pub fn plan_layers(
    gguf: &GgufFile,
    cfg: &MuseGlimmerConfig,
    capacity: usize,
    slots: usize,
    budget_mib: u64,
    buffer_limit: u64,
) -> Result<usize, EngineError> {
    plan_layers_with_kv_type(
        gguf,
        cfg,
        capacity,
        slots,
        budget_mib,
        buffer_limit,
        KvCacheType::F16,
    )
}

/// [`plan_layers`] with the KV cache format that the GPU layers will allocate.
pub fn plan_layers_with_kv_type(
    gguf: &GgufFile,
    cfg: &MuseGlimmerConfig,
    capacity: usize,
    slots: usize,
    budget_mib: u64,
    buffer_limit: u64,
    kv_type: KvCacheType,
) -> Result<usize, EngineError> {
    validate_gpu_kv_type(cfg, kv_type)?;
    let budget_bytes = budget_bytes_from_mib(budget_mib)?;
    let allowed = budget_bytes
        .saturating_mul(100)
        .checked_div(100 + MUSE_VRAM_HEADROOM_PERCENT)
        .unwrap_or(0);
    for layers in (1..=cfg.n_layer).rev() {
        if max_kv_layer_bytes(cfg, capacity, layers, kv_type) > buffer_limit {
            continue;
        }
        if !matrix_buffers_fit(gguf, cfg, layers, buffer_limit)? {
            continue;
        }
        let (weights, aux, kv, scratch) =
            estimate_fixed_bytes(gguf, cfg, capacity, slots, layers, kv_type)?;
        let total = weights
            .saturating_add(aux)
            .saturating_add(kv)
            .saturating_add(scratch);
        if total <= allowed {
            return Ok(layers);
        }
    }
    Ok(0)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemvParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    row_bytes: u32,
    blocks: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsParams {
    n: u32,
    in_off: u32,
    out_off: u32,
    weight_off: u32,
    has_gain: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkNormParams {
    n_heads: u32,
    head_dim: u32,
    in_off: u32,
    out_off: u32,
    weight_off: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    pos: u32,
    heads: u32,
    head_dim: u32,
    half: u32,
    x_off: u32,
    inv_off: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvStoreParams {
    kv_dim: u32,
    k_src: u32,
    v_src: u32,
    k_dst: u32,
    v_dst: u32,
    kv_heads: u32,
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
    q_off: u32,
    out_off: u32,
    scores_off: u32,
    score_stride: u32,
    k_cache_off: u32,
    v_cache_off: u32,
    row_stride: u32,
    scale: f32,
    is_ring: u32,
    span: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemParams {
    n: u32,
    a_off: u32,
    b_off: u32,
    out_off: u32,
    mode: u32,
    f0: f32,
    f1: f32,
    _p0: u32,
}

struct Pipelines {
    gemv: [wgpu::ComputePipeline; 4],
    rmsnorm: wgpu::ComputePipeline,
    qk_norm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    kv_store: wgpu::ComputePipeline,
    /// Packed int8 KV store and attention, built only when the cache is int8.
    kv_store_i8: Option<wgpu::ComputePipeline>,
    attn: wgpu::ComputePipeline,
    attn_i8: Option<wgpu::ComputePipeline>,
    /// `part` and `join` of `attention.wgsl` (or `attention_i8.wgsl`), if they fit the model.
    split_attn: Option<[wgpu::ComputePipeline; 2]>,
    elem: wgpu::ComputePipeline,
}

fn build_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    cfg: &MuseGlimmerConfig,
    kv_type: KvCacheType,
) -> Pipelines {
    let mk = |label: &str, src: &str| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        })
    };
    let gemv_mod = mk("muse-gemv", include_str!("../shaders/muse_gemv.wgsl"));
    let rms_mod = mk("muse-rmsnorm", include_str!("../shaders/muse_rmsnorm.wgsl"));
    let qk_mod = mk("muse-qk-norm", include_str!("../shaders/muse_qk_norm.wgsl"));
    let rope_mod = mk("muse-rope", include_str!("../shaders/muse_rope.wgsl"));
    let kv_mod = mk(
        "muse-kv-store",
        include_str!("../shaders/muse_kv_store.wgsl"),
    );
    let attn_mod = mk("muse-attn", include_str!("../shaders/muse_attn.wgsl"));
    let elem_mod = mk("muse-elem", include_str!("../shaders/muse_elem.wgsl"));
    let int8 = kv_type == KvCacheType::Int8;
    Pipelines {
        gemv: [
            make_pipeline(device, layout, "muse-gemv-f32", &gemv_mod, "gemv_f32"),
            make_pipeline(device, layout, "muse-gemv-iq4xs", &gemv_mod, "gemv_iq4xs"),
            make_pipeline(device, layout, "muse-gemv-q5k", &gemv_mod, "gemv_q5k"),
            make_pipeline(device, layout, "muse-gemv-q6k", &gemv_mod, "gemv_q6k"),
        ],
        rmsnorm: make_pipeline(device, layout, "muse-rmsnorm", &rms_mod, "main"),
        qk_norm: make_pipeline(device, layout, "muse-qk-norm", &qk_mod, "main"),
        rope: make_pipeline(device, layout, "muse-rope", &rope_mod, "main"),
        kv_store: make_pipeline(device, layout, "muse-kv-store", &kv_mod, "main"),
        kv_store_i8: int8
            .then(|| make_pipeline(device, layout, "muse-kv-store-i8", &kv_mod, "main_i8")),
        attn: make_pipeline(device, layout, "muse-attn", &attn_mod, "main"),
        attn_i8: int8.then(|| make_pipeline(device, layout, "muse-attn-i8", &attn_mod, "main_i8")),
        split_attn: gpu_attention::fits(cfg.head_dim, cfg.n_head / cfg.n_head_kv).then(|| {
            let group = cfg.n_head / cfg.n_head_kv;
            let bindings = if int8 { ATTENTION_I8 } else { ATTENTION };
            let source = gpu_attention::source(cfg.head_dim, group, 1, bindings);
            let module = mk("muse-split-attn", &source);
            ["part", "join"].map(|entry| make_pipeline(device, layout, entry, &module, entry))
        }),
        elem: make_pipeline(device, layout, "muse-elem", &elem_mod, "main"),
    }
}

fn check_storage_size(
    label: &str,
    size: u64,
    max_buffer: u64,
    max_binding: u64,
) -> Result<(), EngineError> {
    let limit = max_buffer.min(max_binding);
    if size > limit {
        return Err(gpu_err(format!(
            "{label} needs {size} bytes, above the device storage buffer limit {limit} bytes (max_buffer_size {max_buffer}, max_storage_buffer_binding_size {max_binding})"
        )));
    }
    Ok(())
}

fn make_storage(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    extra: wgpu::BufferUsages,
) -> Result<wgpu::Buffer, EngineError> {
    let limits = device.limits();
    let size = align_up_u64(size.max(4), 4);
    check_storage_size(
        label,
        size,
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size as u64,
    )?;
    Ok(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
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

fn load_matrix(
    device: &Arc<wgpu::Device>,
    uploads: &mut UploadQueue<'_>,
    gguf: &GgufFile,
    name: &str,
    expect_cols: usize,
    expect_rows: usize,
) -> Result<GpuMatrix, EngineError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let cols = info.dims.first().copied().unwrap_or(0) as usize;
    let rows = if info.dims.len() >= 2 {
        info.dims[1] as usize
    } else {
        1
    };
    if cols != expect_cols || rows != expect_rows {
        return Err(gpu_err(format!(
            "tensor '{name}' has shape {cols}x{rows}, expected {expect_cols}x{expect_rows}"
        )));
    }
    let row_bytes = matrix_row_bytes(name, info.ty, cols)?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| gpu_err(format!("tensor '{name}' byte size overflow")))?;
    let bytes = matrix_bytes(gguf, name, rows)?;
    if bytes.len() != expected {
        return Err(gpu_err(format!(
            "tensor '{name}' has {} bytes, expected {expected}",
            bytes.len()
        )));
    }
    let buffer_len = gpu_matrix_buffer_bytes(bytes.len() as u64);
    let limits = device.limits();
    check_storage_size(
        name,
        buffer_len,
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size as u64,
    )?;
    let buffer = Arc::new(WeightBuffer::new(device, name, buffer_len));
    uploads.write(&buffer, 0, &bytes);
    Ok(GpuMatrix {
        buffer,
        ty: info.ty,
        rows,
        cols,
        row_bytes,
        buffer_len,
    })
}

/// Raw bytes of a matrix. Q/K rows of a directly loaded Hugging Face checkpoint
/// are put into the adjacent-pair order that the rotation shader expects.
fn matrix_bytes<'a>(
    gguf: &'a GgufFile,
    name: &str,
    rows: usize,
) -> Result<Cow<'a, [u8]>, EngineError> {
    let bytes = gguf.tensor_bytes(name)?;
    let rotary = name.ends_with("attn_q.weight") || name.ends_with("attn_k.weight");
    if !rotary || !source_rotary_split_half(gguf)? {
        return Ok(Cow::Borrowed(bytes));
    }
    let head_dim =
        gguf.get("muse-glimmer.attention.key_length")
            .and_then(Value::as_u64)
            .ok_or_else(|| gpu_err("missing muse-glimmer.attention.key_length"))? as usize;
    let mut bytes = bytes.to_vec();
    let row_len = bytes.len() / rows;
    for head in bytes.chunks_exact_mut(head_dim * row_len) {
        join_rotary_pairs(head, row_len);
    }
    Ok(Cow::Owned(bytes))
}

/// Fuse matrices that share storage type/columns/row stride into one buffer of
/// concatenated rows so one GEMV produces all their contiguous outputs.
fn try_fuse_matrices(
    device: &Arc<wgpu::Device>,
    uploads: &mut UploadQueue<'_>,
    gguf: &GgufFile,
    specs: &[(&str, usize, usize)],
) -> Result<Option<GpuMatrix>, EngineError> {
    let mut common: Option<GgmlType> = None;
    let mut cols = 0usize;
    let mut rows = 0usize;
    let mut raw_len = 0usize;
    for (name, expect_cols, expect_rows) in specs {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| EngineError::MissingTensor((*name).to_string()))?;
        let tcols = info.dims.first().copied().unwrap_or(0) as usize;
        let trows = if info.dims.len() >= 2 {
            info.dims[1] as usize
        } else {
            1
        };
        if tcols != *expect_cols || trows != *expect_rows {
            return Err(gpu_err(format!(
                "tensor '{name}' has shape {tcols}x{trows}, expected {expect_cols}x{expect_rows}"
            )));
        }
        matrix_row_bytes(name, info.ty, tcols)?;
        match common {
            None => {
                common = Some(info.ty);
                cols = tcols;
            }
            Some(ty) => {
                if ty != info.ty || cols != tcols {
                    return Ok(None);
                }
            }
        }
        rows = rows
            .checked_add(trows)
            .ok_or_else(|| gpu_err("fused matrix row overflow"))?;
        let bytes = gguf.tensor_bytes(name)?;
        raw_len = raw_len
            .checked_add(bytes.len())
            .ok_or_else(|| gpu_err("fused matrix byte overflow"))?;
    }
    let ty = common.ok_or_else(|| gpu_err("empty fused matrix list"))?;
    let row_bytes = matrix_row_bytes(specs[0].0, ty, cols)?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| gpu_err("fused matrix byte size overflow"))?;
    if expected != raw_len {
        return Err(gpu_err("fused matrix byte sum mismatch"));
    }
    let buffer_len = gpu_matrix_buffer_bytes(raw_len as u64);
    let limits = device.limits();
    check_storage_size(
        "muse-fused-matrix",
        buffer_len,
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size as u64,
    )?;
    let buffer = Arc::new(WeightBuffer::new(device, "muse-fused-matrix", buffer_len));
    // Write each source tensor straight into its row range instead of
    // materializing a second full concatenated copy on the host.
    let mut offset = 0u64;
    for (name, _, rows) in specs {
        let bytes = matrix_bytes(gguf, name, *rows)?;
        uploads.write(&buffer, offset, &bytes);
        offset = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| gpu_err("fused matrix byte offset overflow"))?;
    }
    Ok(Some(GpuMatrix {
        buffer,
        ty,
        rows,
        cols,
        row_bytes,
        buffer_len,
    }))
}

/// Shared GPU resources for one loaded Muse-Glimmer model (one device, all
/// GPU-resident weights, aux tables and pipelines). Engine slots share it and
/// keep their own KV, scratch, uniform arena and bind groups.
pub struct MuseGlimmerGpuShared {
    cfg: MuseGlimmerConfig,
    kv_type: KvCacheType,
    capacity: usize,
    slots: usize,
    gpu_layers: usize,
    budget_mib: u64,
    adapter_label: String,
    /// The GPU has memory of its own.
    discrete: bool,
    api: String,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines: Pipelines,
    layout: wgpu::BindGroupLayout,
    aux: wgpu::Buffer,
    aux_layout: AuxLayout,
    gguf: Arc<GgufFile>,
    layers: Vec<GpuLayer>,
    head: Option<GpuMatrix>,
    dummy_weight: wgpu::Buffer,
    dummy_kv: wgpu::Buffer,
    act_layout: ActLayout,
    uniform_stride: u64,
    uniform_slots: usize,
    scratch_vram_bytes: u64,
    weight_bytes: u64,
    kv_bytes_gpu_per_slot: usize,
    full_gpu: bool,
    /// For the passes of all slots.
    prompt: Mutex<OnDemand<prompt::PromptPass>>,
    room: OnceLock<Option<rounds::Room>>,
    /// Guesses what follows. Locked after `prompt`.
    draft: OnceLock<RwLock<DraftModel>>,
    rounds: rounds::Rounds,
    runners: AtomicU64,
    prompts: AtomicU64,
}

impl MuseGlimmerGpuShared {
    #[allow(clippy::too_many_arguments)]
    fn new_with_kv_type(
        gguf: Arc<GgufFile>,
        cfg: MuseGlimmerConfig,
        capacity: usize,
        slots: usize,
        layers: usize,
        budget_mib: u64,
        kv_type: KvCacheType,
    ) -> Result<Arc<Self>, EngineError> {
        cfg.validate_geometry()?;
        cfg.validate_tensors(&gguf)?;
        validate_gpu_kv_type(&cfg, kv_type)?;
        if capacity == 0 {
            return Err(gpu_err("context capacity must be positive"));
        }
        if slots == 0 {
            return Err(gpu_err("GPU runner needs at least one slot"));
        }
        if layers == 0 || layers > cfg.n_layer {
            return Err(gpu_err(format!(
                "GPU layer count {layers} is outside 1..={}",
                cfg.n_layer
            )));
        }
        let budget_bytes = budget_bytes_from_mib(budget_mib)?;
        let allowed = budget_bytes
            .saturating_mul(100)
            .checked_div(100 + MUSE_VRAM_HEADROOM_PERCENT)
            .unwrap_or(0);
        let (weights_est, aux_est, kv_est, scratch_est) =
            estimate_fixed_bytes(&gguf, &cfg, capacity, slots, layers, kv_type)?;
        let fixed_est = weights_est
            .saturating_add(aux_est)
            .saturating_add(kv_est)
            .saturating_add(scratch_est);
        if fixed_est > allowed {
            return Err(gpu_err(format!(
                "muse-glimmer GPU layers {layers}/{} x {slots} slot(s) need about {} MiB (weights {} MiB, aux {} MiB, KV {} MiB, scratch {} MiB) which exceeds the {} MiB VRAM budget after {}% headroom; lower --gpu-layers/--ctx-size/--max-slots or raise --vram-budget-mib (or use --gpu-layers 0/--device cpu)",
                cfg.n_layer,
                fixed_est.div_ceil(MIB),
                weights_est.div_ceil(MIB),
                aux_est.div_ceil(MIB),
                kv_est.div_ceil(MIB),
                scratch_est.div_ceil(MIB),
                budget_mib,
                MUSE_VRAM_HEADROOM_PERCENT
            )));
        }

        #[cfg(not(test))]
        let (adapter_info, device, queue) =
            crate::gpu::create_gpu_device().map_err(|e| gpu_err(e))?;
        #[cfg(test)]
        let (adapter_info, device, queue) =
            crate::gpu::test_shared_device().map_err(|e| gpu_err(e))?;
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 4 {
            return Err(gpu_err(format!(
                "GPU kernels need 4 storage buffers per shader stage; device supports {}",
                limits.max_storage_buffers_per_shader_stage
            )));
        }
        if limits.min_uniform_buffer_offset_alignment > MUSE_UNIFORM_ALIGN_LIMIT {
            return Err(gpu_err(format!(
                "device min_uniform_buffer_offset_alignment {} exceeds supported limit {MUSE_UNIFORM_ALIGN_LIMIT}",
                limits.min_uniform_buffer_offset_alignment
            )));
        }
        let max_buffer = limits.max_buffer_size;
        let max_binding = limits.max_storage_buffer_binding_size as u64;
        let uniform_alignment = limits.min_uniform_buffer_offset_alignment.max(1);
        let uniform_stride = align_up_u64(UNIFORM_BYTES, uniform_alignment as u64);
        let uniform_slots = (16usize).saturating_add(layers.saturating_mul(28));
        let arena_bytes = (uniform_slots as u64)
            .checked_mul(uniform_stride)
            .ok_or_else(|| gpu_err("uniform arena size overflow"))?;
        if arena_bytes > MUSE_UNIFORM_ARENA_RESERVE_BYTES {
            return Err(gpu_err(format!(
                "uniform arena needs {arena_bytes} bytes, above reserved {MUSE_UNIFORM_ARENA_RESERVE_BYTES} bytes"
            )));
        }
        let adapter_label = format!(
            "{} ({}, {})",
            adapter_info.name, adapter_info.backend, adapter_info.device_type
        );
        let api = adapter_info.backend.clone();
        let discrete = adapter_info.device_type == "DiscreteGpu";

        // Catch wgpu validation/OOM errors as clean EngineErrors instead of
        // letting an uncaptured error panic on VRAM exhaustion.
        let n_layer = cfg.n_layer;
        let build_device = Arc::clone(&device);
        let build_queue = Arc::clone(&queue);
        let build_cfg = cfg.clone();
        let build_adapter = adapter_label.clone();
        let build_api = api.clone();
        let scopes = ErrorScope::new(&device);
        let build = || -> Result<Self, EngineError> {
            let cfg = build_cfg;
            let device = build_device;
            let queue = build_queue;
            let adapter_label = build_adapter;
            let api = build_api;
            let mut uploads = UploadQueue::new(&queue);
            let layout = bind_group_layout(&device);
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("muse-pipeline-layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
            let pipelines = build_pipelines(&device, &pl, &cfg, kv_type);

            let aux_layout = build_aux(&gguf, &cfg, layers)?;
            let aux_bytes = align_up_u64(aux_layout.values.len() as u64 * 4, 4);
            let aux = make_storage(&device, "muse-aux", aux_bytes, wgpu::BufferUsages::empty())?;
            uploads.write(&aux, 0, bytemuck::cast_slice(&aux_layout.values));

            let full_gpu = layers == cfg.n_layer;
            let act_layout = act_layout(&cfg, capacity, full_gpu)?;
            check_storage_size(
                "muse activation scratch",
                align_up_u64(act_layout.bytes.max(4), 4),
                max_buffer,
                max_binding,
            )?;
            // wgpu checks the size of a binding for all kernels of a pass as the first one
            // needs it, also for those that do not use it.
            let dummy_weight = make_storage(
                &device,
                "muse-dummy-weight",
                16,
                wgpu::BufferUsages::empty(),
            )?;
            let dummy_kv = make_storage(&device, "muse-dummy-kv", 16, wgpu::BufferUsages::empty())?;

            let hidden = cfg.n_embd;
            let q_dim = cfg.q_dim();
            let kv_dim = cfg.kv_dim();
            let n_ff = cfg.n_ff;
            let head = if full_gpu {
                Some(load_matrix(
                    &device,
                    &mut uploads,
                    &gguf,
                    "output.weight",
                    hidden,
                    cfg.n_vocab,
                )?)
            } else {
                None
            };
            let mut weight_bytes = 0u64;
            if let Some(h) = head.as_ref() {
                weight_bytes = weight_bytes.saturating_add(h.buffer_len);
            }
            let mut gpu_layers = Vec::with_capacity(layers);
            for layer in 0..layers {
                let p = format!("blk.{layer}.");
                let la = &aux_layout.layers[layer];
                let attn_rows = [kv_dim, q_dim, kv_dim, q_dim];
                let attn_names = ATTN_INPUTS.map(|suffix| format!("{p}{suffix}"));
                let (mut attn_in, mut attn_at) = (Vec::new(), [0; 4]);
                let mut floats = 0;
                for group in attn_groups(&gguf, &p)? {
                    let mut specs: Vec<(&str, usize, usize)> = Vec::new();
                    for i in group {
                        specs.push((attn_names[i].as_str(), hidden, attn_rows[i]));
                        attn_at[i] = floats;
                        floats += attn_rows[i];
                    }
                    let matrix = try_fuse_matrices(&device, &mut uploads, &gguf, &specs)?
                        .ok_or_else(|| gpu_err("attention inputs planned as fused differ"))?;
                    attn_in.push(matrix);
                }
                let attn_output = load_matrix(
                    &device,
                    &mut uploads,
                    &gguf,
                    &format!("{p}attn_output.weight"),
                    q_dim,
                    hidden,
                )?;
                let gate_name = format!("{p}ffn_gate.weight");
                let up_name = format!("{p}ffn_up.weight");
                let ffn_in = match try_fuse_matrices(
                    &device,
                    &mut uploads,
                    &gguf,
                    &[(&gate_name, hidden, n_ff), (&up_name, hidden, n_ff)],
                )? {
                    Some(fused) => vec![fused],
                    None => vec![
                        load_matrix(&device, &mut uploads, &gguf, &gate_name, hidden, n_ff)?,
                        load_matrix(&device, &mut uploads, &gguf, &up_name, hidden, n_ff)?,
                    ],
                };
                let ffn_down = load_matrix(
                    &device,
                    &mut uploads,
                    &gguf,
                    &format!("{p}ffn_down.weight"),
                    n_ff,
                    hidden,
                )?;
                let sliding = cfg.sliding[layer];
                let layer = GpuLayer {
                    attn_in,
                    attn_at,
                    attn_output,
                    ffn_in,
                    ffn_down,
                    attn_norm: la.attn_norm,
                    q_norm: la.q_norm,
                    k_norm: la.k_norm,
                    post_attn: la.post_attn,
                    ffn_norm: la.ffn_norm,
                    post_ffw: la.post_ffw,
                    sliding,
                };
                for m in layer.matrices() {
                    weight_bytes = weight_bytes.saturating_add(m.buffer_len);
                }
                gpu_layers.push(layer);
            }
            let kv_bytes_gpu_per_slot = usize::try_from(muse_glimmer_gpu_kv_bytes(
                &cfg, capacity, 0, layers, kv_type,
            ))
            .map_err(|_| gpu_err("GPU KV cache size overflow"))?;
            let scratch_vram_bytes = align_up_u64(act_layout.bytes.max(4), 4)
                .saturating_add(arena_bytes)
                .saturating_add(align_up_u64(readback_elems(&cfg, full_gpu) * 4, 4).max(4));
            // Release the final bounded upload batch before returning the
            // shared context (Drop would also flush on error paths).
            uploads.flush();
            drop(uploads);
            Ok(Self {
                cfg,
                kv_type,
                capacity,
                slots,
                gpu_layers: layers,
                budget_mib,
                adapter_label,
                discrete,
                api,
                device,
                queue,
                pipelines,
                layout,
                aux,
                aux_layout,
                gguf: Arc::clone(&gguf),
                layers: gpu_layers,
                head,
                dummy_weight,
                dummy_kv,
                act_layout,
                uniform_stride,
                uniform_slots,
                scratch_vram_bytes,
                weight_bytes,
                kv_bytes_gpu_per_slot,
                full_gpu,
                prompt: Mutex::default(),
                room: OnceLock::new(),
                draft: OnceLock::new(),
                rounds: rounds::Rounds::default(),
                runners: AtomicU64::new(0),
                prompts: AtomicU64::new(0),
            })
        };
        let result = build();
        if let Err(errors) = scopes.finish() {
            return Err(scope_failure(
                errors,
                |err| {
                    oom_allocation_message(layers, n_layer, capacity, budget_mib, &err.to_string())
                },
                |err| format!("wgpu validation error while initializing GPU buffers: {err}"),
            ));
        }
        result.map(Arc::new)
    }

    fn summary(&self) -> MuseGlimmerGpuSummary {
        let full_gpu = self.full_gpu;
        let cpu_layers = self.cfg.n_layer - self.gpu_layers;
        let kv_gpu = self.kv_bytes_gpu_per_slot;
        let kv_gpu_total = kv_gpu.saturating_mul(self.slots);
        let kv_cpu =
            SlotState::byte_size_range(&self.cfg, self.capacity, self.gpu_layers, self.cfg.n_layer);
        let kv_total = kv_gpu.saturating_add(kv_cpu);
        let mut gpu_ops = vec![
            "dense_products_f32_and_quantized".to_string(),
            "rmsnorm_centered_and_weightless".to_string(),
            "per_head_qk_norm".to_string(),
            "interleaved_rope_sliding_layers_only".to_string(),
            format!(
                "gqa_attention_{}_full_and_sliding_ring",
                self.kv_type.as_str()
            ),
            "sigmoid_attention_gate".to_string(),
            "swiglu_mlp".to_string(),
            "post_norm_residuals".to_string(),
        ];
        let mut cpu_ops = vec![
            "token_embedding_row".to_string(),
            "sampling".to_string(),
            "tokenizer_and_chat_template".to_string(),
            "logits_readback".to_string(),
        ];
        if full_gpu {
            gpu_ops.push("final_rmsnorm".to_string());
            gpu_ops.push("untied_output_head".to_string());
            gpu_ops.push("logit_scale_and_softcap".to_string());
        } else {
            cpu_ops.insert(
                0,
                format!(
                    "tail_layers_{}..{}_{}on_cpu",
                    self.gpu_layers, self.cfg.n_layer, cpu_layers
                ),
            );
            cpu_ops.insert(1, "final_rmsnorm".to_string());
            cpu_ops.insert(2, "untied_output_head".to_string());
            cpu_ops.insert(3, "logit_scale_and_softcap".to_string());
            gpu_ops.push("hidden_state_readback".to_string());
        }
        MuseGlimmerGpuSummary {
            backend: if full_gpu { "gpu" } else { "hybrid" }.to_string(),
            adapter: self.adapter_label.clone(),
            api: self.api.clone(),
            gpu_layers: self.gpu_layers,
            cpu_layers,
            slots: self.slots,
            dense_weight_bytes: self.weight_bytes,
            kv_bytes_gpu: kv_gpu,
            kv_bytes_gpu_total: kv_gpu_total,
            kv_bytes_cpu: kv_cpu,
            kv_bytes_total_per_slot: kv_total,
            scratch_vram_bytes_per_slot: self.scratch_vram_bytes,
            aux_bytes: self.aux_layout.bytes,
            configured_capacity: self.capacity,
            vram_budget_mib: self.budget_mib,
            embedding_on_gpu: false,
            output_head_on_gpu: full_gpu,
            gpu_ops,
            cpu_ops,
        }
    }

    fn label(&self) -> String {
        let kind = if self.full_gpu { "gpu" } else { "hybrid" };
        format!(
            "{kind} (muse-glimmer, {}, {}/{} layers, kv {}, weights {:.2} GiB in VRAM, KV {:.1} MiB/slot, vram budget {} MiB)",
            self.adapter_label,
            self.gpu_layers,
            self.cfg.n_layer,
            self.kv_type.as_str(),
            self.weight_bytes as f64 / 1073741824.0,
            self.kv_bytes_gpu_per_slot as f64 / MIB as f64,
            self.budget_mib
        )
    }

    fn bind_groups(
        &self,
        uniform: &wgpu::Buffer,
        act: &wgpu::Buffer,
        kv_layers: &[wgpu::Buffer],
    ) -> BindGroups {
        let bg = |label: &str, weight: &wgpu::Buffer, kv: &wgpu::Buffer| {
            let buffers = [uniform, act, &self.aux, weight, kv];
            bind_group(&self.device, &self.layout, label, buffers)
        };
        BindGroups {
            plain: bg("muse-plain-bg", &self.dummy_weight, &self.dummy_kv),
            gemv: self
                .layers
                .iter()
                .map(|layer| {
                    layer
                        .matrices()
                        .map(|m| bg("muse-gemv-bg", &m.buffer, &self.dummy_kv))
                        .collect()
                })
                .collect(),
            kv: kv_layers
                .iter()
                .map(|kv| bg("muse-kv-bg", &self.dummy_weight, kv))
                .collect(),
            head: self
                .head
                .as_ref()
                .map(|h| bg("muse-head-bg", &h.buffer, &self.dummy_kv)),
        }
    }

    fn create_runner(self: &Arc<Self>) -> Result<MuseGlimmerGpuRunner, EngineError> {
        // Per-slot allocations and bind-group creation can also hit wgpu
        // validation/OOM; keep them in error scopes so VRAM exhaustion is a
        // clean EngineError instead of an uncaptured-error panic.
        let scopes = ErrorScope::new(&self.device);
        let result = (|| -> Result<MuseGlimmerGpuRunner, EngineError> {
            let limits = self.device.limits();
            let max_buffer = limits.max_buffer_size;
            let max_binding = limits.max_storage_buffer_binding_size as u64;
            let mut kv_layers = Vec::with_capacity(self.layers.len());
            for layer in 0..self.layers.len() {
                let bytes =
                    muse_glimmer_gpu_kv_layer_bytes(&self.cfg, layer, self.capacity, self.kv_type);
                check_storage_size(
                    &format!("muse KV layer {layer}"),
                    bytes.max(4),
                    max_buffer,
                    max_binding,
                )?;
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("muse-kv-layer"),
                    size: align_up_u64(bytes.max(4), 4),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                kv_layers.push(buf);
            }
            let act = make_storage(
                &self.device,
                "muse-act",
                align_up_u64(self.act_layout.bytes.max(4), 4),
                wgpu::BufferUsages::COPY_SRC,
            )?;
            let uniform_bytes = (self.uniform_slots as u64)
                .checked_mul(self.uniform_stride)
                .ok_or_else(|| gpu_err("uniform arena size overflow"))?;
            let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("muse-uniform-arena"),
                size: uniform_bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let readback_bytes =
                align_up_u64(readback_elems(&self.cfg, self.full_gpu) * 4, 4).max(4);
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("muse-readback"),
                size: readback_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let groups = self.bind_groups(&uniform, &act, &kv_layers);
            Ok(MuseGlimmerGpuRunner {
                shared: Arc::clone(self),
                number: self.runners.fetch_add(1, Ordering::Relaxed),
                capacity: self.capacity,
                pos: 0,
                high_water: 0,
                kv_layers,
                checkpoints: Checkpoints::default(),
                act_layout: self.act_layout,
                queued: VecDeque::new(),
                act,
                uniform,
                uniform_stride: self.uniform_stride,
                uniform_slots: self.uniform_slots,
                uniform_data: Vec::new(),
                readback,
                logits: vec![0.0f32; self.cfg.n_vocab],
                images: PromptImages::default(),
                groups,
                prompt_caches: None,
                draft: None,
                rows: Vec::new(),
                chances: Vec::new(),
                prompt: (0, 0),
                prompt_end: 0,
            })
        })();
        let scope_result = scopes.finish();
        if let Err(errors) = scope_result {
            return Err(scope_failure(
                errors,
                |err| {
                    format!(
                        "out of memory while allocating per-slot GPU buffers ({} GPU layers, ctx {}, {} slot(s) total): {err}; lower --ctx-size/--max-slots/--gpu-layers or use --device cpu (raising --vram-budget-mib cannot fix an out-of-memory allocation)",
                        self.layers.len(),
                        self.capacity,
                        self.slots,
                    )
                },
                |err| {
                    format!(
                        "wgpu validation error while allocating per-slot GPU buffers ({} GPU layers, ctx {}): {err}",
                        self.layers.len(),
                        self.capacity
                    )
                },
            ));
        }
        result
    }
}

fn encode_gemv<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    shared: &'a MuseGlimmerGpuShared,
    writer: &mut ParamWriter,
    bg: &'a wgpu::BindGroup,
    mat: &GpuMatrix,
    in_off: u32,
    out_off: u32,
) -> Result<(), EngineError> {
    let Some(kind) = MatrixKind::from_type(mat.ty) else {
        return Err(gpu_err(format!(
            "this GPU cannot use the kernels for {:?}: they need {} bytes of workgroup memory; use --device cpu",
            mat.ty,
            gpu_gemm::WORKGROUP_BYTES
        )));
    };
    let blocks = if kind == MatrixKind::F32 {
        0
    } else {
        mat.cols / 256
    };
    let params = GemvParams {
        rows: mat.rows as u32,
        cols: mat.cols as u32,
        in_off,
        out_off,
        row_bytes: mat.row_bytes as u32,
        blocks: blocks as u32,
        _p0: 0,
        _p1: 0,
    };
    let off = writer.push(&params)?;
    pass.set_pipeline(&shared.pipelines.gemv[kind.index()]);
    pass.set_bind_group(0, bg, &[off]);
    let groups = mat.rows.div_ceil(kind.rows_per_workgroup());
    let gx = groups.min(65535).max(1) as u32;
    let gy = groups.div_ceil(65535).max(1) as u32;
    pass.dispatch_workgroups(gx, gy, 1);
    Ok(())
}

fn encode_rmsnorm<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    shared: &'a MuseGlimmerGpuShared,
    writer: &mut ParamWriter,
    bg: &'a wgpu::BindGroup,
    n: usize,
    in_off: u32,
    out_off: u32,
    weight_off: u32,
    has_gain: bool,
    eps: f32,
) -> Result<(), EngineError> {
    let params = RmsParams {
        n: n as u32,
        in_off,
        out_off,
        weight_off,
        has_gain: u32::from(has_gain),
        eps,
        _p0: 0,
        _p1: 0,
    };
    let off = writer.push(&params)?;
    pass.set_pipeline(&shared.pipelines.rmsnorm);
    pass.set_bind_group(0, bg, &[off]);
    pass.dispatch_workgroups(1, 1, 1);
    Ok(())
}

fn encode_qk_norm<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    shared: &'a MuseGlimmerGpuShared,
    writer: &mut ParamWriter,
    bg: &'a wgpu::BindGroup,
    n_heads: usize,
    head_dim: usize,
    in_off: u32,
    out_off: u32,
    weight_off: u32,
    eps: f32,
) -> Result<(), EngineError> {
    let params = QkNormParams {
        n_heads: n_heads as u32,
        head_dim: head_dim as u32,
        in_off,
        out_off,
        weight_off,
        eps,
        _p0: 0,
        _p1: 0,
    };
    let off = writer.push(&params)?;
    pass.set_pipeline(&shared.pipelines.qk_norm);
    pass.set_bind_group(0, bg, &[off]);
    pass.dispatch_workgroups(n_heads as u32, 1, 1);
    Ok(())
}

fn encode_rope<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    shared: &'a MuseGlimmerGpuShared,
    writer: &mut ParamWriter,
    bg: &'a wgpu::BindGroup,
    pos: usize,
    heads: usize,
    head_dim: usize,
    half: usize,
    x_off: u32,
    inv_off: u32,
) -> Result<(), EngineError> {
    let params = RopeParams {
        pos: pos as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        half: half as u32,
        x_off,
        inv_off,
        _p0: 0,
        _p1: 0,
    };
    let off = writer.push(&params)?;
    pass.set_pipeline(&shared.pipelines.rope);
    pass.set_bind_group(0, bg, &[off]);
    let total = heads * half;
    pass.dispatch_workgroups((total.div_ceil(256).max(1)) as u32, 1, 1);
    Ok(())
}

fn encode_kv_store<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    shared: &'a MuseGlimmerGpuShared,
    writer: &mut ParamWriter,
    bg: &'a wgpu::BindGroup,
    kv_dim: usize,
    k_src: u32,
    v_src: u32,
    k_dst: u32,
    v_dst: u32,
) -> Result<(), EngineError> {
    let params = KvStoreParams {
        kv_dim: kv_dim as u32,
        k_src,
        v_src,
        k_dst,
        v_dst,
        kv_heads: 0,
        _p1: 0,
        _p2: 0,
    };
    let off = writer.push(&params)?;
    pass.set_pipeline(&shared.pipelines.kv_store);
    pass.set_bind_group(0, bg, &[off]);
    pass.dispatch_workgroups((kv_dim.div_ceil(256).max(1)) as u32, 1, 1);
    Ok(())
}

/// Packed int8 KV store: one workgroup per kv head; `k_dst`/`v_dst` are word
/// offsets in the layer cache row for the slot.
#[allow(clippy::too_many_arguments)]
fn encode_kv_store_i8<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    shared: &'a MuseGlimmerGpuShared,
    writer: &mut ParamWriter,
    bg: &'a wgpu::BindGroup,
    kv_dim: usize,
    kv_heads: usize,
    k_src: u32,
    v_src: u32,
    k_dst: u32,
    v_dst: u32,
) -> Result<(), EngineError> {
    let params = KvStoreParams {
        kv_dim: kv_dim as u32,
        k_src,
        v_src,
        k_dst,
        v_dst,
        kv_heads: kv_heads as u32,
        _p1: 0,
        _p2: 0,
    };
    let off = writer.push(&params)?;
    let pipeline = shared
        .pipelines
        .kv_store_i8
        .as_ref()
        .ok_or_else(|| gpu_err("missing int8 KV store pipeline"))?;
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[off]);
    pass.dispatch_workgroups(kv_heads.max(1) as u32, 1, 1);
    Ok(())
}

fn encode_elem<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    shared: &'a MuseGlimmerGpuShared,
    writer: &mut ParamWriter,
    bg: &'a wgpu::BindGroup,
    n: usize,
    a_off: u32,
    b_off: u32,
    out_off: u32,
    mode: u32,
    f0: f32,
    f1: f32,
) -> Result<(), EngineError> {
    let params = ElemParams {
        n: n as u32,
        a_off,
        b_off,
        out_off,
        mode,
        f0,
        f1,
        _p0: 0,
    };
    let off = writer.push(&params)?;
    pass.set_pipeline(&shared.pipelines.elem);
    pass.set_bind_group(0, bg, &[off]);
    pass.dispatch_workgroups((n.div_ceil(256).max(1)) as u32, 1, 1);
    Ok(())
}

/// Bind groups of one runner, which differ in the weights and the KV layer.
struct BindGroups {
    plain: wgpu::BindGroup,
    /// Matrices of each layer in [`GpuLayer::matrices`] order.
    gemv: Vec<Vec<wgpu::BindGroup>>,
    kv: Vec<wgpu::BindGroup>,
    head: Option<wgpu::BindGroup>,
}

/// Full-GPU Muse-Glimmer runner (all layers + output head on the GPU).
pub struct MuseGlimmerGpuRunner {
    shared: Arc<MuseGlimmerGpuShared>,
    /// Tells the sequences of a model apart.
    number: u64,
    capacity: usize,
    pos: usize,
    high_water: usize,
    /// Rows of a key and a value per position of each GPU layer.
    kv_layers: Vec<wgpu::Buffer>,
    /// Of the sliding layers, with `high_water`.
    checkpoints: Checkpoints,
    act_layout: ActLayout,
    /// Tokens the GPU has not finished yet.
    queued: VecDeque<wgpu::SubmissionIndex>,
    act: wgpu::Buffer,
    uniform: wgpu::Buffer,
    uniform_stride: u64,
    uniform_slots: usize,
    uniform_data: Vec<u8>,
    readback: wgpu::Buffer,
    logits: Vec<f32>,
    groups: BindGroups,
    /// `kv_layers` for the kernels of [`prompt`].
    prompt_caches: Option<Arc<Vec<wgpu::BindGroup>>>,
    /// What the draft model knows of the sequence, if there is one.
    draft: Option<DraftCache>,
    /// Logits after each token of the last [`SpeculativeRunner::speculate`].
    rows: Vec<f32>,
    /// How likely the guesses in the next one are reached and right.
    chances: Vec<f32>,
    /// When it was the turn of the last prompt, and the position up to which it ran.
    prompt: (u64, usize),
    /// Where the prompt ends that is being read, as far as somebody said so.
    prompt_end: usize,
    /// Image rows of the current prompt.
    images: PromptImages,
}

impl InVram for MuseGlimmerGpuRunner {
    fn gpu(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.shared.device, &self.shared.queue)
    }

    fn rows(&self) -> Vec<Rows<'_>> {
        let bytes = muse_glimmer_gpu_kv_row_bytes(&self.shared.cfg, self.shared.kv_type);
        let layers = self.kv_layers.iter().zip(&self.shared.layers);
        layers
            .filter(|(_, layer)| !layer.sliding)
            .map(|(kv, _)| Rows::new(kv, bytes))
            .collect()
    }

    /// Before a window has wrapped around, only its first rows count.
    fn state(&self, _pos: usize, [high_water, ..]: Marks) -> Vec<(&wgpu::Buffer, u64)> {
        let cfg = &self.shared.cfg;
        let rows = cfg.ring_rows(self.capacity).min(high_water as usize);
        let bytes = rows as u64 * muse_glimmer_gpu_kv_row_bytes(cfg, self.shared.kv_type);
        let layers = self.sliding_layers();
        layers.into_iter().map(|kv| (kv, bytes)).collect()
    }

    /// The last position ever written, which says what the windows still hold.
    fn marks(&self) -> Marks {
        [self.high_water as u32, 0, 0]
    }

    fn checkpoints(&self) -> Option<&Checkpoints> {
        Some(&self.checkpoints)
    }

    fn at(&self) -> usize {
        self.pos
    }

    fn go_on(&mut self, tokens: &[u32], known: usize, [high_water, ..]: Marks) {
        self.checkpoints.forget_after(known);
        self.rewind_draft(known);
        self.images = PromptImages::default();
        self.pos = tokens.len();
        self.high_water = high_water as usize;
    }

    fn winds_back(&self, pos: usize) -> bool {
        self.check_rewind(pos).is_ok()
    }
}

impl MuseGlimmerGpuRunner {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: MuseGlimmerConfig,
        capacity: usize,
        gpu_layers: usize,
        vram_budget_mib: Option<u64>,
    ) -> Result<Self, EngineError> {
        Self::new_with_kv_type(
            gguf,
            cfg,
            capacity,
            gpu_layers,
            vram_budget_mib,
            KvCacheType::F16,
        )
    }

    pub fn new_with_kv_type(
        gguf: Arc<GgufFile>,
        cfg: MuseGlimmerConfig,
        capacity: usize,
        gpu_layers: usize,
        vram_budget_mib: Option<u64>,
        kv_type: KvCacheType,
    ) -> Result<Self, EngineError> {
        let budget_mib = vram_budget_mib.unwrap_or_else(|| {
            crate::gpu_memory::default_vram_budget_mib(DEFAULT_MUSE_VRAM_BUDGET_MIB, false)
        });
        let shared = MuseGlimmerGpuShared::new_with_kv_type(
            gguf, cfg, capacity, 1, gpu_layers, budget_mib, kv_type,
        )?;
        shared.create_runner()
    }

    fn ensure_full(&self) -> Result<(), EngineError> {
        if !self.shared.full_gpu {
            return Err(gpu_err(
                "partial Muse-Glimmer GPU runner returns hidden states; wrap it in MuseGlimmerHybridRunner",
            ));
        }
        Ok(())
    }

    /// The draft model forgets the tokens from position `pos` on.
    fn rewind_draft(&mut self, pos: usize) {
        if let Some(cache) = &mut self.draft {
            cache.rewind(pos);
        }
    }

    pub fn reset(&mut self) {
        self.checkpoints.forget_after(0);
        self.rewind_draft(0);
        self.pos = 0;
        self.high_water = 0;
        self.images = PromptImages::default();
    }

    pub(crate) fn check_rewind(&self, pos: usize) -> Result<(), EngineError> {
        let current = self.pos;
        if pos > current {
            return Err(EngineError::Inference(format!(
                "muse-glimmer gpu rewind position {pos} exceeds current position {current}"
            )));
        }
        if pos == current || pos == 0 {
            return Ok(());
        }
        for (layer, lw) in self.shared.layers.iter().enumerate() {
            if !lw.sliding {
                continue;
            }
            let ring_len = muse_glimmer_gpu_kv_rows(&self.shared.cfg, layer, self.capacity);
            let avail_start = self.high_water.saturating_sub(ring_len);
            let need_start = pos.saturating_sub(self.shared.cfg.sliding_window.saturating_sub(1));
            if avail_start > need_start {
                return Err(EngineError::UnsupportedFeature(
                    "muse-glimmer gpu rewind exceeds retained sliding window".into(),
                ));
            }
        }
        Ok(())
    }

    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        self.check_rewind(pos)?;
        if pos == self.pos {
            return Ok(());
        }
        if pos == 0 {
            self.reset();
            return Ok(());
        }
        self.checkpoints.forget_after(pos);
        self.rewind_draft(pos);
        self.images.truncate(pos);
        self.pos = pos;
        Ok(())
    }

    /// The layers that overwrite old positions.
    fn sliding_layers(&self) -> Vec<&wgpu::Buffer> {
        let layers = self.kv_layers.iter().zip(&self.shared.layers);
        layers
            .filter(|(_, layer)| layer.sliding)
            .map(|(kv, _)| kv)
            .collect()
    }

    /// Keep a copy of the state at this position, so that [`Self::wind_back`] can
    /// return to it.
    pub fn checkpoint(&mut self) {
        let shared = Arc::clone(&self.shared);
        let mut checkpoints = std::mem::take(&mut self.checkpoints);
        let state = self.sliding_layers();
        let marks = self.marks();
        checkpoints.save(&shared.device, &shared.queue, self.pos, &state, marks);
        self.checkpoints = checkpoints;
    }

    /// Go back to `pos` or, if its state is gone, to the last checkpoint before
    /// it, or to the start. Returns the position reached.
    pub fn wind_back(&mut self, pos: usize) -> usize {
        if pos >= self.pos {
            return self.pos;
        }
        if self.rewind(pos).is_ok() {
            return self.pos;
        }
        let shared = Arc::clone(&self.shared);
        let mut checkpoints = std::mem::take(&mut self.checkpoints);
        let state = self.sliding_layers();
        let restored = checkpoints.restore(&shared.device, &shared.queue, pos, &state);
        self.checkpoints = checkpoints;
        let Some((reached, [high_water, ..])) = restored else {
            self.reset();
            return 0;
        };
        self.images.truncate(pos);
        self.rewind_draft(reached);
        self.pos = reached;
        self.high_water = high_water as usize;
        reached
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Make room for `capacity` positions, keeping the current sequence. More
    /// positions than reserved at load time live in host memory if there is no video
    /// memory to spare.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity == self.capacity || capacity < self.pos {
            return Ok(());
        }
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let old = self.capacity;
        let act_layout = act_layout(cfg, capacity, shared.full_gpu)?;
        let resize = Resize::begin(&shared.device, &shared.queue);
        let act = resize.allocate("muse-act", act_layout.bytes, Placement::Vram)?;
        // While shrinking, some layers may already be small.
        self.capacity = old.min(capacity);
        let row_bytes = muse_glimmer_gpu_kv_row_bytes(cfg, shared.kv_type);
        self.prompt_caches = None;
        let mut result = Ok(());
        for (layer, kv) in self.kv_layers.iter_mut().enumerate() {
            let rows = muse_glimmer_gpu_kv_rows(cfg, layer, capacity);
            if rows == muse_glimmer_gpu_kv_rows(cfg, layer, old) {
                continue;
            }
            // A ring of another length has not wrapped around yet.
            let bytes = rows as u64 * row_bytes;
            let reserved = cfg.sliding[layer] || capacity <= shared.capacity;
            let placement = if reserved {
                Placement::Vram
            } else if shared.discrete {
                resize.place(bytes)
            } else {
                Placement::Host
            };
            let keep = self.pos as u64 * row_bytes;
            result = resize.replace(kv, "muse-kv-layer", bytes, keep, placement);
            if result.is_err() {
                break;
            }
            // The bind groups keep the replaced buffer alive.
            let (aux, weight) = (&shared.aux, &shared.dummy_weight);
            let buffers = [&self.uniform, &self.act, aux, weight, &*kv];
            self.groups.kv[layer] =
                bind_group(&shared.device, &shared.layout, "muse-kv-bg", buffers);
            resize.release_replaced();
        }
        if result.is_ok() {
            self.capacity = capacity;
            self.act = act;
            self.act_layout = act_layout;
            self.groups = shared.bind_groups(&self.uniform, &self.act, &self.kv_layers);
        }
        result
    }

    pub fn config(&self) -> &MuseGlimmerConfig {
        &self.shared.cfg
    }

    pub fn kv_type(&self) -> KvCacheType {
        self.shared.kv_type
    }

    pub fn kv_type_label(&self) -> &'static str {
        self.shared.kv_type.as_str()
    }

    pub fn kv_bytes(&self) -> usize {
        self.kv_bytes_at(self.capacity)
    }

    /// Exact per-slot GPU KV bytes at `capacity` for the GPU-owned layers.
    pub fn kv_bytes_at(&self, capacity: usize) -> usize {
        usize::try_from(muse_glimmer_gpu_kv_bytes(
            &self.shared.cfg,
            capacity,
            0,
            self.shared.gpu_layers,
            self.shared.kv_type,
        ))
        .unwrap_or(usize::MAX)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn summary(&self) -> MuseGlimmerGpuSummary {
        self.shared.summary()
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        self.ensure_full()?;
        if pos != self.pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if token as usize >= self.shared.cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        match self.pass(&[token], pos, 1, Wanted::Logits)? {
            Some((_, logits)) => self.logits = logits.floats()?,
            None => {
                self.run_forward(token, pos, true)?;
            }
        }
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
        self.images = PromptImages::new(embeds, &[], self.shared.cfg.n_embd)?;
        self.prefill_batch(tokens, start_pos, need_last_logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        self.ensure_full()?;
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
        let mut done = 0;
        while done < tokens.len() {
            let (rest, pos) = (&tokens[done..], start_pos + done);
            let wanted = usize::from(need_last_logits);
            if let Some((count, logits)) = self.pass(rest, pos, wanted, Wanted::Logits)? {
                let logits = logits.floats()?;
                if !logits.is_empty() {
                    self.logits = logits;
                }
                done += count;
                continue;
            }
            self.run_forward(rest[0], pos, need_last_logits && rest.len() == 1)?;
            done += 1;
        }
        Ok(if need_last_logits {
            Some(self.logits.clone())
        } else {
            None
        })
    }

    /// Tell that a prompt follows up to position `end`, in several parts. Short ones may go
    /// first if several sequences wait.
    pub(crate) fn expect_prompt(&mut self, end: usize) {
        self.prompt_end = end;
    }

    /// Prompt tokens that go through the layers together: 1 if the kernels for that do
    /// not fit the model or its memory.
    pub fn prompt_chunk(&self) -> usize {
        match self.shared.room.get() {
            None => prompt::TOKENS,
            Some(room) => room.map_or(1, |room| room.tokens),
        }
    }

    /// Run the first of `tokens` through the layers together and return how many. With
    /// them come the logits after the last `logits` of `tokens`, if all of them ran, or
    /// all hidden states if there are layers on the processor. If `logits` is the number
    /// of tokens, all that ran get some. `None` if the kernels for that cannot be used.
    ///
    /// Other sequences may take part in the pass. What is `wanted` may come instead of the
    /// logits.
    fn pass(
        &mut self,
        tokens: &[u32],
        pos: usize,
        logits: usize,
        wanted: Wanted,
    ) -> Result<Option<(usize, Found)>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let Some(room) = shared.room() else {
            return Ok(None);
        };
        let n_embd = shared.cfg.n_embd;
        let asked = tokens.len();
        // A few more show that a rest would follow.
        let tokens = &tokens[..asked.min(room.tokens + FEW_TO + 1)];
        let mut x = vec![0.0f32; tokens.len() * n_embd];
        let input = |(i, row): (usize, &mut [f32])| self.input_row(tokens[i], pos + i, row);
        if tokens.len() > FEW_TO {
            // The GPU has nothing to do until they are there.
            let rows = x.par_chunks_exact_mut(n_embd).enumerate();
            rows.try_for_each(input)?;
        } else {
            x.chunks_exact_mut(n_embd).enumerate().try_for_each(input)?;
        }
        let caches = match &self.prompt_caches {
            Some(caches) => Arc::clone(caches),
            None => {
                let pass = shared.prompt.lock().unwrap_or_else(PoisonError::into_inner);
                let OnDemand::Ready(pass) = &*pass else {
                    return Ok(None);
                };
                let caches = Arc::new(pass.cache_bindings(&shared, &self.kv_layers));
                Arc::clone(self.prompt_caches.insert(caches))
            }
        };
        // Steps of an answer do not count. They would make later prompts look very late.
        let is_prompt = logits != asked || asked > prompt::FEW;
        if is_prompt && (pos == 0 || pos != self.prompt.1) {
            self.prompt.0 = shared.prompts.fetch_add(1, Ordering::Relaxed);
        }
        let work = rounds::Work::Pass {
            x,
            tokens: tokens.len(),
            logits: if tokens.len() == asked { logits } else { 0 },
            wanted,
            caches,
            capacity: self.capacity,
            chances: std::mem::take(&mut self.chances),
            turn: rounds::turn(self.prompt.0, self.prompt_end.max(pos + asked) - pos),
        };
        let answer = self.join(pos, room, work);
        let ran = match &answer {
            Ok(rounds::Answer::Pass(count, _)) => *count,
            // Some layers may already have overwritten old positions.
            _ => tokens.len(),
        };
        self.high_water = self.high_water.max(pos + ran);
        match answer? {
            rounds::Answer::Pass(count, results) => {
                self.pos = pos + count;
                if is_prompt {
                    self.prompt.1 = self.pos;
                }
                Ok(Some((count, results)))
            }
            rounds::Answer::Guess { .. } => Err(gpu_err("guesses instead of a pass")),
        }
    }

    fn join(
        &mut self,
        start: usize,
        room: rounds::Room,
        work: rounds::Work,
    ) -> Result<rounds::Answer, EngineError> {
        let draft = self.draft.take();
        let had_draft = draft.is_some();
        let job = rounds::Job { start, draft, work };
        let done = self.shared.join(self.number, room, job);
        match done {
            Ok(done) => {
                self.draft = done.draft;
                done.result
            }
            Err(err) => {
                // It got lost with the pass.
                if let Some(model) = self.shared.draft.get().filter(|_| had_draft) {
                    let model = model.read().unwrap_or_else(PoisonError::into_inner);
                    self.draft = Some(model.new_cache()?);
                }
                Err(err)
            }
        }
    }

    /// Guesses of the draft model for up to `count` tokens after `anchor`, the token that
    /// comes next. None if there is no such model, or it does not know the text.
    fn guess(
        &mut self,
        anchor: u32,
        count: usize,
        taste: Option<&Taste>,
    ) -> Result<Vec<Draft>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let (Some(Some(room)), Some(model), true) =
            (shared.room.get(), shared.draft.get(), self.draft.is_some())
        else {
            return Ok(Vec::new());
        };
        let count = count.min(prompt::FEW - 1);
        if count == 0 {
            return Ok(Vec::new());
        }
        let work = rounds::Work::Guess { anchor, count };
        let answer = self.join(self.pos, *room, work)?;
        let rounds::Answer::Guess { candidates, gates } = answer else {
            return Err(gpu_err("a pass instead of guesses"));
        };
        let model = model.read().unwrap_or_else(PoisonError::into_inner);
        model.choose(anchor, &candidates, &gates, taste)
    }

    /// Normalised embedding of the token at `pos`, or the row of its image.
    fn input_row(&self, token: u32, pos: usize, out: &mut [f32]) -> Result<(), EngineError> {
        let (cfg, gguf) = (&self.shared.cfg, &self.shared.gguf);
        let embed = gguf.tensor_row_f32("token_embd.weight", token as usize)?;
        if embed.len() != cfg.n_embd {
            return Err(gpu_err(format!(
                "embedding row has {} values, expected {}",
                embed.len(),
                cfg.n_embd
            )));
        }
        rms_norm_none(self.images.row(pos).unwrap_or(&embed), cfg.rms_eps, out);
        Ok(())
    }

    /// The final norm, the output matrix and the scaling of the logits for the hidden
    /// state in `act.x`, and their way to the host.
    fn encode_logits(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        shared: &MuseGlimmerGpuShared,
        writer: &mut ParamWriter,
    ) -> Result<(), EngineError> {
        let (cfg, act, groups) = (&shared.cfg, &self.act_layout, &self.groups);
        let missing = |what: &str| gpu_err(format!("missing {what}"));
        let out_norm = shared.aux_layout.output_norm;
        let out_norm = out_norm.ok_or_else(|| missing("output_norm aux offset"))?;
        let head = shared.head.as_ref();
        let head = head.ok_or_else(|| missing("output head matrix"))?;
        let head_bg = groups.head.as_ref();
        let head_bg = head_bg.ok_or_else(|| missing("output head bind group"))?;
        let logits = act.logits.ok_or_else(|| missing("logits scratch offset"))?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("muse-logits-pass"),
            timestamp_writes: None,
        });
        encode_rmsnorm(
            &mut pass,
            shared,
            writer,
            &groups.plain,
            cfg.n_embd,
            act.x,
            act.h,
            out_norm,
            true,
            cfg.rms_eps,
        )?;
        encode_gemv(&mut pass, shared, writer, head_bg, head, act.h, logits)?;
        encode_elem(
            &mut pass,
            shared,
            writer,
            &groups.plain,
            cfg.n_vocab,
            logits,
            logits,
            logits,
            3,
            cfg.logit_scale.unwrap_or(1.0),
            cfg.final_logit_softcap.unwrap_or(0.0),
        )?;
        drop(pass);
        let from = u64::from(logits) * 4;
        let bytes = (cfg.n_vocab * 4) as u64;
        encoder.copy_buffer_to_buffer(&self.act, from, &self.readback, 0, bytes);
        Ok(())
    }

    fn read_logits(&mut self) -> Result<(), EngineError> {
        let n_vocab = self.shared.cfg.n_vocab;
        let values = read_floats(&self.shared.device, &self.readback, n_vocab)?;
        self.logits.copy_from_slice(&values);
        Ok(())
    }

    pub(crate) fn forward_hidden(
        &mut self,
        token: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if self.shared.full_gpu {
            return Err(gpu_err(
                "full Muse-Glimmer GPU runner produces logits; use forward_token",
            ));
        }
        if pos != self.pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if let Some((_, hidden)) = self.pass(&[token], pos, 0, Wanted::Logits)? {
            return hidden.floats();
        }
        let hidden = self.run_forward(token, pos, false)?;
        hidden.ok_or_else(|| gpu_err("partial GPU runner did not return a hidden state"))
    }

    fn run_forward(
        &mut self,
        token: u32,
        pos: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        if token as usize >= cfg.n_vocab {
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
        let mut x0 = vec![0.0f32; cfg.n_embd];
        self.input_row(token, pos, &mut x0)?;
        let data = std::mem::take(&mut self.uniform_data);
        let mut writer = ParamWriter::new(data, self.uniform_stride, self.uniform_slots);
        let hidden = cfg.n_embd;
        let hd = cfg.head_dim;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let kv_dim = cfg.kv_dim();
        let q_dim = cfg.q_dim();
        let n_ff = cfg.n_ff;
        let group = n_head / n_head_kv;
        let inv_off = shared.aux_layout.inv_freq;
        let half = cfg.rope_dim / 2;
        let scale = 1.0 / (hd as f32).sqrt();
        let act = self.act_layout;
        let groups = &self.groups;
        let full = shared.full_gpu;
        let need_hidden_readback = !full;
        // Capture validation/OOM errors from encoding, uniform upload and queue
        // submission as clean EngineErrors (state only advances after success).
        let scopes = ErrorScope::new(&shared.device);
        let mut submitted = None;
        let mut encode_result = Ok(());
        let mut uniforms_sent = 0usize;
        shared
            .queue
            .write_buffer(&self.act, act.x as u64 * 4, bytemuck::cast_slice(&x0));
        for first in (0..shared.gpu_layers).step_by(MUSE_SUBMIT_LAYERS) {
            let end = (first + MUSE_SUBMIT_LAYERS).min(shared.gpu_layers);
            let last = end == shared.gpu_layers;
            let encoded = (|| -> Result<wgpu::CommandBuffer, EngineError> {
                let mut encoder =
                    shared
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("muse-forward"),
                        });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("muse-forward-pass"),
                        timestamp_writes: None,
                    });
                    for layer in first..end {
                        let lw = &shared.layers[layer];
                        let kv_bg = &groups.kv[layer];
                        let ring_len = muse_glimmer_gpu_kv_rows(cfg, layer, self.capacity);
                        encode_rmsnorm(
                            &mut pass,
                            &shared,
                            &mut writer,
                            &groups.plain,
                            hidden,
                            act.x,
                            act.h,
                            lw.attn_norm,
                            true,
                            cfg.rms_eps,
                        )?;
                        let act = ActLayout {
                            v: act.v + lw.attn_at[0] as u32,
                            q: act.v + lw.attn_at[1] as u32,
                            k: act.v + lw.attn_at[2] as u32,
                            gate: act.v + lw.attn_at[3] as u32,
                            ..act
                        };
                        let mut to = self.act_layout.v;
                        let mut gems = groups.gemv[layer].iter();
                        let mut next_bg = || {
                            gems.next()
                                .ok_or_else(|| gpu_err("missing layer matrix bind group"))
                        };
                        for matrix in &lw.attn_in {
                            encode_gemv(
                                &mut pass,
                                &shared,
                                &mut writer,
                                next_bg()?,
                                matrix,
                                act.h,
                                to,
                            )?;
                            to += matrix.rows as u32;
                        }
                        encode_qk_norm(
                            &mut pass,
                            &shared,
                            &mut writer,
                            &groups.plain,
                            n_head,
                            hd,
                            act.q,
                            act.q,
                            lw.q_norm,
                            cfg.rms_eps,
                        )?;
                        encode_qk_norm(
                            &mut pass,
                            &shared,
                            &mut writer,
                            &groups.plain,
                            n_head_kv,
                            hd,
                            act.k,
                            act.k,
                            lw.k_norm,
                            cfg.rms_eps,
                        )?;
                        if lw.sliding {
                            encode_rope(
                                &mut pass,
                                &shared,
                                &mut writer,
                                &groups.plain,
                                pos,
                                n_head,
                                hd,
                                half,
                                act.q,
                                inv_off,
                            )?;
                            encode_rope(
                                &mut pass,
                                &shared,
                                &mut writer,
                                &groups.plain,
                                pos,
                                n_head_kv,
                                hd,
                                half,
                                act.k,
                                inv_off,
                            )?;
                        }
                        let int8 = shared.kv_type == KvCacheType::Int8;
                        let kv_row_words = kv_dim / 2 + 2 * n_head_kv;
                        let slot = if lw.sliding { pos % ring_len } else { pos };
                        // A row holds the key and the value (and int8 scales) of a position.
                        if int8 {
                            let k_dst = slot * kv_row_words;
                            encode_kv_store_i8(
                                &mut pass,
                                &shared,
                                &mut writer,
                                kv_bg,
                                kv_dim,
                                n_head_kv,
                                act.k,
                                act.v,
                                k_dst as u32,
                                (k_dst + kv_dim / 4) as u32,
                            )?;
                        } else {
                            let row = 2 * kv_dim;
                            encode_kv_store(
                                &mut pass,
                                &shared,
                                &mut writer,
                                kv_bg,
                                kv_dim,
                                act.k,
                                act.v,
                                (slot * row) as u32,
                                (slot * row + kv_dim) as u32,
                            )?;
                        }
                        let start = if lw.sliding {
                            window_start(pos, cfg.sliding_window)
                        } else {
                            0
                        };
                        let parts = gpu_attention::parts(pos + 1 - start, gpu_attention::SPLITS);
                        if let Some([part, join]) =
                            shared.pipelines.split_attn.as_ref().filter(|_| parts > 1)
                        {
                            let params = AttendParams {
                                q: act.q / 4,
                                out: act.attn_out / 4,
                                keys: 0,
                                values: (kv_dim / 4) as u32,
                                kv_heads: n_head_kv as u32,
                                kv_step: if int8 {
                                    kv_row_words as u32
                                } else {
                                    (kv_dim / 2) as u32
                                },
                                scale,
                                parts: act.scores / 4,
                                span: ring_len as u32,
                                window: if lw.sliding {
                                    cfg.sliding_window as u32
                                } else {
                                    u32::MAX
                                },
                                start: pos as u32,
                                tokens: 1,
                                ..Default::default()
                            };
                            let off = writer.push(&params)?;
                            pass.set_bind_group(0, kv_bg, &[off]);
                            pass.set_pipeline(part);
                            pass.dispatch_workgroups(n_head_kv as u32, parts, 1);
                            pass.set_pipeline(join);
                            pass.dispatch_workgroups(n_head as u32, 1, 1);
                        } else {
                            let attn_params = AttnParams {
                                pos: pos as u32,
                                start: start as u32,
                                n_q_head: n_head as u32,
                                n_kv_head: n_head_kv as u32,
                                group: group as u32,
                                head_dim: hd as u32,
                                q_off: act.q,
                                out_off: act.attn_out,
                                scores_off: act.scores,
                                score_stride: act.score_stride as u32,
                                k_cache_off: 0,
                                v_cache_off: if int8 {
                                    (kv_dim / 4) as u32
                                } else {
                                    kv_dim as u32
                                },
                                row_stride: if int8 {
                                    kv_row_words as u32
                                } else {
                                    (2 * kv_dim) as u32
                                },
                                scale,
                                is_ring: u32::from(lw.sliding),
                                span: ring_len as u32,
                                _p0: 0,
                                _p1: 0,
                                _p2: 0,
                                _p3: 0,
                            };
                            let off = writer.push(&attn_params)?;
                            let attn_pipeline = if int8 {
                                shared
                                    .pipelines
                                    .attn_i8
                                    .as_ref()
                                    .ok_or_else(|| gpu_err("missing int8 attention pipeline"))?
                            } else {
                                &shared.pipelines.attn
                            };
                            pass.set_pipeline(attn_pipeline);
                            pass.set_bind_group(0, kv_bg, &[off]);
                            pass.dispatch_workgroups(n_head as u32, 1, 1);
                        }
                        encode_elem(
                            &mut pass,
                            &shared,
                            &mut writer,
                            &groups.plain,
                            q_dim,
                            act.attn_out,
                            act.gate,
                            act.attn_out,
                            0,
                            0.0,
                            0.0,
                        )?;
                        encode_gemv(
                            &mut pass,
                            &shared,
                            &mut writer,
                            next_bg()?,
                            &lw.attn_output,
                            act.attn_out,
                            act.proj,
                        )?;
                        encode_rmsnorm(
                            &mut pass,
                            &shared,
                            &mut writer,
                            &groups.plain,
                            hidden,
                            act.proj,
                            act.h,
                            lw.post_attn,
                            true,
                            cfg.post_norm_eps,
                        )?;
                        encode_elem(
                            &mut pass,
                            &shared,
                            &mut writer,
                            &groups.plain,
                            hidden,
                            act.x,
                            act.h,
                            act.x,
                            2,
                            0.0,
                            0.0,
                        )?;
                        encode_rmsnorm(
                            &mut pass,
                            &shared,
                            &mut writer,
                            &groups.plain,
                            hidden,
                            act.x,
                            act.h,
                            lw.ffn_norm,
                            true,
                            cfg.rms_eps,
                        )?;
                        for (matrix, out) in lw.ffn_in.iter().zip([act.ffn_gate, act.ffn_up]) {
                            encode_gemv(
                                &mut pass,
                                &shared,
                                &mut writer,
                                next_bg()?,
                                matrix,
                                act.h,
                                out,
                            )?;
                        }
                        encode_elem(
                            &mut pass,
                            &shared,
                            &mut writer,
                            &groups.plain,
                            n_ff,
                            act.ffn_gate,
                            act.ffn_up,
                            act.ffn_gate,
                            1,
                            0.0,
                            0.0,
                        )?;
                        encode_gemv(
                            &mut pass,
                            &shared,
                            &mut writer,
                            next_bg()?,
                            &lw.ffn_down,
                            act.ffn_gate,
                            act.proj,
                        )?;
                        encode_rmsnorm(
                            &mut pass,
                            &shared,
                            &mut writer,
                            &groups.plain,
                            hidden,
                            act.proj,
                            act.h,
                            lw.post_ffw,
                            true,
                            cfg.post_norm_eps,
                        )?;
                        encode_elem(
                            &mut pass,
                            &shared,
                            &mut writer,
                            &groups.plain,
                            hidden,
                            act.x,
                            act.h,
                            act.x,
                            2,
                            0.0,
                            0.0,
                        )?;
                    }
                }
                if last && full && want_logits {
                    self.encode_logits(&mut encoder, &shared, &mut writer)?;
                } else if last && need_hidden_readback {
                    encoder.copy_buffer_to_buffer(
                        &self.act,
                        act.x as u64 * 4,
                        &self.readback,
                        0,
                        (hidden * 4) as u64,
                    );
                }
                Ok(encoder.finish())
            })();
            match encoded {
                Ok(commands) => {
                    shared.queue.write_buffer(
                        &self.uniform,
                        uniforms_sent as u64,
                        &writer.data[uniforms_sent..],
                    );
                    uniforms_sent = writer.data.len();
                    submitted = Some(shared.queue.submit(Some(commands)));
                }
                Err(error) => {
                    encode_result = Err(error);
                    break;
                }
            }
        }
        let scope_result = scopes.finish();
        if submitted.is_some() {
            // Some layers may already have overwritten their ring slot for
            // `pos`, so a failed token still limits later rewinds.
            self.high_water = self.high_water.max(pos + 1);
        }
        let mut data = writer.data;
        data.clear();
        self.uniform_data = data;
        if let Err(errors) = scope_result {
            return Err(scope_failure(
                errors,
                |err| {
                    format!(
                        "out of memory during Muse-Glimmer forward at position {pos} (ctx {}, {} GPU layers): {err}; lower --ctx-size/--max-slots/--gpu-layers or use --device cpu",
                        self.capacity, shared.gpu_layers
                    )
                },
                |err| {
                    format!(
                        "wgpu validation error during Muse-Glimmer forward at position {pos}: {err}"
                    )
                },
            ));
        }
        encode_result?;
        let result = if full && want_logits {
            self.read_logits()?;
            None
        } else if need_hidden_readback {
            Some(read_floats(&shared.device, &self.readback, hidden)?)
        } else {
            self.queued.extend(submitted);
            if self.queued.len() > MUSE_QUEUED_TOKENS {
                if let Some(oldest) = self.queued.pop_front() {
                    let wait = wgpu::Maintain::WaitForSubmissionIndex(oldest);
                    let _ = shared.device.poll(wait);
                }
            }
            None
        };
        self.pos = pos + 1;
        Ok(result)
    }
}

impl MuseGlimmerGpuRunner {
    /// Load a draft model for all `runners`, which share a model.
    pub(crate) fn load_draft(
        mut runners: Vec<&mut Self>,
        file: DraftFile,
    ) -> Result<(), EngineError> {
        let Some(first) = runners.first() else {
            return Ok(());
        };
        let shared = Arc::clone(&first.shared);
        let later = prompt::estimated_bytes(&shared.cfg, true);
        file.has_room(&shared.device, runners.len(), later)?;
        let model = DraftModel::new(&shared.device, &shared.queue, file)?;
        let room = shared.room();
        let room = room.ok_or_else(|| gpu_err("there are no kernels for a draft model"))?;
        if model.cfg.rows() < room.tokens {
            return Err(gpu_err("the window of the draft model is too short"));
        }
        let caches: Result<Vec<_>, _> = runners.iter().map(|_| model.new_cache()).collect();
        for (runner, cache) in runners.iter_mut().zip(caches?) {
            runner.draft = Some(cache);
        }
        let _ = shared.draft.set(RwLock::new(model));
        Ok(())
    }
}

impl MuseGlimmerGpuRunner {
    /// Whether matrix units of the GPU do the products.
    fn on_cores(&self) -> bool {
        matches!(self.shared.room.get(), Some(Some(room)) if room.mixed)
    }
}

impl SpeculativeRunner for MuseGlimmerGpuRunner {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn rewind(&mut self, len: usize) -> Result<(), EngineError> {
        Self::rewind(self, len)
    }

    fn can_draft(&self) -> bool {
        self.draft.is_some()
    }

    fn has_draft_model(&self) -> bool {
        self.draft.is_some()
    }

    // Measured on an RTX 4080 with a draft model of 0.8 GiB.
    fn draft_time(&self, count: usize) -> f32 {
        if self.on_cores() {
            0.16 + 0.01 * count as f32
        } else {
            0.13 + 0.03 * count as f32
        }
    }

    fn pass_time(&self, tokens: usize) -> f32 {
        let extra = tokens.saturating_sub(1) as f32;
        if self.on_cores() {
            1.0 + 0.012 * extra
        } else {
            1.0 + 0.08 * extra + 0.008 * extra * extra
        }
    }

    fn draft(
        &mut self,
        anchor: u32,
        count: usize,
        taste: Option<&Taste>,
    ) -> Result<Vec<Draft>, EngineError> {
        self.guess(anchor, count, taste)
    }

    fn expect(&mut self, chances: &[f32]) {
        self.chances = chances.to_vec();
    }

    fn speculate(&mut self, tokens: &[u32], need: Need<'_>) -> Result<Speculation, EngineError> {
        self.ensure_full()?;
        let n_vocab = self.shared.cfg.n_vocab;
        let room = self.capacity.saturating_sub(self.pos);
        let tokens = &tokens[..tokens.len().min(room).min(prompt::FEW)];
        if let Some(&token) = tokens.iter().find(|&&token| token as usize >= n_vocab) {
            return Err(EngineError::InvalidToken(token));
        }
        let Some(&first) = tokens.first() else {
            return Err(EngineError::ContextLengthExceeded {
                needed: self.pos + 1,
                capacity: self.capacity,
            });
        };
        let wanted = match need {
            Need::Greedy => Wanted::Greedy,
            Need::Choice(taste) => Wanted::Choice(taste.clone()),
            Need::Logits => Wanted::Logits,
        };
        self.rows.clear();
        let found = match self.pass(tokens, self.pos, tokens.len(), wanted)? {
            Some((_, found)) => found,
            None => Found::Floats(self.forward_token(first, self.pos)?.to_vec()),
        };
        Ok(match found {
            Found::Lists(lists) => Speculation {
                greedy: lists.iter().map(|list| list.tokens[0].0).collect(),
                lists,
                ..Speculation::default()
            },
            Found::Floats(rows) => {
                let greedy = rows.chunks_exact(n_vocab).map(argmax).collect();
                if !matches!(need, Need::Greedy) {
                    self.rows = rows;
                }
                Speculation {
                    greedy,
                    ..Speculation::default()
                }
            }
        })
    }

    fn logit_rows(&self) -> &[f32] {
        &self.rows
    }
}

/// Hybrid Muse-Glimmer runner: GPU prefix `0..split` + unchanged CPU tail
/// `split..n_layer` (including final norm/head) advancing in lockstep.
pub struct MuseGlimmerHybridRunner {
    gpu: MuseGlimmerGpuRunner,
    cpu: MuseGlimmerRunner,
    capacity: usize,
}

impl MuseGlimmerHybridRunner {
    /// Copies of the conversation.
    pub(crate) fn keeps<R>(&mut self, then: impl FnOnce(&mut dyn Keeps) -> R) -> R {
        then(&mut Both(
            &mut Vram(&mut self.gpu),
            &mut Memory(&mut self.cpu),
        ))
    }

    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: MuseGlimmerConfig,
        capacity: usize,
        gpu_layers: usize,
        vram_budget_mib: Option<u64>,
    ) -> Result<Self, EngineError> {
        Self::new_with_kv_type(
            gguf,
            cfg,
            capacity,
            gpu_layers,
            vram_budget_mib,
            KvCacheType::F16,
        )
    }

    pub fn new_with_kv_type(
        gguf: Arc<GgufFile>,
        cfg: MuseGlimmerConfig,
        capacity: usize,
        gpu_layers: usize,
        vram_budget_mib: Option<u64>,
        kv_type: KvCacheType,
    ) -> Result<Self, EngineError> {
        if gpu_layers == 0 || gpu_layers >= cfg.n_layer {
            return Err(gpu_err(format!(
                "hybrid GPU layer count {gpu_layers} must be in 1..{}",
                cfg.n_layer
            )));
        }
        let budget_mib = vram_budget_mib.unwrap_or_else(|| {
            crate::gpu_memory::default_vram_budget_mib(DEFAULT_MUSE_VRAM_BUDGET_MIB, false)
        });
        let cpu =
            MuseGlimmerRunner::new_range(Arc::clone(&gguf), cfg.clone(), capacity, gpu_layers)?;
        let shared = MuseGlimmerGpuShared::new_with_kv_type(
            gguf, cfg, capacity, 1, gpu_layers, budget_mib, kv_type,
        )?;
        let gpu = shared.create_runner()?;
        Ok(Self { gpu, cpu, capacity })
    }

    pub(crate) fn from_parts(
        gpu: MuseGlimmerGpuRunner,
        cpu: MuseGlimmerRunner,
        capacity: usize,
    ) -> Self {
        Self { gpu, cpu, capacity }
    }

    pub fn reset(&mut self) {
        self.gpu.reset();
        self.cpu.reset();
    }

    pub(crate) fn check_rewind(&self, pos: usize) -> Result<(), EngineError> {
        if pos > self.gpu.position() {
            return Err(gpu_err(format!(
                "hybrid rewind position {pos} exceeds current position {}",
                self.gpu.position()
            )));
        }
        if pos == self.gpu.position() || pos == 0 {
            return Ok(());
        }
        self.gpu.check_rewind(pos)?;
        self.cpu.check_rewind(pos)
    }

    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        self.check_rewind(pos)?;
        if pos == self.gpu.position() {
            return Ok(());
        }
        if pos == 0 {
            self.reset();
            return Ok(());
        }
        self.gpu.rewind(pos)?;
        self.cpu.rewind(pos)?;
        Ok(())
    }

    pub fn position(&self) -> usize {
        self.gpu.position()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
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

    pub fn config(&self) -> &MuseGlimmerConfig {
        self.gpu.config()
    }

    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F32
    }

    pub fn kv_type_label(&self) -> &'static str {
        if self.gpu.kv_type() == KvCacheType::Int8 {
            "int8 on the GPU, f32 on the CPU"
        } else {
            "f16 on the GPU, f32 on the CPU"
        }
    }

    pub fn kv_bytes(&self) -> usize {
        self.kv_bytes_at(self.capacity)
    }

    /// Exact per-slot hybrid KV bytes at `capacity`: GPU prefix KV + CPU tail KV.
    pub fn kv_bytes_at(&self, capacity: usize) -> usize {
        self.gpu_kv_bytes_at(capacity)
            .saturating_add(self.cpu_kv_bytes_at(capacity))
    }

    pub fn gpu_kv_bytes_at(&self, capacity: usize) -> usize {
        self.gpu.kv_bytes_at(capacity)
    }

    pub fn cpu_kv_bytes_at(&self, capacity: usize) -> usize {
        self.cpu.state_bytes_at(capacity)
    }

    pub fn logits(&self) -> &[f32] {
        self.cpu.logits()
    }

    pub fn summary(&self) -> MuseGlimmerGpuSummary {
        self.gpu.summary()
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
                "position mismatch: expected {pos}, cpu tail is at {}",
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
        if let Err(error) = self.cpu.forward_from_hidden(&hidden, pos, need_logits) {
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
        for &token in tokens {
            if token as usize >= self.gpu.config().n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let mut done = 0;
        while done < tokens.len() {
            let (rest, pos) = (&tokens[done..], start_pos + done);
            match self.prefill_chunk(rest, pos, need_last_logits) {
                Ok(Some(0)) => return Ok(None),
                Ok(Some(count)) => done += count,
                Ok(None) => {
                    self.forward_inner(rest[0], pos, need_last_logits && rest.len() == 1)?;
                    done += 1;
                }
                Err(error) => {
                    self.reset();
                    return Err(error);
                }
            }
        }
        Ok(if need_last_logits {
            Some(self.cpu.logits().to_vec())
        } else {
            None
        })
    }

    /// Run the first of `tokens` through all layers together and return how many: 0 if
    /// the request was cancelled, `None` if they have to go one by one.
    fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<usize>, EngineError> {
        if self.cpu.position() != pos {
            return Err(gpu_err(format!(
                "position mismatch: expected {pos}, cpu tail is at {}",
                self.cpu.position()
            )));
        }
        let Some((count, hidden)) = self.gpu.pass(tokens, pos, 0, Wanted::Logits)? else {
            return Ok(None);
        };
        let want = need_last_logits && count == tokens.len();
        if self.cpu.forward_from_hidden(&hidden.floats()?, pos, want)? {
            return Ok(Some(count));
        }
        // The layers on the processor may have stopped anywhere.
        let done = self.cpu.position();
        self.gpu.pos = done;
        Ok(Some(0))
    }

    /// Prompt tokens that go through the layers together.
    pub fn prompt_chunk(&self) -> usize {
        self.gpu.prompt_chunk()
    }
}

// ---------------------------------------------------------------------------
// Engine integration helpers
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_shared(
    gguf: Arc<GgufFile>,
    cfg: MuseGlimmerConfig,
    capacity: usize,
    slots: usize,
    layers: usize,
    budget_mib: u64,
    kv_type: KvCacheType,
) -> Result<Arc<MuseGlimmerGpuShared>, EngineError> {
    MuseGlimmerGpuShared::new_with_kv_type(gguf, cfg, capacity, slots, layers, budget_mib, kv_type)
}

pub(crate) fn shared_create_runner(
    shared: &Arc<MuseGlimmerGpuShared>,
) -> Result<MuseGlimmerGpuRunner, EngineError> {
    shared.create_runner()
}

pub(crate) fn shared_label(shared: &Arc<MuseGlimmerGpuShared>) -> String {
    shared.label()
}

pub(crate) fn shared_layers(shared: &Arc<MuseGlimmerGpuShared>) -> usize {
    shared.gpu_layers
}

pub(crate) fn shared_full_gpu(shared: &Arc<MuseGlimmerGpuShared>) -> bool {
    shared.full_gpu
}

// Keep the serde import used in case the summary derives are inspected by
// tooling; the GPU summary itself lives in config.rs.
const _: fn() = || {
    fn assert_serde<T: Serialize + for<'de> Deserialize<'de>>() {}
    assert_serde::<MuseGlimmerGpuSummary>();
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The IQ4_XS kernel evaluates the non-linear table as a rounded quartic.
    /// Check it against the table with fused and with separate multiply-adds,
    /// since WGSL lets an implementation choose either for `fma`.
    #[test]
    fn iq4_quartic_reproduces_table() {
        const TABLE: [f32; 16] = [
            -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
            69.0, 89.0, 113.0,
        ];
        let shader = include_str!("../shaders/muse_gemv.wgsl");
        let coeffs = [
            103.9299545288086f32,
            -288.36676025390625,
            -109.7056655883789,
            1055.575439453125,
        ];
        for c in coeffs {
            assert!(
                shader.contains(&format!("vec4<f32>({:?})", c as f64)),
                "{c}"
            );
        }
        assert!(shader.contains("fma(h, f, vec4<f32>(12582024.0)) - vec4<f32>(12582912.0)"));
        for (n, want) in TABLE.iter().enumerate() {
            let f = f32::from_bits(0x3f80_0000 | ((n as u32) << 19));
            assert_eq!(f, 1.0 + n as f32 / 16.0);
            let fused = coeffs[1..].iter().fold(coeffs[0], |h, c| h.mul_add(f, *c));
            assert_eq!(fused.mul_add(f, 12_582_024.0) - 12_582_912.0, *want);
            let split = coeffs[1..].iter().fold(coeffs[0], |h, c| h * f + c);
            assert_eq!((split * f + 12_582_024.0) - 12_582_912.0, *want);
        }
    }

    #[test]
    fn error_scopes_capture_validation_errors_and_clean_ops() {
        // A device of its own, since the scopes would also be those of all other tests.
        let Some(gpu) = crate::gpu_headless::open() else {
            eprintln!("skipping error_scopes_capture_validation_errors_and_clean_ops: no usable wgpu adapter");
            return;
        };
        let (device, queue) = (Arc::new(gpu.device), gpu.queue);
        let scopes = ErrorScope::new(&device);
        let src = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("muse-test-src"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("muse-test-dst"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("muse-test-bad-copy"),
        });
        encoder.copy_buffer_to_buffer(&src, 0, &dst, 0, 8);
        queue.submit(Some(encoder.finish()));
        let errors = scopes
            .finish()
            .expect_err("out-of-bounds copy validation must be captured");
        let message = scope_failure(
            errors,
            |err| format!("out of memory: {err}"),
            |err| format!("validation: {err}"),
        )
        .to_string();
        assert!(message.contains("validation:"), "{message}");

        let scopes = ErrorScope::new(&device);
        let _small = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("muse-test-small"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        assert!(
            scopes.finish().is_ok(),
            "valid device ops must leave scopes empty"
        );
    }

    #[test]
    fn oom_message_is_card_mismatch_and_retry_halves_prefix() {
        let msg =
            oom_allocation_message(50, 52, 512, DEFAULT_MUSE_VRAM_BUDGET_MIB, "Out of memory");
        assert!(msg.contains("50/52 layers"), "{msg}");
        assert!(msg.contains("15,360 MiB"), "{msg}");
        assert!(msg.contains("16 GB card"), "{msg}");
        assert!(
            msg.contains("cannot fix an out-of-memory allocation"),
            "{msg}"
        );
        assert!(!msg.contains("or raise --vram-budget-mib"), "{msg}");
        assert!(is_out_of_memory_error(&gpu_err(msg)));

        let mut seq = Vec::new();
        let mut layers = 50usize;
        while let Some(next) = reduced_prefix_layers(layers) {
            seq.push(next);
            layers = next;
        }
        assert_eq!(seq, vec![25, 12, 6, 3, 1]);
        assert_eq!(reduced_prefix_layers(1), None);
        assert_eq!(reduced_prefix_layers(0), None);
    }
}
