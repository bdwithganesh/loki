//! Pure-Rust GPU compute backend built on `wgpu` + WGSL shaders.
//!
//! Weights are uploaded once at load time in the configured GPU weight format
//! (packed f16 by default, full f32, or per-row blockwise Q8_0) and kept in
//! storage buffers. Each token performs the whole transformer forward pass on
//! the GPU: embedding lookup -> per-layer RMSNorm/QKV projections/RoPE/KV
//! store/attention/FFN/residuals -> output norm + vocabulary projection. Only
//! the final logits are copied back to the CPU for sampling.
//!
//! The backend supports dense architectures (`llama`, `mistral`, `qwen2`,
//! `qwen3`) and top-k MoE architectures (`qwen3moe`, `mixtral`) with
//! host-orchestrated routing and a shared GPU expert cache (`gpu_moe.rs`).

use std::borrow::Cow;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use loki_gguf::GgufFile;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::config::{split_rotary_pairs, GpuWeightFormat, KvCacheType, ModelConfig};
use crate::forward::build_rope_freqs;
use crate::gpu_attention;
use crate::gpu_context::{Placement, Resize};
use crate::gpu_memory::WeightBuffer;
use crate::gpu_stream::OnDemand;
use crate::keeps::{InVram, Marks, Rows};
use crate::kv_page::{KvPagingRequest, KvPagingStats, RestoreKvFailure};
use crate::weights::{layer_flags, load_optional_vector, load_vector, validate_model};
use crate::EngineError;

#[path = "gpu_moe.rs"]
mod moe_gpu;
#[path = "gpu_paged.rs"]
mod paged;
mod prompt;
mod rows;
mod stored;

use moe_gpu::{GpuMoe, MoeRunnerState};
#[cfg(test)]
pub(crate) use moe_gpu::{GPU_MOE_TEST_LOCK, TEST_UPLOAD_RING_DISABLED};

/// Workgroup widths of the four-row dense kernels.
pub(crate) const GEMV4_LANES: [usize; 3] = [32, 64, 128];
/// Invocations per dispatch needed to keep a large GPU busy.
const GEMV4_FILL: usize = 65_536;

/// Index into [`GEMV4_LANES`] for a projection: few rows need wide workgroups.
pub(crate) fn gemv4_width(rows: usize) -> usize {
    GEMV4_LANES
        .iter()
        .position(|lanes| rows / 4 * lanes >= GEMV4_FILL)
        .unwrap_or(GEMV4_LANES.len() - 1)
}

/// Whether a projection fits the four-row kernels of `quant_gemv4.wgsl`.
/// Callers check the block size of the weight type.
pub(crate) fn fits_gemv4(rows: usize, cols: usize, offsets: [u32; 2]) -> bool {
    rows % 4 == 0 && cols % 64 == 0 && offsets.iter().all(|offset| offset % 4 == 0)
}

/// `quant_gemv4.wgsl` with a `gemv4_<kind>_<lanes>` entry per kind and width.
pub(crate) fn quant_gemv4_source(kinds: &[&str]) -> String {
    let (common, template) = include_str!("shaders/quant_gemv4.wgsl")
        .split_once("// ==== LANES kernels ====")
        .expect("quant_gemv4.wgsl has a LANES section");
    let mut out = format!("{QUANT_SEGMENTS_WGSL}{common}");
    for kind in kinds {
        for lanes in GEMV4_LANES {
            out.push_str(
                &template
                    .replace("KIND", kind)
                    .replace("LANES", &lanes.to_string()),
            );
        }
    }
    out
}

/// Dot-product decoders shared by the raw quantized-weight kernels; prepended to
/// shaders that declare the weight binding `B0`.
pub(crate) const QUANT_SEGMENTS_WGSL: &str = include_str!("shaders/quant_segments.wgsl");

/// Dense per-layer GPU-resident weight suffixes.
const DENSE_GPU_WEIGHT_SUFFIXES: [&str; 7] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];
/// MoE per-layer GPU-resident suffixes; expert tensors live in the shared
/// expert-cache pool instead.
const MOE_GPU_WEIGHT_SUFFIXES: [&str; 5] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate_inp.weight",
];

/// RAII unmap guard for GPU readback buffers. A panic while mapped data is
/// read or copied must still unmap the buffer, otherwise later `map_async`
/// calls fail wgpu validation.
pub(crate) struct ReadbackUnmap<'a> {
    buffer: &'a wgpu::Buffer,
}

impl Drop for ReadbackUnmap<'_> {
    fn drop(&mut self) {
        self.buffer.unmap();
    }
}

const WG: usize = 256;
const NO_BIAS: u32 = u32::MAX;
/// Serializes `request_device` calls within one process (see `GpuShared::new`).
pub(crate) static GPU_DEVICE_INIT_LOCK: Mutex<()> = Mutex::new(());

/// Create one fresh wgpu device/queue pair (production device lifecycle).
/// Serialized within the process because some drivers transiently fail
/// `request_device` when many devices initialize simultaneously.
pub(crate) fn create_gpu_device(
) -> Result<(GpuAdapterInfo, Arc<wgpu::Device>, Arc<wgpu::Queue>), String> {
    let _init_guard = GPU_DEVICE_INIT_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if device_lost() {
        return Err("the GPU driver was reset; start Loki again to use the GPU".to_owned());
    }
    release_unused_devices();
    let (adapter, adapter_info) = pick_adapter()?;
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("loki-gpu"),
            // Lets shaders read host-visible buffers in place (optional).
            required_features: adapter.features() & wgpu::Features::MAPPABLE_PRIMARY_BUFFERS,
            required_limits: limits.clone(),
        },
        None,
    ))
    .map_err(|e| format!("request_device failed on {}: {e}", adapter_info.name))?;
    device.set_device_lost_callback(|reason, message| {
        // The other reasons follow from dropping the device on purpose.
        if reason == wgpu::DeviceLostReason::Unknown {
            DEVICE_LOST.store(true, std::sync::atomic::Ordering::Release);
            eprintln!("loki: the GPU driver dropped the device: {message}");
        }
    });
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let _ = GPU_IN_USE.set(adapter_info.name.clone());
    let mut devices = DEVICES.lock().unwrap_or_else(|e| e.into_inner());
    devices.push((Arc::clone(&device), Arc::clone(&queue)));
    Ok((adapter_info, device, queue))
}

/// The GPU that this process computes on.
static GPU_IN_USE: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// A GPU that a driver reset took away is not replaced by the next best one: that is mostly
/// the one that draws the screen.
fn is_same_gpu(in_use: Option<&str>, best: &str) -> Result<(), String> {
    match in_use {
        Some(name) if name != best => Err(format!(
            "{name} is not available any more; start Loki again to use another GPU"
        )),
        _ => Ok(()),
    }
}

type Devices = Vec<(Arc<wgpu::Device>, Arc<wgpu::Queue>)>;
/// All devices that were made and not given back yet.
static DEVICES: Mutex<Devices> = Mutex::new(Vec::new());

/// Give back the devices that nothing else uses any more. wgpu frees a buffer only when its
/// device is polled after the buffer was dropped, and the device lives as long as such
/// buffers do: a model would stay in the memory of the GPU for as long as the process runs.
pub(crate) fn release_unused_devices() {
    let mut devices = DEVICES.lock().unwrap_or_else(|e| e.into_inner());
    let unused = |(device, _): &mut (Arc<wgpu::Device>, _)| Arc::strong_count(device) == 1;
    for (device, queue) in devices.extract_if(.., unused) {
        // Nothing is submitted here: the GPU would work with buffers that are gone.
        let freed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = device.poll(wgpu::Maintain::Wait);
            let _ = device.poll(wgpu::Maintain::Wait);
        }));
        drop(queue);
        if freed.is_err() {
            DEVICE_LOST.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Send the weights to the GPU that wait for the next submission, while all of their buffers
/// are there. Without this a model that never got a prompt would be freed with them waiting.
pub(crate) fn submit_uploads() {
    let devices = DEVICES.lock().unwrap_or_else(|e| e.into_inner());
    for (_, queue) in devices
        .iter()
        .filter(|(device, _)| Arc::strong_count(device) > 1)
    {
        queue.submit(None);
    }
}

/// Dropped after everything that uses a device.
pub(crate) struct DeviceRelease;

impl Drop for DeviceRelease {
    fn drop(&mut self) {
        release_unused_devices();
    }
}

static DEVICE_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the GPU driver has dropped a device of this process (a driver reset,
/// update or crash). Nothing on that device works again until a restart.
pub fn device_lost() -> bool {
    DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire)
}

/// Test-only process-wide shared wgpu device/queue. Creating one device per
/// test context leaks driver device slots on Windows/Vulkan when the suite
/// creates many contexts (device creation starts failing after ~72 devices in
/// one test process); tests share one device (each context still owns all of
/// its buffers, pipelines and bind groups independently). Production
/// `GpuShared::new` uses `create_gpu_device()` (one device per engine).
#[cfg(test)]
pub(crate) fn test_shared_device(
) -> Result<(GpuAdapterInfo, Arc<wgpu::Device>, Arc<wgpu::Queue>), String> {
    use std::sync::OnceLock;
    static SHARED: OnceLock<Result<(GpuAdapterInfo, Arc<wgpu::Device>, Arc<wgpu::Queue>), String>> =
        OnceLock::new();
    SHARED.get_or_init(create_gpu_device).clone()
}

/// Test-only adapter availability probe using the shared test device.
#[cfg(test)]
pub(crate) fn gpu_test_available() -> bool {
    test_shared_device().is_ok()
}

/// Test-only fresh production device create/submit/readback/drop lifecycle
/// smoke (one device; exercises `create_gpu_device` and release outside the
/// shared test device). Submits a real copy, inspects the blocking poll
/// result, and verifies the mapped readback bytes.
#[cfg(test)]
pub(crate) fn test_fresh_device_roundtrip() -> Result<(), String> {
    let (_info, device, queue) = create_gpu_device()?;
    let src = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("loki-gpu-fresh-smoke-src"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("loki-gpu-fresh-smoke-dst"),
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let pattern = [7u8; 16];
    queue.write_buffer(&src, 0, &pattern);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("loki-gpu-fresh-smoke"),
    });
    encoder.copy_buffer_to_buffer(&src, 0, &dst, 0, pattern.len() as u64);
    queue.submit(Some(encoder.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    dst.slice(..).map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    // wgpu 0.20 `MaintainResult` has only success variants; an exhaustive match
    // fails to compile if a failure variant is added later.
    match device.poll(wgpu::Maintain::Wait) {
        wgpu::MaintainResult::SubmissionQueueEmpty | wgpu::MaintainResult::Ok => {}
    }
    rx.recv()
        .map_err(|_| "fresh device map callback dropped".to_string())?
        .map_err(|e| format!("fresh device map failed: {e}"))?;
    let mut actual = [0u8; 16];
    {
        let _unmap = ReadbackUnmap { buffer: &dst };
        let data = dst.slice(..).get_mapped_range();
        actual.copy_from_slice(&data[..16]);
    }
    if actual != pattern {
        return Err(format!(
            "fresh device copy readback mismatch: expected {pattern:?}, got {actual:?}"
        ));
    }
    Ok(())
}
/// Maximum tokens processed in one batched GPU prefill chunk.
const BATCH_MAX: usize = crate::planner::GPU_BATCH_TOKENS;
/// Tokens processed per workgroup tile in batched matvec/gate-up kernels.
const BATCH_TILE: usize = 8;
/// Maximum tokens in one speculative-verification batch. Fits a single
/// 8-token batch matvec tile and bounds the per-slot batch logits scratch and
/// staging readback to `VERIFY_MAX * n_vocab` floats.
const VERIFY_MAX: usize = crate::planner::GPU_VERIFY_ROWS;

/// Maximum independent rows (sequence slots) in one multi-slot batched decode step.
const MD_MAX_ROWS: usize = 32;
/// Rows that share the weights in the kernels for other formats than the one of the
/// file.
const MD_TILE: usize = 8;
/// Uniform arena stride / binding size for multi-slot decode parameter blocks.
const MD_PARAM_STRIDE: usize = 256;

/// Multi-slot decode parameter blocks use dynamic uniform offsets spaced by [`MD_PARAM_STRIDE`],
/// so they are only valid when the device's `min_uniform_buffer_offset_alignment` is at most
/// that stride. Devices with a larger alignment fall back to the legacy per-runner path instead
/// of hitting a debug assertion or a wgpu dynamic-offset validation failure.
fn check_md_param_alignment(uniform_offset_alignment: u32) -> Result<(), String> {
    if uniform_offset_alignment as usize > MD_PARAM_STRIDE {
        return Err(format!(
            "multi-slot decode needs min_uniform_buffer_offset_alignment ({uniform_offset_alignment}) <= {MD_PARAM_STRIDE}"
        ));
    }
    Ok(())
}

/// Reject devices whose dynamic-uniform offset alignment exceeds the bound
/// assumed by the planner's uniform-arena scratch estimates (dense batch
/// params arena and MoE params arena both use [`planner::MAX_UNIFORM_ALIGNMENT_BYTES`]).
/// Applied to every GPU runner in `GpuShared::new` before allocations/pipelines.
fn check_uniform_alignment_bound(uniform_offset_alignment: u32) -> Result<(), String> {
    let bound = crate::planner::MAX_UNIFORM_ALIGNMENT_BYTES;
    if uniform_offset_alignment as usize > bound {
        return Err(format!(
            "GPU min_uniform_buffer_offset_alignment {uniform_offset_alignment} bytes exceeds the supported limit of {bound} bytes (planner uniform-arena bound); use --device cpu or a different GPU/driver"
        ));
    }
    Ok(())
}

/// Limits of the KV buffer of one layer. Paged mode never allocates these buffers
/// (only the pool/table/staging buffers validated by `plan_paged_kv`), so the limits
/// must be skipped when paging is enabled.
fn check_logical_kv_limits(
    kv_words: usize,
    kv_bytes: u64,
    max_buffer: u64,
    paging_enabled: bool,
) -> Result<(), String> {
    if paging_enabled {
        return Ok(());
    }
    if kv_words > u32::MAX as usize {
        return Err(
            "GPU KV cache exceeds the 32-bit shader addressing limit (16 GiB); reduce context_size"
                .to_string(),
        );
    }
    if kv_bytes > max_buffer {
        return Err(format!(
            "GPU KV cache needs {} MiB per layer, above max buffer size {} MiB; reduce context_size",
            kv_bytes / (1024 * 1024),
            max_buffer / (1024 * 1024)
        ));
    }
    Ok(())
}
/// Words in the shared `md.meta` buffer, [`MD_MAX_ROWS`] each: tokens, positions, and
/// where the slot of a row begins in the KV buffers (u32 words).
const MD_META_WORDS: usize = 3 * MD_MAX_ROWS;
/// A slot counts as an active batching peer if it issued a decode step within
/// this window.
const COORD_RECENT_WINDOW: Duration = Duration::from_millis(50);
/// Maximum time a leader waits to coalesce concurrently active slots that
/// are already in the coordinator (or have just finished a solo step).
const COORD_GRACE: Duration = Duration::from_millis(2);
/// Upper bound on waiting for a peer that is currently executing an in-flight
/// solo decode step outside the coordinator to finish and join the next batch.
const COORD_SOLO_WAIT_MAX: Duration = Duration::from_millis(500);
/// Poll interval while an expected peer is inside an in-flight solo step.
const COORD_SOLO_POLL: Duration = Duration::from_millis(2);

#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub driver_info: String,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ForwardState {
    pos: u32,
    token: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatvecParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    bias_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

/// Params for the fused Q/K/V projection (48 bytes / 12 words).
///
/// Row range `0..rows_q` maps to the Q weight/bias/output, `rows_q..rows_q+rows_k`
/// to K, and the remainder to V. `cols` is the shared input width.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkvParams {
    rows_q: u32,
    rows_k: u32,
    rows_v: u32,
    cols: u32,
    in_off: u32,
    q_out: u32,
    k_out: u32,
    v_out: u32,
    q_bias: u32,
    k_bias: u32,
    v_bias: u32,
    _p0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormParams {
    n: u32,
    in_off: u32,
    out_off: u32,
    weight_off: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

/// Params for the fused Q/K per-head RMSNorm (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkNormParams {
    n: u32,
    q_off: u32,
    k_off: u32,
    q_weight_off: u32,
    k_weight_off: u32,
    q_heads: u32,
    k_heads: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvParams {
    k_in: u32,
    v_in: u32,
    k_base: u32,
    v_base: u32,
    k_dim: u32,
    v_dim: u32,
    _p0: u32,
    _p1: u32,
}

/// Params for the int8 KV store shaders (decode and batch share this layout; 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvI8Params {
    k_in: u32,
    v_in: u32,
    k_base: u32,
    v_base: u32,
    k_scale_base: u32,
    v_scale_base: u32,
    k_words: u32,
    v_words: u32,
    n_head_kv: u32,
    key_dim: u32,
    value_dim: u32,
    capacity: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

/// Params for the fused RoPE + f16 KV-store shader (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeKvParams {
    q_off: u32,
    k_off: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    value_len: u32,
    rope_dim: u32,
    freq_off: u32,
    attn_factor: f32,
    v_in: u32,
    k_base: u32,
    v_base: u32,
    k_pairs: u32,
    v_pairs: u32,
    _p0: u32,
    _p1: u32,
}

/// Params for the fused RoPE + int8 KV-store shader (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeKvI8Params {
    q_off: u32,
    k_off: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    value_len: u32,
    rope_dim: u32,
    freq_off: u32,
    attn_factor: f32,
    v_in: u32,
    k_base: u32,
    v_base: u32,
    k_scale_base: u32,
    v_scale_base: u32,
    k_words: u32,
    v_words: u32,
    capacity: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

/// Params for the int8 decode attention shader (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnI8Params {
    q_off: u32,
    scores_off: u32,
    out_off: u32,
    key_dim: u32,
    value_dim: u32,
    group_size: u32,
    k_base: u32,
    k_dim: u32,
    v_base: u32,
    v_dim: u32,
    score_stride: u32,
    scale: f32,
    k_scale_base: u32,
    v_scale_base: u32,
    _p0: u32,
    _p1: u32,
}

/// Params for the int8 batched-prefill attention shader (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnBatchI8Params {
    q_off: u32,
    scores_off: u32,
    out_off: u32,
    key_dim: u32,
    value_dim: u32,
    group_size: u32,
    k_base: u32,
    k_dim: u32,
    v_base: u32,
    v_dim: u32,
    score_stride: u32,
    scale: f32,
    token: u32,
    k_scale_base: u32,
    v_scale_base: u32,
    _p0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GateUpParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResNormParams {
    n: u32,
    x_off: u32,
    delta_off: u32,
    norm_off: u32,
    weight_off: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnParams {
    q_off: u32,
    scores_off: u32,
    out_off: u32,
    key_dim: u32,
    value_dim: u32,
    group_size: u32,
    k_base: u32,
    k_dim: u32,
    v_base: u32,
    v_dim: u32,
    score_stride: u32,
    scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedParams {
    n_embd: u32,
    out_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BatchState {
    start_pos: u32,
    tokens: u32,
    /// Word offset of this sequence's slot inside the shared KV pool (batch
    /// prefill/verify); 0 for per-runner KV buffers.
    kv_off: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeBatchParams {
    q_off: u32,
    k_off: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    rope_dim: u32,
    freq_off: u32,
    attn_factor: f32,
    q_stride: u32,
    k_stride: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnBatchParams {
    q_off: u32,
    scores_off: u32,
    out_off: u32,
    key_dim: u32,
    value_dim: u32,
    group_size: u32,
    k_base: u32,
    k_dim: u32,
    v_base: u32,
    v_dim: u32,
    score_stride: u32,
    scale: f32,
    token: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CopyLastParams {
    n: u32,
    src_off: u32,
    dst_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
}

/// The attention kernels with the bindings of this module.
const ATTENTION_BINDINGS: gpu_attention::Bindings = gpu_attention::Bindings {
    source: "
struct State {
    start: u32,
    // The token itself, if there is just one.
    tokens: u32,
    // Words before the caches of this sequence.
    kv_off: u32,
    _p0: u32,
};
@group(0) @binding(0) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: AttendParams;
@group(0) @binding(3) var<uniform> state: State;
@group(0) @binding(5) var<storage, read_write> kv: array<vec2<u32>>;

fn first_position() -> u32 { return state.start; }
fn token_count() -> u32 { return state.tokens; }
fn kv_offset() -> u32 { return state.kv_off / 2u; }
",
    ring: false,
    splits: gpu_attention::SPLITS,
};

#[derive(Clone, Copy)]
enum StepKind {
    Matvec {
        gx: u32,
        gy: u32,
        kernel: usize,
    },
    Qkv {
        gx: u32,
        gy: u32,
        kernel: usize,
    },
    RmsNorm {
        gx: u32,
    },
    QkNorm {
        gx: u32,
    },
    Embed {
        gx: u32,
    },
    RopeKv {
        gx: u32,
    },
    Attn {
        gx: u32,
    },
    /// Attention of a part of the positions, by many workgroups at a time.
    AttnPart {
        kv_heads: u32,
    },
    AttnJoin {
        heads: u32,
    },
    GateUp {
        gx: u32,
        gy: u32,
        kernel: usize,
    },
    ResNorm {
        gx: u32,
    },
}

struct Step {
    kind: StepKind,
    bg: wgpu::BindGroup,
    paged_kv: bool,
}

struct Pipelines {
    /// One for each combination in [`stored::Kinds`].
    matvec: Vec<Pipeline>,
    qkv: Vec<Pipeline>,
    rmsnorm: Pipeline,
    qk_norm: Pipeline,
    rope_kv: Pipeline,
    attn: Pipeline,
    /// `part` and `join` of `attention.wgsl`, if they fit the model.
    split_attn: Option<[Pipeline; 2]>,
    gate_up: Vec<Pipeline>,
    residual_rmsnorm: Pipeline,
    embed: Pipeline,
}

/// Pipelines compiled against the batched-prefill bind group layout.
struct BatchPipelines {
    /// One for each combination in [`stored::Kinds`].
    matvec: Vec<Pipeline>,
    gate_up: Vec<Pipeline>,
    embed: Pipeline,
    rmsnorm: Pipeline,
    resnorm: Pipeline,
    rope: Pipeline,
    kv: Pipeline,
    attn: Pipeline,
    copy_last: Pipeline,
}

#[derive(Clone, Copy)]
enum BatchStepKind {
    Embed { gx: u32 },
    Matvec { gx: u32, gy: u32, kernel: usize },
    GateUp { gx: u32, gy: u32, kernel: usize },
    RmsNorm { gx_per_token: u32 },
    ResNorm,
    Rope { gx: u32 },
    Kv { gx: u32 },
    Attn { gx: u32, token: usize },
    CopyLast { gx: u32 },
}

struct BatchOp {
    kind: BatchStepKind,
    bg: usize,
    param_off: u32,
    paged_kv: bool,
}

/// Per-slot batched-prefill scratch buffers, uniform pool and bind groups.
struct BatchRunner {
    act: wgpu::Buffer,
    state: wgpu::Buffer,
    tokens_buf: wgpu::Buffer,
    ops_embed: Option<BatchOp>,
    ops_pre: Vec<BatchOp>,
    layer_ops: Vec<Vec<BatchOp>>,
    ops_copy: Vec<BatchOp>,
    ops_head: Vec<BatchOp>,
    logits_off: u32,
    /// MoE-only: per-layer router matvec op and post-FFN residual + RMSNorm op.
    router_ops: Vec<BatchOp>,
    post_ops: Vec<Vec<BatchOp>>,
    is_moe: bool,
    layout: BatchLayout,
    bind_groups: Vec<wgpu::BindGroup>,
    _params: wgpu::Buffer,
}

#[derive(Clone, Copy)]
struct BatchLayout {
    x: u32,
    norm: u32,
    q: u32,
    k: u32,
    v: u32,
    attn: u32,
    attn_out: u32,
    ffn_act: u32,
    ffn_out: u32,
    router: u32,
    scores: u32,
    logits: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum BatchBgKey {
    Dummy,
    Embed,
    Copy,
    Weight(usize),
    GateUp(usize, usize),
    /// The KV buffer of a layer.
    Kv(usize),
    PagedKv,
}

struct BatchPlanItem {
    key: BatchBgKey,
    kind: BatchStepKind,
    param_off: u32,
}

#[derive(Clone, Copy)]
struct ActLayout {
    x: u32,
    norm: u32,
    q: u32,
    k: u32,
    v: u32,
    attn: u32,
    attn_out: u32,
    ffn_act: u32,
    ffn_out: u32,
    router: u32,
    logits: u32,
    scores: u32,
}

/// Parameters for the multi-slot RoPE + f16 KV-store shader (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MdRopeKvParams {
    q_off: u32,
    k_off: u32,
    v_in: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    value_len: u32,
    rope_dim: u32,
    freq_off: u32,
    attn_factor: f32,
    q_stride: u32,
    k_stride: u32,
    v_stride: u32,
    k_base_layer: u32,
    v_base_layer: u32,
    k_pairs: u32,
    v_pairs: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

/// Parameters for the multi-slot RoPE + int8 KV-store shader (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MdRopeKvI8Params {
    q_off: u32,
    k_off: u32,
    v_in: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    value_len: u32,
    rope_dim: u32,
    freq_off: u32,
    attn_factor: f32,
    q_stride: u32,
    k_stride: u32,
    v_stride: u32,
    k_base_layer: u32,
    v_base_layer: u32,
    k_scale_layer_base: u32,
    v_scale_layer_base: u32,
    k_words: u32,
    v_words: u32,
    capacity: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

/// Parameters for the multi-slot f16-KV attention shader (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MdAttnParams {
    q_off: u32,
    scores_off: u32,
    out_off: u32,
    key_dim: u32,
    value_dim: u32,
    group_size: u32,
    k_base_layer: u32,
    k_dim: u32,
    v_base_layer: u32,
    v_dim: u32,
    score_stride: u32,
    scale: f32,
    q_stride: u32,
    out_stride: u32,
    scores_row_stride: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
}

/// Parameters for the multi-slot int8-KV attention shader (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MdAttnI8Params {
    q_off: u32,
    scores_off: u32,
    out_off: u32,
    key_dim: u32,
    value_dim: u32,
    group_size: u32,
    k_base_layer: u32,
    k_dim: u32,
    v_base_layer: u32,
    v_dim: u32,
    score_stride: u32,
    scale: f32,
    k_scale_layer_base: u32,
    v_scale_layer_base: u32,
    q_stride: u32,
    out_stride: u32,
    scores_row_stride: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

/// Parameters for the multi-slot fused Q/K RMSNorm shader (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MdQkNormParams {
    n: u32,
    q_off: u32,
    k_off: u32,
    q_stride: u32,
    k_stride: u32,
    q_weight_off: u32,
    k_weight_off: u32,
    q_heads: u32,
    k_heads: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
}

/// Multi-slot row-major activation arena layout (`[rows, dim]` per region).
#[derive(Clone, Copy)]
struct MdLayout {
    x: u32,
    norm: u32,
    q: u32,
    k: u32,
    v: u32,
    attn: u32,
    attn_out: u32,
    ffn_act: u32,
    ffn_out: u32,
    scores: u32,
    logits: u32,
}

/// Pipelines compiled against the multi-slot decode bind group layouts.
struct MdPipelines {
    rope_kv: Pipeline,
    attn: Pipeline,
    qk_norm: Pipeline,
    /// The products for matrices in the format of the file.
    products: Option<rows::Products>,
    /// `part` and `join` of `attention.wgsl`, if they fit the model.
    split_attn: Option<[Pipeline; 2]>,
    /// One for each combination in [`stored::Kinds`]. Empty with `products`.
    qkv: Vec<Pipeline>,
    gate_up: Vec<Pipeline>,
}

#[derive(Clone, Copy)]
enum MdKind {
    Embed { gx: u32 },
    Matvec { rows: usize, kernel: usize },
    Qkv { rows: [usize; 3], kernel: usize },
    GateUp { rows: usize, kernel: usize },
    RmsNorm { gx_per_token: u32 },
    ResNorm,
    RopeKv { gx_heads: u32 },
    Attn { gx_heads: u32 },
    AttnPart { kv_heads: u32 },
    AttnJoin { heads: u32 },
    QkNorm { gx_heads: u32 },
}

impl MdKind {
    fn is_special(self) -> bool {
        matches!(
            self,
            MdKind::RopeKv { .. }
                | MdKind::Attn { .. }
                | MdKind::AttnPart { .. }
                | MdKind::AttnJoin { .. }
                | MdKind::QkNorm { .. }
        )
    }
}

struct MdOp {
    kind: MdKind,
    /// Index into `MdResources::bind_groups` (or `qkv_bgs` for `MdKind::Qkv`;
    /// for special pipelines the layer, for `MdResources::special_bgs`).
    bg: usize,
    param_off: u32,
}

struct MdPlanItem {
    key: BatchBgKey,
    kind: MdKind,
    param_off: u32,
    /// Q/K/V weight buffer indices for `MdKind::Qkv` (one bind group per layer).
    qkv_weights: Option<[usize; 3]>,
}

/// Shared multi-slot decode state: one activation arena, KV pool, metadata and
/// parameter arena for all full-GPU sequence slots.
struct MdResources {
    act: wgpu::Buffer,
    /// KV buffer of each layer: `[slot][KV words of a sequence]`.
    kv: Vec<wgpu::Buffer>,
    /// Row metadata, see [`MD_META_WORDS`].
    meta: wgpu::Buffer,
    /// BatchState for the batch kernels (`tokens = active rows`).
    state: wgpu::Buffer,
    /// Logits readback staging, `n_vocab` floats for each row.
    staging: wgpu::Buffer,
    _params: wgpu::Buffer,
    pipelines: MdPipelines,
    /// Bind group for the special multi-row shaders of each layer (md_bgl).
    special_bgs: Vec<wgpu::BindGroup>,
    /// Bind groups for the batched matvec/gate-up/embed/norm kernels (batch_bgl).
    bind_groups: Vec<wgpu::BindGroup>,
    /// Bind groups for the fused multi-row Q/K/V batch kernel (md_qkv_bgl).
    qkv_bgs: Vec<wgpu::BindGroup>,
    op_embed: Option<MdOp>,
    ops_pre: Vec<MdOp>,
    layers: Vec<Vec<MdOp>>,
    ops_head: Vec<MdOp>,
    logits_off: u32,
}

/// One queued multi-slot decode step.
#[derive(Clone, Copy)]
struct PendingReq {
    token: u32,
    pos: usize,
    need_logits: bool,
    seq: u64,
}

struct CoordState<T> {
    pending: Vec<Option<PendingReq>>,
    results: Vec<Option<Result<T, String>>>,
    last_seen: Vec<Option<Instant>>,
    /// Slots currently executing a solo decode step outside the coordinator
    /// (or as the coordinator's single-row fallback). A leader with recently
    /// active peers waits for such a step to finish so the slot can join the
    /// next batched step instead of staying permanently out of phase.
    solo_active: Vec<bool>,
    leader_active: bool,
    next_seq: u64,
}

/// Coalescing coordinator for multi-slot GPU decode steps.
///
/// Each calling thread registers its request and either becomes the leader
/// (collecting concurrently queued slots into one batched step) or waits on
/// the condvar for its result. The leader executes GPU work without holding
/// any other runner's lock, so a waiter holding its own slot mutex can never
/// deadlock with the leader. A single active slot runs its solo fused path
/// immediately with no coalescing delay.
struct CoordCore<T> {
    state: Mutex<CoordState<T>>,
    cv: Condvar,
}

impl<T: Send> CoordCore<T> {
    fn new(slots: usize) -> Self {
        let slots = slots.max(1);
        Self {
            state: Mutex::new(CoordState {
                pending: vec![None; slots],
                results: (0..slots).map(|_| None).collect(),
                last_seen: vec![None; slots],
                solo_active: vec![false; slots],
                leader_active: false,
                next_seq: 0,
            }),
            cv: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, CoordState<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn has_recent_peer(&self, slot: usize) -> bool {
        let st = self.lock();
        let now = Instant::now();
        st.last_seen.iter().enumerate().any(|(i, seen)| {
            i != slot
                && seen
                    .map(|t| now.saturating_duration_since(t) < COORD_RECENT_WINDOW)
                    .unwrap_or(false)
        })
    }

    #[cfg(test)]
    fn note_activity(&self, slot: usize) {
        let mut st = self.lock();
        if slot < st.last_seen.len() {
            st.last_seen[slot] = Some(Instant::now());
        }
    }

    fn begin_solo(&self, slot: usize) {
        let mut st = self.lock();
        if slot < st.solo_active.len() {
            st.solo_active[slot] = true;
            st.last_seen[slot] = Some(Instant::now());
        }
    }

    fn end_solo(&self, slot: usize) {
        let mut st = self.lock();
        if slot < st.solo_active.len() {
            st.solo_active[slot] = false;
            st.last_seen[slot] = Some(Instant::now());
        }
        self.cv.notify_all();
    }

    fn next_seq(&self) -> u64 {
        let mut st = self.lock();
        let seq = st.next_seq;
        st.next_seq = st.next_seq.wrapping_add(1);
        seq
    }

    /// Run one decode step for `slot`, coalescing with concurrently active
    /// slots when possible. `solo` runs the caller's existing single-row path
    /// (used when no peers are active or only the caller is queued); `multi`
    /// executes one batched step for 2..=MD_MAX_ROWS queued slots.
    fn coordinate<FS, FM>(
        &self,
        slot: usize,
        req: PendingReq,
        solo: FS,
        multi: FM,
    ) -> Result<T, String>
    where
        FS: FnOnce() -> Result<T, String>,
        FM: FnOnce(&[(usize, PendingReq)]) -> Result<Vec<Result<T, String>>, String>,
    {
        let mut st = self.lock();
        if slot >= st.pending.len() {
            return Err(format!("slot index {slot} out of range"));
        }
        st.results[slot] = None;
        st.pending[slot] = Some(req);
        // Advertise activity on entry so a peer finishing an in-flight solo
        // step sees this slot as recently active and joins the coordinator.
        st.last_seen[slot] = Some(Instant::now());
        self.cv.notify_all();
        loop {
            if let Some(res) = st.results[slot].take() {
                return res;
            }
            if !st.leader_active {
                st.leader_active = true;
                let now = Instant::now();
                st.last_seen[slot] = Some(now);
                let expected_peers = st
                    .last_seen
                    .iter()
                    .enumerate()
                    .filter(|(i, seen)| {
                        *i != slot
                            && seen
                                .map(|t| now.saturating_duration_since(t) < COORD_RECENT_WINDOW)
                                .unwrap_or(false)
                    })
                    .count();
                let pending_other = st
                    .pending
                    .iter()
                    .enumerate()
                    .any(|(i, p)| i != slot && p.is_some());
                if expected_peers > 0 || pending_other {
                    let target = (expected_peers + 1).min(MD_MAX_ROWS);
                    let hard_deadline = now + COORD_SOLO_WAIT_MAX;
                    let mut grace_deadline = now + COORD_GRACE;
                    loop {
                        let pending_count = st.pending.iter().filter(|p| p.is_some()).count();
                        if pending_count >= target || pending_count >= MD_MAX_ROWS {
                            break;
                        }
                        let now2 = Instant::now();
                        // If an expected peer is currently running a solo step
                        // (for example the first decoder after prefill, or a
                        // slot that missed one batch), wait for that step to
                        // finish and give the peer a fresh grace window to
                        // re-enter the coordinator for its next token.
                        let solo_peer = (0..st.solo_active.len()).any(|i| {
                            i != slot
                                && st.pending[i].is_none()
                                && st.solo_active[i]
                                && st.last_seen[i]
                                    .map(|t| {
                                        now2.saturating_duration_since(t) < COORD_RECENT_WINDOW
                                    })
                                    .unwrap_or(false)
                        });
                        if solo_peer && now2 < hard_deadline {
                            st.last_seen[slot] = Some(now2);
                            grace_deadline = (now2 + COORD_GRACE).min(hard_deadline);
                            let wait = COORD_SOLO_POLL.min(hard_deadline - now2);
                            let (g, _) = self
                                .cv
                                .wait_timeout(st, wait)
                                .unwrap_or_else(|e| e.into_inner());
                            st = g;
                            continue;
                        }
                        if now2 >= grace_deadline {
                            // Recently-active peers that did not arrive are
                            // finished/cancelled; stop expecting them so
                            // subsequent steps (and a lone remaining decoder)
                            // run immediately.
                            let missing: Vec<usize> = (0..st.last_seen.len())
                                .filter(|&i| i != slot && st.pending[i].is_none())
                                .collect();
                            for i in missing {
                                st.last_seen[i] = None;
                            }
                            break;
                        }
                        st.last_seen[slot] = Some(now2);
                        let (g, _) = self
                            .cv
                            .wait_timeout(st, grace_deadline - now2)
                            .unwrap_or_else(|e| e.into_inner());
                        st = g;
                    }
                }
                // Collect the batch: our own slot first, then the oldest pending peers.
                let mut sel = Vec::with_capacity(MD_MAX_ROWS);
                sel.push(slot);
                let mut others: Vec<(u64, usize)> = st
                    .pending
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| {
                        if i != slot {
                            p.as_ref().map(|r| (r.seq, i))
                        } else {
                            None
                        }
                    })
                    .collect();
                others.sort_unstable_by_key(|&(seq, _)| seq);
                for (_, s) in others.into_iter().take(MD_MAX_ROWS.saturating_sub(1)) {
                    sel.push(s);
                }
                let mut reqs: Vec<(usize, PendingReq)> = Vec::with_capacity(sel.len());
                for s in sel {
                    if let Some(r) = st.pending[s].take() {
                        reqs.push((s, r));
                    }
                }
                if reqs.len() <= 1 {
                    drop(st);
                    let _guard = SoloGuard::new(self, slot);
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(solo));
                    let res = match outcome {
                        Ok(r) => r,
                        Err(_) => Err("solo decode step panicked".to_string()),
                    };
                    drop(_guard);
                    let mut st = self.lock();
                    st.leader_active = false;
                    st.last_seen[slot] = Some(Instant::now());
                    self.cv.notify_all();
                    return res;
                }
                drop(st);
                let outcome =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| multi(&reqs)));
                let results: Vec<Result<T, String>> = match outcome {
                    Ok(Ok(rows)) if rows.len() == reqs.len() => rows,
                    Ok(Ok(_)) => (0..reqs.len())
                        .map(|_| Err("multi-slot batch returned wrong row count".to_string()))
                        .collect(),
                    Ok(Err(msg)) => (0..reqs.len()).map(|_| Err(msg.clone())).collect(),
                    Err(_) => (0..reqs.len())
                        .map(|_| Err("multi-slot batch panicked".to_string()))
                        .collect(),
                };
                let mut st2 = self.lock();
                let now = Instant::now();
                for ((s, _), r) in reqs.iter().zip(results.into_iter()) {
                    st2.results[*s] = Some(r);
                    st2.last_seen[*s] = Some(now);
                }
                let own = st2.results[slot].take();
                st2.leader_active = false;
                self.cv.notify_all();
                return own.unwrap_or_else(|| {
                    Err("multi-slot batch did not produce a result for the leader".to_string())
                });
            } else {
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

/// Drop guard that advertises a slot as executing a solo step until the step
/// returns (or unwinds), waking any leader waiting for that slot to finish.
struct SoloGuard<'a, T: Send> {
    coord: &'a CoordCore<T>,
    slot: usize,
}

impl<'a, T: Send> SoloGuard<'a, T> {
    fn new(coord: &'a CoordCore<T>, slot: usize) -> Self {
        coord.begin_solo(slot);
        Self { coord, slot }
    }
}

impl<T: Send> Drop for SoloGuard<'_, T> {
    fn drop(&mut self) {
        self.coord.end_solo(self.slot);
    }
}

/// Shared immutable GPU resources for one loaded model (weights, pipelines, 1-D vectors).
pub(crate) struct GpuShared {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    cfg: ModelConfig,
    capacity: usize,
    adapter_label: String,
    _bgl: wgpu::BindGroupLayout,
    _layout: wgpu::PipelineLayout,
    pipelines: Pipelines,
    _batch_bgl: wgpu::BindGroupLayout,
    _batch_layout: wgpu::PipelineLayout,
    batch_pipelines: BatchPipelines,
    /// Kernels for long prompts, made for the first one.
    prompt_pipelines: OnceLock<prompt::PromptPipelines>,
    aux: wgpu::Buffer,
    dummy_weight: wgpu::Buffer,
    /// In the place of the KV buffer for kernels that do not use it. Not
    /// `dummy_weight`, which they may only read.
    dummy_kv: wgpu::Buffer,
    weights: Vec<WeightBuffer>,
    weight_index: HashMap<String, usize>,
    layer_aux: Vec<LayerAux>,
    embed_idx: usize,
    output_idx: usize,
    output_norm: u32,
    rope_freq_off: u32,
    rope_attn_factor: f32,
    act_layout: ActLayout,
    act_bytes: u64,
    kv_type: KvCacheType,
    /// Bytes of the KV cache of a sequence.
    kv_bytes: u64,
    /// u32 words per GPU layer: K data, V data, and (int8 only) scale arrays.
    k_layer_words: usize,
    v_layer_words: usize,
    k_scale_layer: usize,
    staging_size: u64,
    weight_format: GpuWeightFormat,
    kinds: stored::Kinds,
    first_layer: usize,
    num_layers: usize,
    /// u32 words of a sequence in the KV buffer of a layer. Each layer has its own
    /// buffer, because a GPU only binds a part of its memory at a time (2 GiB here):
    /// one buffer for all layers of all slots would hardly ever fit.
    kv_layer_words: usize,
    /// Number of full-GPU sequence slots sharing this context.
    slot_count: usize,
    /// Multi-slot batched decode resources (full-GPU runners with >1 slot and
    /// a shared KV pool that fits GPU buffer limits).
    md: Option<MdResources>,
    /// For the slots with their caches in `md`.
    long_prompt: SharedPrompt,
    /// Decode-step coalescing coordinator (present iff `md` is present).
    coord: Option<CoordCore<Vec<f32>>>,
    /// Paged / streamed KV state (present iff KV paging is enabled).
    paged: Option<paged::PagedKv>,
    /// Shared MoE expert cache and routing state (present iff `cfg.is_moe()`).
    moe: Option<GpuMoe>,
}

/// Buffers for long prompts. Sequences with their caches in one pool share them: the
/// GPU reads one prompt after the other anyway, and they take 100 MiB for a model with 8
/// billion weights.
type SharedPrompt = Arc<Mutex<OnDemand<prompt::LongPrompt>>>;

/// Per-sequence GPU state: KV cache, activation scratch, uniform state and bind groups.
pub struct GpuRunner {
    /// Pre-encoded single-token decode command buffer (reuses the same bind
    /// groups; the per-token position/token uniform is written before submit).
    /// Encoded while the previous token's GPU work is in flight and consumed
    /// by the next solo decode call; a prefetch is also encoded for the final
    /// token of a sequence (unsubmitted and dropped with the runner) because
    /// the runner cannot know in advance which call is last.
    /// With the number of parts of the attention that it is for.
    prefetch_cmd: Option<(u32, wgpu::CommandBuffer)>,
    shared: Arc<GpuShared>,
    act: wgpu::Buffer,
    /// KV buffer of each layer for hybrid / legacy runners; `None` when this
    /// runner uses the shared multi-slot KV pool in `GpuShared::md`.
    kv_own: Option<Vec<wgpu::Buffer>>,
    slot: usize,
    /// Word offset of this runner's slot inside the shared KV buffer of a layer (0
    /// for per-runner KV buffers or legacy mode).
    kv_slot_off: u32,
    pos: usize,
    state_buf: wgpu::Buffer,
    staging: wgpu::Buffer,
    _params: Vec<wgpu::Buffer>,
    embed_step: Option<Step>,
    pre_steps: Vec<Step>,
    layer_steps: Vec<Vec<Step>>,
    /// MoE-only post-FFN residual + RMSNorm step per GPU layer.
    post_steps: Vec<Step>,
    out_steps: Vec<Step>,
    batch: Option<BatchRunner>,
    long_prompt: SharedPrompt,
    moe: Option<MoeRunnerState>,
    logits_cpu: Vec<f32>,
}

struct Builder<'a> {
    device: &'a wgpu::Device,
    bgl: &'a wgpu::BindGroupLayout,
    act: &'a wgpu::Buffer,
    aux: &'a wgpu::Buffer,
    state: &'a wgpu::Buffer,
    kv: &'a wgpu::Buffer,
    dummy: &'a wgpu::Buffer,
    /// Page-table buffer bound at binding 6 for paged KV steps (None otherwise).
    page_table: Option<&'a wgpu::Buffer>,
    params: Vec<wgpu::Buffer>,
}

impl Builder<'_> {
    fn push<T: Pod>(&mut self, kind: StepKind, params: T, weight: &wgpu::Buffer) -> Step {
        self.push2(kind, params, weight, self.dummy)
    }

    fn push2<T: Pod>(
        &mut self,
        kind: StepKind,
        params: T,
        weight: &wgpu::Buffer,
        weight2: &wgpu::Buffer,
    ) -> Step {
        self.push3(kind, params, weight, weight2, self.dummy)
    }

    fn push3<T: Pod>(
        &mut self,
        kind: StepKind,
        params: T,
        weight: &wgpu::Buffer,
        weight2: &wgpu::Buffer,
        weight3: &wgpu::Buffer,
    ) -> Step {
        let pbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("loki-gpu-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-gpu-op"),
            layout: self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.act.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.aux.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: weight.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.kv.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: weight2.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: weight3.as_entire_binding(),
                },
            ],
        });
        self.params.push(pbuf);
        Step {
            kind,
            bg,
            paged_kv: false,
        }
    }

    /// Push one paged KV decode step (same op layout as `push`, but binding 6
    /// carries the page table for paged store/attention shaders).
    fn push_paged_kv<T: Pod>(&mut self, kind: StepKind, params: T) -> Step {
        let table = self
            .page_table
            .expect("paged KV step requires a page-table binding");
        let pbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("loki-gpu-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-gpu-paged-kv-op"),
            layout: self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.act.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.aux.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.dummy.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.kv.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.dummy.as_entire_binding(),
                },
            ],
        });
        self.params.push(pbuf);
        Step {
            kind,
            bg,
            paged_kv: true,
        }
    }
}

fn div_ceil(n: usize, d: usize) -> u32 {
    n.div_ceil(d) as u32
}

/// Grid `(gx, gy)` for a row-parallel decode kernel using the
/// `row = wg.x + wg.y * 65535` convention.
fn row_grid(rows: usize) -> (u32, u32) {
    (rows.min(65535) as u32, div_ceil(rows, 65535))
}

/// Where the bind group layouts for single tokens, short batches and the Q/K/V
/// matrices of several sequences have the weights.
const SINGLE_MATRICES: stored::Layout = stored::Layout {
    matrices: [4, 6, 7],
    tokens: 1,
    shape: [1, 32],
};
const BATCH_MATRICES: stored::Layout = stored::Layout {
    matrices: [4, 6, 0],
    tokens: BATCH_TILE,
    shape: stored::SEVERAL_SHAPE,
};

/// Rows computed per workgroup by the dense decode matvec/QKV/gate-up kernels
/// (one warp per row, eight warps per workgroup).
const MATVEC_ROWS_PER_WG: usize = 8;

/// Grid `(gx, gy)` for the 8-rows-per-workgroup decode kernels.
fn matvec_grid(rows: usize) -> (u32, u32) {
    row_grid(rows.div_ceil(MATVEC_ROWS_PER_WG))
}

/// The graphics interfaces to use: Vulkan, Direct3D 12 and Metal, or the one that
/// `LOKI_GPU_BACKEND` names.
pub(crate) fn backends() -> wgpu::Backends {
    backends_named(&std::env::var("LOKI_GPU_BACKEND").unwrap_or_default())
}

fn backends_named(names: &str) -> wgpu::Backends {
    let named = names
        .split(',')
        .map(|name| match name.trim().to_ascii_lowercase().as_str() {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            "metal" => wgpu::Backends::METAL,
            _ => wgpu::Backends::empty(),
        })
        .collect::<wgpu::Backends>();
    if named.is_empty() {
        wgpu::Backends::PRIMARY
    } else {
        named
    }
}

/// The adapters of [`backends`], software renderers excepted.
pub(crate) fn adapters() -> Vec<(wgpu::Adapter, wgpu::AdapterInfo)> {
    let direct3d = wgpu::Backends::DX12;
    let flags = wgpu::InstanceFlags::default();
    [
        (backends() - direct3d, flags),
        // Its shader compiler takes minutes to optimize kernels, which the driver does
        // once more anyway. This flag keeps it from trying.
        (backends() & direct3d, flags | wgpu::InstanceFlags::DEBUG),
    ]
    .into_iter()
    .filter(|(backends, _)| !backends.is_empty())
    .flat_map(|(backends, flags)| {
        let descriptor = wgpu::InstanceDescriptor {
            backends,
            flags,
            ..Default::default()
        };
        wgpu::Instance::new(descriptor).enumerate_adapters(backends)
    })
    .map(|adapter| {
        let info = adapter.get_info();
        (adapter, info)
    })
    .filter(|(_, info)| info.device_type != wgpu::DeviceType::Cpu)
    .collect()
}

#[cfg_attr(test, allow(dead_code))]
pub(crate) fn adapter_storage_limit() -> Result<u64, String> {
    let (adapter, _info) = pick_adapter()?;
    let limits = adapter.limits();
    Ok(limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size as u64))
}

/// Shared adapter-name filter rule used by `pick_adapter` and backend
/// availability probes (`LOKI_GPU_ADAPTER`, case-insensitive substring).
pub(crate) fn adapter_name_matches_filter(name: &str, filter: &str) -> bool {
    let needle = filter.trim().to_ascii_lowercase();
    needle.is_empty() || name.to_ascii_lowercase().contains(&needle)
}

/// Enumerate non-CPU graphics adapters visible to the same PRIMARY backend
/// set used by `create_gpu_device` (so availability probes cannot succeed on
/// a GL-only adapter that device creation would reject).
pub fn list_adapters() -> Vec<GpuAdapterInfo> {
    adapters()
        .into_iter()
        .map(|(_, info)| info.into())
        .collect()
}

impl From<wgpu::AdapterInfo> for GpuAdapterInfo {
    fn from(info: wgpu::AdapterInfo) -> Self {
        Self {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor: info.vendor,
            device: info.device,
            driver: info.driver,
            driver_info: info.driver_info,
        }
    }
}

/// All adapters that `LOKI_GPU_ADAPTER` allows, the best one first.
pub(crate) fn ranked_adapters() -> Vec<(wgpu::Adapter, wgpu::AdapterInfo)> {
    let filter = std::env::var("LOKI_GPU_ADAPTER").unwrap_or_default();
    let mut adapters = adapters();
    adapters.retain(|(_, info)| adapter_name_matches_filter(&info.name, &filter));
    adapters.sort_by_key(|(_, info)| {
        let kind = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            _ => 3,
        };
        (kind, info.backend != wgpu::Backend::Vulkan)
    });
    adapters
}

pub(crate) fn pick_adapter() -> Result<(wgpu::Adapter, GpuAdapterInfo), String> {
    let best = ranked_adapters().into_iter().next();
    let (adapter, info) = best.ok_or_else(|| {
        "no suitable GPU adapter found (set LOKI_GPU_ADAPTER to choose one)".to_string()
    })?;
    is_same_gpu(GPU_IN_USE.get().map(String::as_str), &info.name)?;
    Ok((adapter, info.into()))
}

/// A pipeline of a [`Compiler`].
struct Pipeline(Arc<std::sync::OnceLock<wgpu::ComputePipeline>>);

impl std::ops::Deref for Pipeline {
    type Target = wgpu::ComputePipeline;

    fn deref(&self) -> &wgpu::ComputePipeline {
        self.0.get().expect("used after the end of the scope")
    }
}

/// Compiles pipelines at the same time, which are ready at the end of `scope`. Some
/// drivers need seconds for one of them.
struct Compiler<'scope, 'env> {
    scope: &'scope std::thread::Scope<'scope, 'env>,
    device: &'env wgpu::Device,
    layout: &'env wgpu::PipelineLayout,
}

impl Compiler<'_, '_> {
    fn pipeline(&self, label: &str, source: &str) -> Pipeline {
        self.entry(label, source, "main")
    }

    fn entry(&self, label: &str, source: &str, entry: &str) -> Pipeline {
        let (device, layout) = (self.device, self.layout);
        let [label, source, entry] = [label, source, entry].map(str::to_owned);
        let compiled = Arc::new(std::sync::OnceLock::new());
        let result = compiled.clone();
        self.scope.spawn(move || {
            let pipeline = make_pipeline_entry(device, layout, &label, &source, &entry);
            result.get_or_init(|| pipeline);
        });
        Pipeline(compiled)
    }
}

fn make_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    source: &str,
) -> wgpu::ComputePipeline {
    make_pipeline_entry(device, layout, label, source, "main")
}

fn make_pipeline_entry(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    source: &str,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point,
        compilation_options: Default::default(),
    })
}

fn push_aux(aux: &mut Vec<f32>, values: &[f32]) -> u32 {
    let off = aux.len() as u32;
    aux.extend_from_slice(values);
    off
}

struct LayerAux {
    attn_norm: u32,
    ffn_norm: u32,
    q_bias: Option<u32>,
    k_bias: Option<u32>,
    v_bias: Option<u32>,
    o_bias: Option<u32>,
    q_norm: Option<u32>,
    k_norm: Option<u32>,
}

fn load_optional_aux(
    gguf: &GgufFile,
    aux: &mut Vec<f32>,
    name: &str,
    len: usize,
    present: bool,
) -> Result<Option<u32>, String> {
    let value = load_optional_vector(gguf, name, len, present).map_err(|e| e.to_string())?;
    Ok(value.map(|v| push_aux(aux, &v)))
}

/// Quantize a row-major f32 matrix into Q8_0 GPU storage.
///
/// Each 32-value block becomes 9 `u32` words (36 bytes = 9 bits/value):
/// words `0..8` hold the 32 signed bytes (`q_i8 = round(x / scale).clamp(-127, 127)`)
/// little-endian, and word 8 holds `bitcast<f32>(scale * 127.0)` where
/// `scale = amax / 127.0`. Decoding is `unpack4x8snorm(word) * stored_scale`.
fn quantize_q8_0(name: &str, values: &[f32], cols: usize) -> Result<Vec<u32>, String> {
    if cols == 0 || cols % 32 != 0 {
        return Err(format!(
            "GPU q8_0 weights require matrix widths divisible by 32, but '{name}' has {cols} columns; use --gpu-weights f16 or f32"
        ));
    }
    if values.is_empty() || values.len() % cols != 0 {
        return Err(format!(
            "GPU q8_0 weights require a non-empty row-major matrix, but '{name}' has {} values for {cols} columns",
            values.len()
        ));
    }
    let blocks_per_row = cols / 32;
    let rows = values.len() / cols;
    let mut words: Vec<u32> = vec![0u32; rows * blocks_per_row * 9];
    // Rows are independent; quantize them in parallel while preserving exact
    // per-block arithmetic and output layout. Row packing is the single shared
    // implementation also used by the MoE expert cache (`moe_cache::pack_q8_0_row`).
    words
        .par_chunks_mut(blocks_per_row * 9)
        .zip(values.par_chunks(cols))
        .for_each(|(out_row, row)| {
            let _ = crate::moe_cache::pack_q8_0_row(row, out_row);
        });
    Ok(words)
}

fn push_batch_params<T: Pod>(arena: &mut Vec<u8>, stride: usize, params: &T) -> u32 {
    let off = arena.len();
    arena.extend_from_slice(bytemuck::bytes_of(params));
    arena.resize(off + stride, 0);
    off as u32
}

fn push_md_item<T: Pod>(
    arena: &mut Vec<u8>,
    key: BatchBgKey,
    kind: MdKind,
    params: T,
) -> MdPlanItem {
    MdPlanItem {
        key,
        kind,
        param_off: push_batch_params(arena, MD_PARAM_STRIDE, &params),
        qkv_weights: None,
    }
}

fn push_md_qkv_item<T: Pod>(
    arena: &mut Vec<u8>,
    kind: MdKind,
    params: T,
    qkv_weights: [usize; 3],
) -> MdPlanItem {
    MdPlanItem {
        key: BatchBgKey::Dummy,
        kind,
        param_off: push_batch_params(arena, MD_PARAM_STRIDE, &params),
        qkv_weights: Some(qkv_weights),
    }
}

fn push_batch_item<T: Pod>(
    arena: &mut Vec<u8>,
    stride: usize,
    key: BatchBgKey,
    kind: BatchStepKind,
    params: T,
) -> BatchPlanItem {
    BatchPlanItem {
        key,
        kind,
        param_off: push_batch_params(arena, stride, &params),
    }
}

/// Bytes of a matrix in the file, with the rows of rotary pairs apart like in the
/// matrices that are converted.
fn stored_rows<'a>(
    gguf: &'a GgufFile,
    cfg: &ModelConfig,
    name: &str,
) -> Result<Cow<'a, [u8]>, String> {
    let bytes = gguf.tensor_bytes(name).map_err(|e| e.to_string())?;
    if !cfg.has_rotary_pair_rows(name) {
        return Ok(Cow::Borrowed(bytes));
    }
    let rows = gguf.tensor(name).map_or(1, |info| info.dims[1] as usize);
    let row = bytes.len() / rows;
    let mut bytes = bytes.to_vec();
    bytes
        .par_chunks_exact_mut(cfg.key_len * row)
        .for_each(|head| split_rotary_pairs(head, row, cfg.rope_dim));
    Ok(Cow::Owned(bytes))
}

impl GpuShared {
    /// Workgroups of the kernels for single tokens for a matrix of `rows` rows.
    fn single_grid(&self, rows: usize) -> (u32, u32) {
        match self.weight_format {
            GpuWeightFormat::Auto => row_grid(rows.div_ceil(stored::ROWS)),
            _ => matvec_grid(rows),
        }
    }

    /// The same for the kernels for short batches.
    fn batch_grid(&self, rows: usize) -> (u32, u32) {
        match self.weight_format {
            GpuWeightFormat::Auto => BATCH_MATRICES.grid(&[rows]),
            _ => row_grid(rows),
        }
    }

    /// Workgroups for the embedding of a token.
    fn embed_grid(&self) -> u32 {
        let e = self.cfg.n_embd;
        let lanes = match self.weight_format {
            GpuWeightFormat::F16 => e / 2,
            GpuWeightFormat::Auto | GpuWeightFormat::Q8_0 => e / 4,
            GpuWeightFormat::F32 => e,
        };
        div_ceil(lanes, WG)
    }

    /// Word offset of the K data in the KV buffer of a layer.
    const K_DATA_BASE: u32 = 0;

    /// Word offset of the V data in the KV buffer of a layer.
    fn v_data_base(&self) -> u32 {
        self.k_layer_words as u32
    }

    /// Word offsets of the per-head scales in the KV buffer of a layer (int8 only).
    fn k_scale_base(&self) -> u32 {
        (self.k_layer_words + self.v_layer_words) as u32
    }

    fn v_scale_base(&self) -> u32 {
        self.k_scale_base() + self.k_scale_layer as u32
    }

    /// The KV buffers of all layers for `slots` sequences.
    fn new_kv(&self, label: &str, slots: usize) -> Result<Vec<wgpu::Buffer>, String> {
        let bytes = (self.kv_layer_words * slots) as u64 * 4;
        let resize = Resize::begin(&self.device, &self.queue);
        (0..self.num_layers)
            .map(|_| resize.allocate(label, bytes, Placement::Vram))
            .collect::<Result<_, _>>()
            .map_err(|error| error.to_string())
    }

    /// Build per-slot scratch buffers, uniform param arena and bind groups for
    /// batched prompt prefill. Only valid when all layers are on the GPU.
    fn create_batch_runner(
        &self,
        kv: &[wgpu::Buffer],
        decode_act: &wgpu::Buffer,
        slot: usize,
    ) -> Result<BatchRunner, String> {
        let device = &self.device;
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let o_dim = cfg.o_dim();
        let ff = cfg.n_ff.max(cfg.n_ff_expert);
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let num_layers = self.num_layers;
        if self.first_layer != 0 {
            return Err("batched prefill requires all layers on the GPU".to_string());
        }
        let mul = |a: usize, b: usize, what: &str| -> Result<usize, String> {
            a.checked_mul(b)
                .ok_or_else(|| format!("batch activation overflow ({what})"))
        };
        let mut total_floats: usize = 0;
        let mut alloc = |n: usize| -> Result<u32, String> {
            let off = total_floats;
            // Some kernels write vec4s.
            total_floats = total_floats
                .checked_add(n.next_multiple_of(4))
                .ok_or_else(|| "batch activation size overflow".to_string())?;
            if total_floats > u32::MAX as usize {
                return Err("batch activation scratch exceeds 2^32 floats".to_string());
            }
            Ok(off as u32)
        };
        let scores_len = n_head
            .checked_mul(self.capacity)
            .ok_or_else(|| "batch attention score buffer overflow".to_string())?;
        let layout = BatchLayout {
            x: alloc(mul(BATCH_MAX, e, "x")?)?,
            norm: alloc(mul(BATCH_MAX, e, "norm")?)?,
            q: alloc(mul(BATCH_MAX, q_dim, "q")?)?,
            k: alloc(mul(BATCH_MAX, kv_dim, "k")?)?,
            v: alloc(mul(BATCH_MAX, v_dim, "v")?)?,
            attn: alloc(mul(BATCH_MAX, o_dim, "attn")?)?,
            attn_out: alloc(mul(BATCH_MAX, e, "attn_out")?)?,
            ffn_act: alloc(mul(BATCH_MAX, ff, "ffn_act")?)?,
            ffn_out: alloc(mul(BATCH_MAX, e, "ffn_out")?)?,
            router: if cfg.is_moe() {
                alloc(mul(BATCH_MAX, cfg.n_expert, "router")?)?
            } else {
                0
            },
            scores: alloc(scores_len)?,
            logits: alloc(mul(VERIFY_MAX, self.logits_step(), "logits")?)?,
        };
        let act_bytes = (total_floats as u64)
            .checked_mul(4)
            .ok_or_else(|| "batch activation buffer size overflow".to_string())?;
        let max_buffer = device.limits().max_buffer_size;
        let max_binding = device.limits().max_storage_buffer_binding_size as u64;
        if act_bytes > max_buffer || act_bytes > max_binding {
            return Err(format!(
                "batch activation scratch needs {} MiB, above GPU limits",
                act_bytes / (1024 * 1024)
            ));
        }
        let batch_act = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-batch-act"),
            size: act_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let batch_state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-batch-state"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let batch_tokens = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-batch-tokens"),
            size: (BATCH_MAX * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Uniform params arena: one slot per op, aligned for dynamic offsets.
        let align = device.limits().min_uniform_buffer_offset_alignment as usize;
        let stride = if align <= 64 { 64 } else { align };
        debug_assert!(std::mem::size_of::<AttnBatchParams>() <= 64);
        debug_assert!(std::mem::size_of::<AttnBatchI8Params>() <= 64);
        debug_assert!(std::mem::size_of::<KvI8Params>() <= 64);
        debug_assert!(stride >= 64 && stride % align == 0);
        let mut arena: Vec<u8> = Vec::new();

        let embed_gx = self.embed_grid();
        let embed_item = push_batch_item(
            &mut arena,
            stride,
            BatchBgKey::Embed,
            BatchStepKind::Embed { gx: embed_gx },
            EmbedParams {
                n_embd: e as u32,
                out_off: layout.x,
                _p0: 0,
                _p1: 0,
                _p2: 0,
                _p3: 0,
                _p4: 0,
                _p5: 0,
            },
        );
        let pre_item = push_batch_item(
            &mut arena,
            stride,
            BatchBgKey::Dummy,
            BatchStepKind::RmsNorm { gx_per_token: 1 },
            NormParams {
                n: e as u32,
                in_off: layout.x,
                out_off: layout.norm,
                weight_off: self.layer_aux[0].attn_norm,
                eps: cfg.rms_eps,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            },
        );

        let mut layer_items: Vec<Vec<BatchPlanItem>> = Vec::with_capacity(num_layers);
        let mut router_items: Vec<Vec<BatchPlanItem>> = Vec::new();
        let mut post_items: Vec<Vec<BatchPlanItem>> = Vec::new();
        if cfg.is_moe() {
            router_items.reserve(num_layers);
            post_items.reserve(num_layers);
        }
        for idx in 0..num_layers {
            let l = idx; // first_layer == 0
            let lp = |s: &str| format!("blk.{l}.{s}.weight");
            let la = &self.layer_aux[idx];
            let mut items: Vec<BatchPlanItem> = Vec::with_capacity(14 + BATCH_MAX);
            macro_rules! batch_matvec {
                ($name:expr, $rows:expr, $cols:expr, $in_off:expr, $out_off:expr, $bias:expr) => {{
                    let rows: usize = $rows;
                    let cols: usize = $cols;
                    let wi = self.weight_index[&lp($name)];
                    let (gx, gy) = self.batch_grid(rows);
                    let kernel = self.kinds.of_matrix(wi);
                    items.push(push_batch_item(
                        &mut arena,
                        stride,
                        BatchBgKey::Weight(wi),
                        BatchStepKind::Matvec { gx, gy, kernel },
                        MatvecParams {
                            rows: rows as u32,
                            cols: cols as u32,
                            in_off: $in_off,
                            out_off: $out_off,
                            bias_off: $bias,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        },
                    ));
                }};
            }

            batch_matvec!(
                "attn_q",
                q_dim,
                e,
                layout.norm,
                layout.q,
                la.q_bias.unwrap_or(NO_BIAS)
            );
            batch_matvec!(
                "attn_k",
                kv_dim,
                e,
                layout.norm,
                layout.k,
                la.k_bias.unwrap_or(NO_BIAS)
            );
            batch_matvec!(
                "attn_v",
                v_dim,
                e,
                layout.norm,
                layout.v,
                la.v_bias.unwrap_or(NO_BIAS)
            );
            if let Some(weight_off) = la.q_norm {
                items.push(push_batch_item(
                    &mut arena,
                    stride,
                    BatchBgKey::Dummy,
                    BatchStepKind::RmsNorm {
                        gx_per_token: n_head as u32,
                    },
                    NormParams {
                        n: cfg.key_len as u32,
                        in_off: layout.q,
                        out_off: layout.q,
                        weight_off,
                        eps: cfg.rms_eps,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    },
                ));
            }
            if let Some(weight_off) = la.k_norm {
                items.push(push_batch_item(
                    &mut arena,
                    stride,
                    BatchBgKey::Dummy,
                    BatchStepKind::RmsNorm {
                        gx_per_token: n_head_kv as u32,
                    },
                    NormParams {
                        n: cfg.key_len as u32,
                        in_off: layout.k,
                        out_off: layout.k,
                        weight_off,
                        eps: cfg.rms_eps,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    },
                ));
            }
            let rope_threads = (n_head + n_head_kv) * (cfg.rope_dim / 2);
            items.push(push_batch_item(
                &mut arena,
                stride,
                BatchBgKey::Dummy,
                BatchStepKind::Rope {
                    gx: div_ceil(rope_threads, WG),
                },
                RopeBatchParams {
                    q_off: layout.q,
                    k_off: layout.k,
                    n_head: n_head as u32,
                    n_head_kv: n_head_kv as u32,
                    head_dim: cfg.key_len as u32,
                    rope_dim: cfg.rope_dim as u32,
                    freq_off: self.rope_freq_off,
                    attn_factor: self.rope_attn_factor,
                    q_stride: q_dim as u32,
                    k_stride: kv_dim as u32,
                    _p0: 0,
                    _p1: 0,
                },
            ));
            if let Some(paged) = self.paged.as_ref() {
                let table_base = paged.table_base(slot as u32, idx as u32);
                let kv_layout = &paged.layout;
                let attn_scale = 1.0 / (cfg.key_len as f32).sqrt();
                let kv_gx = if self.kv_type == KvCacheType::Int8 {
                    (2 * n_head_kv) as u32
                } else {
                    div_ceil(
                        kv_layout.k_words_tok.max(kv_layout.v_words_tok) as usize,
                        WG,
                    )
                };
                items.push(push_batch_item(
                    &mut arena,
                    stride,
                    BatchBgKey::PagedKv,
                    BatchStepKind::Kv { gx: kv_gx },
                    paged::PagedKvStoreParams {
                        k_in: layout.k,
                        v_in: layout.v,
                        k_words_tok: kv_layout.k_words_tok,
                        v_words_tok: kv_layout.v_words_tok,
                        n_head_kv: n_head_kv as u32,
                        key_dim: cfg.key_len as u32,
                        value_dim: cfg.value_len as u32,
                        table_base,
                        page_words: kv_layout.page_words,
                        page_shift: kv_layout.page_shift,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        _pad3: 0,
                        _pad4: 0,
                        _pad5: 0,
                    },
                ));
                for t in 0..BATCH_MAX {
                    items.push(push_batch_item(
                        &mut arena,
                        stride,
                        BatchBgKey::PagedKv,
                        BatchStepKind::Attn {
                            gx: n_head as u32,
                            token: t,
                        },
                        paged::PagedAttnParams {
                            q_off: layout.q + (t * q_dim) as u32,
                            scores_off: layout.scores,
                            out_off: layout.attn + (t * o_dim) as u32,
                            key_dim: cfg.key_len as u32,
                            value_dim: cfg.value_len as u32,
                            group_size: cfg.gqa_group() as u32,
                            score_stride: self.capacity as u32,
                            scale: attn_scale,
                            token: t as u32,
                            table_base,
                            k_words_tok: kv_layout.k_words_tok,
                            v_words_tok: kv_layout.v_words_tok,
                            n_head_kv: n_head_kv as u32,
                            page_words: kv_layout.page_words,
                            page_shift: kv_layout.page_shift,
                            _pad: 0,
                        },
                    ));
                }
            } else {
                let k_base = Self::K_DATA_BASE;
                let v_base = self.v_data_base();
                let attn_scale = 1.0 / (cfg.key_len as f32).sqrt();
                if self.kv_type == KvCacheType::Int8 {
                    items.push(push_batch_item(
                        &mut arena,
                        stride,
                        BatchBgKey::Kv(idx),
                        BatchStepKind::Kv {
                            gx: (2 * n_head_kv) as u32,
                        },
                        KvI8Params {
                            k_in: layout.k,
                            v_in: layout.v,
                            k_base,
                            v_base,
                            k_scale_base: self.k_scale_base(),
                            v_scale_base: self.v_scale_base(),
                            k_words: (kv_dim / 4) as u32,
                            v_words: (v_dim / 4) as u32,
                            n_head_kv: n_head_kv as u32,
                            key_dim: cfg.key_len as u32,
                            value_dim: cfg.value_len as u32,
                            capacity: self.capacity as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                            _p3: 0,
                        },
                    ));
                } else {
                    items.push(push_batch_item(
                        &mut arena,
                        stride,
                        BatchBgKey::Kv(idx),
                        BatchStepKind::Kv {
                            gx: div_ceil(kv_dim.max(v_dim) / 2, WG),
                        },
                        KvParams {
                            k_in: layout.k,
                            v_in: layout.v,
                            k_base,
                            v_base,
                            k_dim: kv_dim as u32 / 2,
                            v_dim: v_dim as u32 / 2,
                            _p0: 0,
                            _p1: 0,
                        },
                    ));
                }
                let (k_stride_words, v_stride_words) = if self.kv_type == KvCacheType::Int8 {
                    ((kv_dim / 4) as u32, (v_dim / 4) as u32)
                } else {
                    ((kv_dim / 2) as u32, (v_dim / 2) as u32)
                };
                for t in 0..BATCH_MAX {
                    if self.kv_type == KvCacheType::Int8 {
                        items.push(push_batch_item(
                            &mut arena,
                            stride,
                            BatchBgKey::Kv(idx),
                            BatchStepKind::Attn {
                                gx: n_head as u32,
                                token: t,
                            },
                            AttnBatchI8Params {
                                q_off: layout.q + (t * q_dim) as u32,
                                scores_off: layout.scores,
                                out_off: layout.attn + (t * o_dim) as u32,
                                key_dim: cfg.key_len as u32,
                                value_dim: cfg.value_len as u32,
                                group_size: cfg.gqa_group() as u32,
                                k_base,
                                k_dim: k_stride_words,
                                v_base,
                                v_dim: v_stride_words,
                                score_stride: self.capacity as u32,
                                scale: attn_scale,
                                token: t as u32,
                                k_scale_base: self.k_scale_base(),
                                v_scale_base: self.v_scale_base(),
                                _p0: 0,
                            },
                        ));
                    } else {
                        items.push(push_batch_item(
                            &mut arena,
                            stride,
                            BatchBgKey::Kv(idx),
                            BatchStepKind::Attn {
                                gx: n_head as u32,
                                token: t,
                            },
                            AttnBatchParams {
                                q_off: layout.q + (t * q_dim) as u32,
                                scores_off: layout.scores,
                                out_off: layout.attn + (t * o_dim) as u32,
                                key_dim: cfg.key_len as u32,
                                value_dim: cfg.value_len as u32,
                                group_size: cfg.gqa_group() as u32,
                                k_base,
                                k_dim: k_stride_words,
                                v_base,
                                v_dim: v_stride_words,
                                score_stride: self.capacity as u32,
                                scale: attn_scale,
                                token: t as u32,
                                _p0: 0,
                                _p1: 0,
                                _p2: 0,
                            },
                        ));
                    }
                }
            }
            batch_matvec!(
                "attn_output",
                e,
                o_dim,
                layout.attn,
                layout.attn_out,
                la.o_bias.unwrap_or(NO_BIAS)
            );
            items.push(push_batch_item(
                &mut arena,
                stride,
                BatchBgKey::Dummy,
                BatchStepKind::ResNorm,
                ResNormParams {
                    n: e as u32,
                    x_off: layout.x,
                    delta_off: layout.attn_out,
                    norm_off: layout.norm,
                    weight_off: la.ffn_norm,
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                },
            ));
            if cfg.is_moe() {
                // MoE: batch attention + ffn_norm ResNorm stay in `items`; the
                // router matvec and post-FFN residual+norm are separate ops so
                // the host can route and run the expert cache between them.
                let ne = cfg.n_expert;
                let router_i = self.weight_index[&lp("ffn_gate_inp")];
                router_items.push(vec![push_batch_item(
                    &mut arena,
                    stride,
                    BatchBgKey::Weight(router_i),
                    BatchStepKind::Matvec {
                        gx: (ne as u32).min(65535),
                        gy: div_ceil(ne, 65535),
                        kernel: self.kinds.of_matrix(router_i),
                    },
                    MatvecParams {
                        rows: ne as u32,
                        cols: e as u32,
                        in_off: layout.norm,
                        out_off: layout.router,
                        bias_off: NO_BIAS,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    },
                )]);
                let next_norm = if idx + 1 < num_layers {
                    self.layer_aux[idx + 1].attn_norm
                } else {
                    self.output_norm
                };
                post_items.push(vec![push_batch_item(
                    &mut arena,
                    stride,
                    BatchBgKey::Dummy,
                    BatchStepKind::ResNorm,
                    ResNormParams {
                        n: e as u32,
                        x_off: layout.x,
                        delta_off: layout.ffn_out,
                        norm_off: layout.norm,
                        weight_off: next_norm,
                        eps: cfg.rms_eps,
                        _p0: 0,
                        _p1: 0,
                    },
                )]);
            } else {
                let gate_i = self.weight_index[&lp("ffn_gate")];
                let up_i = self.weight_index[&lp("ffn_up")];
                let (gx, gy) = self.batch_grid(ff);
                items.push(push_batch_item(
                    &mut arena,
                    stride,
                    BatchBgKey::GateUp(gate_i, up_i),
                    BatchStepKind::GateUp {
                        gx,
                        gy,
                        kernel: self.kinds.of_gate_up([gate_i, up_i]),
                    },
                    GateUpParams {
                        rows: ff as u32,
                        cols: e as u32,
                        in_off: layout.norm,
                        out_off: layout.ffn_act,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                    },
                ));
                batch_matvec!("ffn_down", e, ff, layout.ffn_act, layout.ffn_out, NO_BIAS);
                let next_norm = if idx + 1 < num_layers {
                    self.layer_aux[idx + 1].attn_norm
                } else {
                    self.output_norm
                };
                items.push(push_batch_item(
                    &mut arena,
                    stride,
                    BatchBgKey::Dummy,
                    BatchStepKind::ResNorm,
                    ResNormParams {
                        n: e as u32,
                        x_off: layout.x,
                        delta_off: layout.ffn_out,
                        norm_off: layout.norm,
                        weight_off: next_norm,
                        eps: cfg.rms_eps,
                        _p0: 0,
                        _p1: 0,
                    },
                ));
            }
            layer_items.push(items);
        }
        let copy_item = push_batch_item(
            &mut arena,
            stride,
            BatchBgKey::Copy,
            BatchStepKind::CopyLast {
                gx: div_ceil(e, WG),
            },
            CopyLastParams {
                n: e as u32,
                src_off: layout.norm,
                dst_off: self.act_layout.norm,
                _p0: 0,
                _p1: 0,
                _p2: 0,
                _p3: 0,
                _p4: 0,
            },
        );
        // Batched vocabulary head: one weight read for every row of the chunk.
        // The final layer's residual RMSNorm already wrote the output-normalized
        // hidden rows into `layout.norm` for all tokens.
        let vocab = cfg.n_vocab;
        let (gx, gy) = self.batch_grid(vocab);
        let head_item = push_batch_item(
            &mut arena,
            stride,
            BatchBgKey::Weight(self.output_idx),
            BatchStepKind::Matvec {
                gx,
                gy,
                kernel: self.kinds.of_matrix(self.output_idx),
            },
            MatvecParams {
                rows: vocab as u32,
                cols: e as u32,
                in_off: layout.norm,
                out_off: layout.logits,
                bias_off: NO_BIAS,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            },
        );
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-batch-params"),
            contents: &arena,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (ops_embed, ops_pre, layer_ops, router_ops, post_ops, ops_copy, ops_head, bind_groups) = {
            let make_bg = |key: BatchBgKey| -> wgpu::BindGroup {
                let (act_buf, w1, w2): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer) = match key {
                    BatchBgKey::Dummy | BatchBgKey::Kv(_) => {
                        (&batch_act, &self.dummy_weight, &self.dummy_weight)
                    }
                    BatchBgKey::Embed => (&batch_act, &self.weights[self.embed_idx], &batch_tokens),
                    BatchBgKey::Copy => (decode_act, &batch_act, &self.dummy_weight),
                    BatchBgKey::Weight(i) => (&batch_act, &self.weights[i], &self.dummy_weight),
                    BatchBgKey::GateUp(i, j) => (&batch_act, &self.weights[i], &self.weights[j]),
                    BatchBgKey::PagedKv => (
                        &batch_act,
                        &self.dummy_weight,
                        &self
                            .paged
                            .as_ref()
                            .expect("paged KV batch bind group without paged state")
                            .table,
                    ),
                };
                let kv_buf: &wgpu::Buffer = match key {
                    BatchBgKey::PagedKv => {
                        &self
                            .paged
                            .as_ref()
                            .expect("paged KV batch bind group without paged state")
                            .pages
                    }
                    BatchBgKey::Kv(layer) => &kv[layer],
                    _ => &self.dummy_kv,
                };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("loki-batch-op"),
                    layout: &self._batch_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: act_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.aux.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &params_buf,
                                offset: 0,
                                size: NonZeroU64::new(64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: batch_state.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: w1.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: kv_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: w2.as_entire_binding(),
                        },
                    ],
                })
            };
            let mut bg_map: HashMap<BatchBgKey, usize> = HashMap::new();
            let mut bind_groups: Vec<wgpu::BindGroup> = Vec::new();
            let mut to_ops = |items: Vec<BatchPlanItem>| -> Vec<BatchOp> {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let bg = match bg_map.get(&item.key) {
                        Some(&idx) => idx,
                        None => {
                            let idx = bind_groups.len();
                            bind_groups.push(make_bg(item.key));
                            bg_map.insert(item.key, idx);
                            idx
                        }
                    };
                    out.push(BatchOp {
                        kind: item.kind,
                        bg,
                        param_off: item.param_off,
                        paged_kv: item.key == BatchBgKey::PagedKv,
                    });
                }
                out
            };
            let ops_embed = to_ops(vec![embed_item]).pop();
            let ops_pre = to_ops(vec![pre_item]);
            let mut layer_ops = Vec::with_capacity(layer_items.len());
            for items in layer_items {
                layer_ops.push(to_ops(items));
            }
            let mut router_ops = Vec::with_capacity(router_items.len());
            for items in router_items {
                router_ops.extend(to_ops(items));
            }
            let mut post_ops = Vec::with_capacity(post_items.len());
            for items in post_items {
                post_ops.push(to_ops(items));
            }
            let ops_copy = to_ops(vec![copy_item]);
            let ops_head = to_ops(vec![head_item]);
            (
                ops_embed,
                ops_pre,
                layer_ops,
                router_ops,
                post_ops,
                ops_copy,
                ops_head,
                bind_groups,
            )
        };

        Ok(BatchRunner {
            act: batch_act,
            state: batch_state,
            tokens_buf: batch_tokens,
            ops_embed,
            ops_pre,
            layer_ops,
            ops_copy,
            ops_head,
            logits_off: layout.logits,
            router_ops,
            post_ops,
            is_moe: cfg.is_moe(),
            layout,
            bind_groups,
            _params: params_buf,
        })
    }
}

impl GpuShared {
    /// Create the shared GPU context, upload all weights once, and compile pipelines.
    #[allow(clippy::too_many_arguments, dead_code)]
    fn new(
        gguf: &Arc<GgufFile>,
        cfg: ModelConfig,
        capacity: usize,
        weight_format: GpuWeightFormat,
        gpu_layers: usize,
        kv_type: KvCacheType,
        slots: usize,
        paging: Option<&KvPagingRequest>,
        fingerprint: u64,
        moe_cache_bytes: u64,
        moe_storage: Option<crate::moe_cache::ExpertStorageMode>,
        moe_fast_path: crate::config::MoeFastPath,
    ) -> Result<Self, String> {
        Self::new_with_tier(
            gguf,
            cfg,
            capacity,
            weight_format,
            gpu_layers,
            kv_type,
            slots,
            paging,
            fingerprint,
            moe_cache_bytes,
            moe_storage,
            moe_fast_path,
            None,
        )
    }

    /// Like [`GpuShared::new`] with an optional host-RAM/disk expert tier used
    /// by GPU MoE expert loads (`gpu+disk` streaming / full-GPU host tier).
    #[allow(clippy::too_many_arguments)]
    fn new_with_tier(
        gguf: &Arc<GgufFile>,
        cfg: ModelConfig,
        capacity: usize,
        weight_format: GpuWeightFormat,
        gpu_layers: usize,
        kv_type: KvCacheType,
        slots: usize,
        paging: Option<&KvPagingRequest>,
        fingerprint: u64,
        moe_cache_bytes: u64,
        moe_storage: Option<crate::moe_cache::ExpertStorageMode>,
        moe_fast_path: crate::config::MoeFastPath,
        offload_tier: Option<Arc<crate::expert_tier::ExpertTier>>,
    ) -> Result<Self, String> {
        let weight_format = crate::planner::resolve_gpu_weights(gguf, &cfg, weight_format);
        let weight_f16 = weight_format == GpuWeightFormat::F16;
        let weight_q8 = weight_format == GpuWeightFormat::Q8_0;
        let total_layers = cfg.n_layer;
        let num_layers = gpu_layers.max(1).min(total_layers);
        let first_layer = total_layers - num_layers;
        if cfg.is_moe() && paging.is_some() {
            return Err(
                "MoE models are not supported with paged KV in Phase 1; omit --kv-page-dir"
                    .to_string(),
            );
        }
        if capacity == 0 {
            return Err("KV cache capacity must be positive".to_string());
        }
        validate_model(gguf.as_ref(), &cfg).map_err(|e| e.to_string())?;
        cfg.validate_gpu_kv_dims(kv_type)?;

        #[cfg(not(test))]
        let (adapter_info, device, queue) = create_gpu_device()?;
        #[cfg(test)]
        let (adapter_info, device, queue) = test_shared_device()?;
        let device_limits = device.limits();
        check_uniform_alignment_bound(device_limits.min_uniform_buffer_offset_alignment)?;
        let max_buffer = device_limits.max_buffer_size;
        let max_binding = device_limits.max_storage_buffer_binding_size as u64;
        let adapter_label = format!(
            "{} ({}, {})",
            adapter_info.name, adapter_info.backend, adapter_info.device_type
        );

        // Bind group layout shared by every compute pass.
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-gpu-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-gpu-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let split_attn = paging.is_none()
            && kv_type == KvCacheType::F16
            && cfg.key_len == cfg.value_len
            && gpu_attention::fits(cfg.key_len, cfg.gqa_group());
        // --- Weight matrices: only the GPU-resident layers + output head ---
        let has_output = gguf.tensor("output.weight").is_some();
        let mut weight_names: Vec<String> = Vec::new();
        if first_layer == 0 || !has_output {
            weight_names.push("token_embd.weight".to_string());
        }
        if has_output {
            weight_names.push("output.weight".to_string());
        }
        for l in first_layer..total_layers {
            let suffixes: &[&str] = if cfg.is_moe() {
                &MOE_GPU_WEIGHT_SUFFIXES
            } else {
                &DENSE_GPU_WEIGHT_SUFFIXES
            };
            for suffix in suffixes {
                weight_names.push(format!("blk.{l}.{suffix}"));
            }
        }
        let kinds = stored::Kinds::new(gguf, &weight_names, weight_format)?;
        let embed_kind = kinds.kind(0);
        let embed_single = SINGLE_MATRICES.embed(embed_kind);
        let embed_batch = BATCH_MATRICES.embed(embed_kind);
        let pipelines = std::thread::scope(|scope| {
            let compiler = Compiler {
                scope,
                device: &device,
                layout: &layout,
            };
            Pipelines {
                matvec: kinds
                    .matvec
                    .iter()
                    .map(|&kinds| {
                        let own;
                        let source = match weight_format {
                            GpuWeightFormat::Auto => {
                                own = SINGLE_MATRICES.matvec(kinds);
                                &own
                            }
                            GpuWeightFormat::F16 => include_str!("shaders/matvec_f16.wgsl"),
                            GpuWeightFormat::Q8_0 => include_str!("shaders/matvec_q8.wgsl"),
                            GpuWeightFormat::F32 => include_str!("shaders/matvec.wgsl"),
                        };
                        compiler.pipeline("loki-matvec", source)
                    })
                    .collect(),
                qkv: kinds
                    .qkv
                    .iter()
                    .map(|&kinds| {
                        let own;
                        let source = match weight_format {
                            GpuWeightFormat::Auto => {
                                own = SINGLE_MATRICES.qkv(kinds);
                                &own
                            }
                            GpuWeightFormat::F16 => include_str!("shaders/qkv_fused_f16.wgsl"),
                            GpuWeightFormat::Q8_0 => include_str!("shaders/qkv_fused_q8.wgsl"),
                            GpuWeightFormat::F32 => include_str!("shaders/qkv_fused.wgsl"),
                        };
                        compiler.pipeline("loki-qkv-fused", source)
                    })
                    .collect(),
                rmsnorm: compiler.pipeline("loki-rmsnorm", include_str!("shaders/rmsnorm.wgsl")),
                qk_norm: compiler.pipeline("loki-qk-norm", include_str!("shaders/qk_norm.wgsl")),
                rope_kv: compiler.pipeline(
                    "loki-rope-kv",
                    match kv_type {
                        KvCacheType::F16 => include_str!("shaders/rope_kv_store.wgsl"),
                        KvCacheType::Int8 => include_str!("shaders/rope_kv_store_i8.wgsl"),
                        KvCacheType::F32 => unreachable!("GPU KV cache rejects f32"),
                    },
                ),
                attn: compiler.pipeline(
                    "loki-attn-fused",
                    match kv_type {
                        KvCacheType::F16 => concat!(
                            include_str!("shaders/attn_fused.wgsl"),
                            include_str!("shaders/attn_values.wgsl")
                        ),
                        KvCacheType::Int8 => include_str!("shaders/attn_fused_i8.wgsl"),
                        KvCacheType::F32 => unreachable!("GPU KV cache rejects f32"),
                    },
                ),
                split_attn: split_attn.then(|| {
                    let source =
                        gpu_attention::source(cfg.key_len, cfg.gqa_group(), 1, ATTENTION_BINDINGS);
                    ["part", "join"].map(|entry| compiler.entry(entry, &source, entry))
                }),
                gate_up: kinds
                    .gate_up
                    .iter()
                    .map(|&kinds| {
                        let own;
                        let source = match weight_format {
                            GpuWeightFormat::Auto => {
                                own = SINGLE_MATRICES.gate_up(kinds);
                                &own
                            }
                            GpuWeightFormat::F16 => include_str!("shaders/gate_up_silu_f16.wgsl"),
                            GpuWeightFormat::Q8_0 => include_str!("shaders/gate_up_silu_q8.wgsl"),
                            GpuWeightFormat::F32 => include_str!("shaders/gate_up_silu.wgsl"),
                        };
                        compiler.pipeline("loki-gate-up-silu", source)
                    })
                    .collect(),
                residual_rmsnorm: compiler.pipeline(
                    "loki-residual-rmsnorm",
                    include_str!("shaders/residual_rmsnorm.wgsl"),
                ),
                embed: compiler.pipeline(
                    "loki-embed",
                    match weight_format {
                        GpuWeightFormat::Auto => &embed_single,
                        GpuWeightFormat::F16 => include_str!("shaders/embed_f16.wgsl"),
                        GpuWeightFormat::Q8_0 => include_str!("shaders/embed_q8.wgsl"),
                        GpuWeightFormat::F32 => include_str!("shaders/embed.wgsl"),
                    },
                ),
            }
        });

        // --- Batched prefill bind group layout: binding 2 has a dynamic offset
        // into a uniform params arena, binding 3 is the per-chunk BatchState. ---
        let batch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-gpu-batch-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(16),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let batch_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-gpu-batch-layout"),
            bind_group_layouts: &[&batch_bgl],
            push_constant_ranges: &[],
        });
        let batch_pipelines = std::thread::scope(|scope| {
            let compiler = Compiler {
                scope,
                device: &device,
                layout: &batch_layout,
            };
            BatchPipelines {
                matvec: kinds
                    .matvec
                    .iter()
                    .map(|&kinds| {
                        let own;
                        let source = match weight_format {
                            GpuWeightFormat::Auto => {
                                own = BATCH_MATRICES.matvec(kinds);
                                &own
                            }
                            GpuWeightFormat::F16 => include_str!("shaders/matvec_batch_f16.wgsl"),
                            GpuWeightFormat::Q8_0 => include_str!("shaders/matvec_batch_q8.wgsl"),
                            GpuWeightFormat::F32 => include_str!("shaders/matvec_batch_f32.wgsl"),
                        };
                        compiler.pipeline("loki-batch-matvec", source)
                    })
                    .collect(),
                gate_up: kinds
                    .gate_up
                    .iter()
                    .map(|&kinds| {
                        let own;
                        let source = match weight_format {
                            GpuWeightFormat::Auto => {
                                own = BATCH_MATRICES.gate_up(kinds);
                                &own
                            }
                            GpuWeightFormat::F16 => {
                                include_str!("shaders/gate_up_silu_batch_f16.wgsl")
                            }
                            GpuWeightFormat::Q8_0 => {
                                include_str!("shaders/gate_up_silu_batch_q8.wgsl")
                            }
                            GpuWeightFormat::F32 => {
                                include_str!("shaders/gate_up_silu_batch_f32.wgsl")
                            }
                        };
                        compiler.pipeline("loki-batch-gate-up-silu", source)
                    })
                    .collect(),
                embed: compiler.pipeline(
                    "loki-batch-embed",
                    match weight_format {
                        GpuWeightFormat::Auto => &embed_batch,
                        GpuWeightFormat::F16 => include_str!("shaders/embed_batch_f16.wgsl"),
                        GpuWeightFormat::Q8_0 => include_str!("shaders/embed_batch_q8.wgsl"),
                        GpuWeightFormat::F32 => include_str!("shaders/embed_batch_f32.wgsl"),
                    },
                ),
                rmsnorm: compiler
                    .pipeline("loki-batch-rmsnorm", include_str!("shaders/rmsnorm.wgsl")),
                resnorm: compiler.pipeline(
                    "loki-batch-resnorm",
                    include_str!("shaders/residual_rmsnorm_batch.wgsl"),
                ),
                rope: compiler.pipeline("loki-batch-rope", include_str!("shaders/rope_batch.wgsl")),
                kv: compiler.pipeline(
                    "loki-batch-kv",
                    match kv_type {
                        KvCacheType::F16 => include_str!("shaders/kv_store_batch.wgsl"),
                        KvCacheType::Int8 => include_str!("shaders/kv_store_batch_i8.wgsl"),
                        KvCacheType::F32 => unreachable!("GPU KV cache rejects f32"),
                    },
                ),
                attn: compiler.pipeline(
                    "loki-batch-attn",
                    match kv_type {
                        KvCacheType::F16 => include_str!("shaders/attn_batch.wgsl"),
                        KvCacheType::Int8 => include_str!("shaders/attn_batch_i8.wgsl"),
                        KvCacheType::F32 => unreachable!("GPU KV cache rejects f32"),
                    },
                ),
                copy_last: compiler.pipeline(
                    "loki-batch-copy-last",
                    include_str!("shaders/copy_last_norm.wgsl"),
                ),
            }
        });

        let e = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let o_dim = cfg.o_dim();
        let ff = cfg.n_ff.max(cfg.n_ff_expert);
        let n_layer = cfg.n_layer;
        let vocab = cfg.n_vocab;
        let n_head = cfg.n_head;

        // --- 1-D helper vectors in `aux` (only for layers resident on the GPU) ---
        let mut aux: Vec<f32> = kinds.tables();
        let mut layer_aux: Vec<LayerAux> = Vec::with_capacity(num_layers);
        for l in first_layer..n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let flags = layer_flags(gguf, l, &cfg);
            let attn_norm = push_aux(
                &mut aux,
                &load_vector(gguf, &p("attn_norm.weight"), e).map_err(|e| e.to_string())?,
            );
            let ffn_norm = push_aux(
                &mut aux,
                &load_vector(gguf, &p("ffn_norm.weight"), e).map_err(|e| e.to_string())?,
            );
            let mut rotary_bias = |name: String, len, present| -> Result<Option<u32>, String> {
                let bias = load_optional_vector(gguf, &name, len, present);
                Ok(bias.map_err(|e| e.to_string())?.map(|mut bias| {
                    if cfg.has_rotary_pair_rows(&name) {
                        for head in bias.chunks_exact_mut(cfg.key_len) {
                            split_rotary_pairs(head, 1, cfg.rope_dim);
                        }
                    }
                    push_aux(&mut aux, &bias)
                }))
            };
            let q_bias = rotary_bias(p("attn_q.bias"), q_dim, flags.q_bias)?;
            let k_bias = rotary_bias(p("attn_k.bias"), kv_dim, flags.k_bias)?;
            let v_bias = load_optional_aux(gguf, &mut aux, &p("attn_v.bias"), v_dim, flags.v_bias)?;
            let o_bias =
                load_optional_aux(gguf, &mut aux, &p("attn_output.bias"), e, flags.o_bias)?;
            let q_norm = load_optional_aux(
                gguf,
                &mut aux,
                &p("attn_q_norm.weight"),
                cfg.key_len,
                flags.q_norm,
            )?;
            let k_norm = load_optional_aux(
                gguf,
                &mut aux,
                &p("attn_k_norm.weight"),
                cfg.key_len,
                flags.k_norm,
            )?;
            layer_aux.push(LayerAux {
                attn_norm,
                ffn_norm,
                q_bias,
                k_bias,
                v_bias,
                o_bias,
                q_norm,
                k_norm,
            });
        }
        let output_norm = push_aux(
            &mut aux,
            &load_vector(gguf, "output_norm.weight", e).map_err(|e| e.to_string())?,
        );
        let (rope_freqs, rope_attn_factor) = build_rope_freqs(&cfg);
        let rope_freq_off = push_aux(&mut aux, &rope_freqs);

        let mut weight_buffers: Vec<WeightBuffer> = Vec::with_capacity(weight_names.len());
        let mut weight_index: HashMap<String, usize> = HashMap::with_capacity(weight_names.len());
        for (at, name) in weight_names.iter().enumerate() {
            if weight_format == GpuWeightFormat::Auto && kinds.kind(at) != "f16" {
                let bytes = stored_rows(gguf, &cfg, name)?;
                if bytes.len() as u64 > max_buffer.min(max_binding) {
                    return Err(format!(
                        "tensor '{name}' needs {} MiB, above the GPU storage-buffer limit ({} MiB binding / {} MiB buffer)",
                        bytes.len() / (1024 * 1024),
                        max_binding / (1024 * 1024),
                        max_buffer / (1024 * 1024)
                    ));
                }
                weight_index.insert(name.clone(), weight_buffers.len());
                weight_buffers.push(WeightBuffer::init(&device, &queue, name, &bytes));
                continue;
            }
            let mut values = gguf
                .tensor_f32(name)
                .map_err(|e| format!("failed to dequantize '{name}' for GPU upload: {e}"))?;
            if cfg.has_rotary_pair_rows(name) {
                values
                    .par_chunks_exact_mut(cfg.key_len * e)
                    .for_each(|head| split_rotary_pairs(head, e, cfg.rope_dim));
            }
            let (buf, bytes) = if weight_f16 || weight_format == GpuWeightFormat::Auto {
                let info = gguf
                    .tensor(name)
                    .ok_or_else(|| format!("tensor '{name}' missing"))?;
                if info.dims[0] % 2 != 0 || values.len() % 2 != 0 {
                    return Err(format!(
                        "GPU f16 weights require even matrix widths, but '{name}' has {} columns; use --gpu-weights f32",
                        info.dims[0]
                    ));
                }
                let mut words: Vec<u32> = Vec::with_capacity(values.len() / 2);
                for pair in values.chunks_exact(2) {
                    let lo = half::f16::from_f32(pair[0]).to_bits() as u32;
                    let hi = half::f16::from_f32(pair[1]).to_bits() as u32;
                    words.push(lo | (hi << 16));
                }
                let bytes = (words.len() as u64) * 4;
                if bytes > max_buffer || bytes > max_binding {
                    return Err(format!(
                        "tensor '{name}' needs {} MiB, above the GPU storage-buffer limit ({} MiB binding / {} MiB buffer)",
                        bytes / (1024 * 1024),
                        max_binding / (1024 * 1024),
                        max_buffer / (1024 * 1024)
                    ));
                }
                let buf = WeightBuffer::init(&device, &queue, name, bytemuck::cast_slice(&words));
                (buf, bytes)
            } else if weight_q8 {
                let info = gguf
                    .tensor(name)
                    .ok_or_else(|| format!("tensor '{name}' missing"))?;
                let cols = info.dims[0] as usize;
                let words = quantize_q8_0(name, &values, cols)?;
                let bytes = (words.len() as u64)
                    .checked_mul(4)
                    .ok_or_else(|| format!("tensor '{name}' size overflow"))?;
                if bytes > max_buffer || bytes > max_binding {
                    return Err(format!(
                        "GPU q8_0 tensor '{name}' needs {} MiB, above the GPU storage-buffer limit ({} MiB binding / {} MiB buffer)",
                        bytes / (1024 * 1024),
                        max_binding / (1024 * 1024),
                        max_buffer / (1024 * 1024)
                    ));
                }
                let buf = WeightBuffer::init(&device, &queue, name, bytemuck::cast_slice(&words));
                (buf, bytes)
            } else {
                let bytes = (values.len() as u64)
                    .checked_mul(4)
                    .ok_or_else(|| format!("tensor '{name}' size overflow"))?;
                if bytes > max_buffer || bytes > max_binding {
                    return Err(format!(
                        "tensor '{name}' needs {} MiB, above the GPU storage-buffer limit ({} MiB binding / {} MiB buffer)",
                        bytes / (1024 * 1024),
                        max_binding / (1024 * 1024),
                        max_buffer / (1024 * 1024)
                    ));
                }
                let buf = WeightBuffer::init(&device, &queue, name, bytemuck::cast_slice(&values));
                (buf, bytes)
            };
            let _ = bytes;
            weight_index.insert(name.clone(), weight_buffers.len());
            weight_buffers.push(buf);
        }
        let embed_idx = weight_index.get("token_embd.weight").copied().unwrap_or(0);
        let output_idx = if has_output {
            weight_index["output.weight"]
        } else {
            weight_index["token_embd.weight"]
        };

        // --- Activation scratch layout ---
        let mut total_floats: usize = 0;
        let mut alloc = |n: usize| -> Result<u32, String> {
            let off = total_floats;
            // The attention reads vec4s.
            total_floats = total_floats
                .checked_add(n.next_multiple_of(4))
                .ok_or_else(|| "activation scratch size overflow".to_string())?;
            if total_floats > u32::MAX as usize {
                return Err("activation scratch exceeds 2^32 floats".to_string());
            }
            Ok(off as u32)
        };
        let scores_len = n_head
            .checked_mul(capacity)
            .ok_or_else(|| "attention score buffer overflow".to_string())?
            .max(gpu_attention::part_floats(cfg.key_len, n_head, capacity));
        let act_layout = ActLayout {
            x: alloc(e)?,
            norm: alloc(e)?,
            q: alloc(q_dim)?,
            k: alloc(kv_dim)?,
            v: alloc(v_dim)?,
            attn: alloc(o_dim)?,
            attn_out: alloc(e)?,
            ffn_act: alloc(ff)?,
            ffn_out: alloc(e)?,
            router: if cfg.is_moe() {
                alloc(cfg.n_expert)?
            } else {
                0
            },
            logits: alloc(vocab)?,
            scores: alloc(scores_len)?,
        };
        let act_bytes = (total_floats as u64)
            .checked_mul(4)
            .ok_or_else(|| "activation buffer size overflow".to_string())?;
        if act_bytes > max_buffer || act_bytes > max_binding {
            return Err(format!(
                "activation scratch needs {} MiB, above GPU limits",
                act_bytes / (1024 * 1024)
            ));
        }
        let aux_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-aux"),
            contents: bytemuck::cast_slice(&aux),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_weight = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-dummy-weight"),
            contents: bytemuck::bytes_of(&[0f32; 4]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_kv = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-dummy-kv"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // GPU KV layout (in u32 words):
        //   f16:  K data [layer][pos][kv_head][key_dim/2 words] (packed f16 pairs),
        //         V data after all K layers.
        //   int8: K data [layer][pos][kv_head][key_dim/4 words] (packed 4 x i8),
        //         V data, then K scales [layer][kv_head][pos] (f32 bitcast)
        //         and V scales; scale arrays are `capacity * n_head_kv` words/layer.
        let n_head_kv = cfg.n_head_kv;
        let scale_layer = capacity
            .checked_mul(n_head_kv)
            .ok_or_else(|| "KV cache size overflow".to_string())?;
        let (k_words_tok, v_words_tok, k_scale_layer, v_scale_layer) = match kv_type {
            KvCacheType::F16 => (kv_dim / 2, v_dim / 2, 0usize, 0usize),
            KvCacheType::Int8 => (kv_dim / 4, v_dim / 4, scale_layer, scale_layer),
            KvCacheType::F32 => {
                return Err("f32 KV cache is not supported on the GPU backend".to_string())
            }
        };
        let k_layer_words = capacity
            .checked_mul(k_words_tok)
            .ok_or_else(|| "KV cache size overflow".to_string())?;
        let v_layer_words = capacity
            .checked_mul(v_words_tok)
            .ok_or_else(|| "KV cache size overflow".to_string())?;
        let per_layer_words = k_layer_words
            .checked_add(v_layer_words)
            .and_then(|x| x.checked_add(k_scale_layer + v_scale_layer))
            .ok_or_else(|| "KV cache size overflow".to_string())?;
        let layer_bytes = (per_layer_words as u64)
            .checked_mul(4)
            .ok_or_else(|| "KV cache byte size overflow".to_string())?;
        let kv_bytes = layer_bytes
            .checked_mul(num_layers as u64)
            .ok_or_else(|| "KV cache byte size overflow".to_string())?;
        let largest = max_buffer.min(device.limits().max_storage_buffer_binding_size as u64);
        check_logical_kv_limits(per_layer_words, layer_bytes, largest, paging.is_some())?;
        let paged = match paging {
            Some(req) => Some(paged::PagedKv::new(
                &device,
                &queue,
                &layout,
                &batch_layout,
                &cfg,
                kv_type,
                capacity,
                num_layers as u32,
                slots.max(1) as u32,
                fingerprint,
                req,
            )?),
            None => None,
        };
        let mut shared = Self {
            device,
            queue,
            cfg,
            capacity,
            adapter_label,
            _bgl: bgl,
            _layout: layout,
            pipelines,
            _batch_bgl: batch_bgl,
            _batch_layout: batch_layout,
            batch_pipelines,
            prompt_pipelines: OnceLock::new(),
            aux: aux_buf,
            dummy_weight,
            dummy_kv,
            weights: weight_buffers,
            weight_index,
            layer_aux,
            embed_idx,
            output_idx,
            output_norm,
            rope_freq_off,
            rope_attn_factor,
            act_layout,
            act_bytes,
            kv_type,
            kv_bytes,
            k_layer_words,
            v_layer_words,
            k_scale_layer,
            staging_size: {
                // Holds one vocabulary row for decode, or up to VERIFY_MAX rows
                // for batched speculative verification readback.
                let staging_size = (vocab as u64) * 4 * VERIFY_MAX as u64;
                if staging_size > max_buffer {
                    return Err("vocabulary staging buffer exceeds GPU limit".to_string());
                }
                staging_size
            },
            weight_format,
            kinds,
            first_layer,
            num_layers,
            kv_layer_words: per_layer_words,
            slot_count: slots.max(1),
            md: None,
            long_prompt: SharedPrompt::default(),
            coord: None,
            paged,
            moe: None,
        };
        if shared.cfg.is_moe() {
            let storage = moe_storage.ok_or_else(|| {
                "internal error: GPU MoE storage mode was not resolved before initialization"
                    .to_string()
            })?;
            let moe = GpuMoe::new_with_tier(
                &shared.device,
                &shared.queue,
                &shared.cfg,
                storage,
                num_layers,
                moe_cache_bytes,
                Arc::clone(gguf),
                moe_fast_path,
                offload_tier,
            )?;
            shared.moe = Some(moe);
        }
        shared.try_enable_md();
        Ok(shared)
    }

    /// Snapshot of paged KV statistics, if paging is enabled for this context.
    /// Non-blocking (cached snapshot from `PagedKv::stats`).
    pub(crate) fn paged_stats(&self) -> Option<KvPagingStats> {
        self.paged.as_ref().map(|p| p.stats())
    }

    #[cfg(test)]
    pub(crate) fn set_test_paged_restore_failure(&self, after_layer: Option<u32>) -> bool {
        if let Some(paged) = self.paged.as_ref() {
            paged.set_test_restore_write_failure(after_layer);
            true
        } else {
            false
        }
    }

    /// Enable multi-slot batched decode when this is a full-GPU context with
    /// more than one slot and a shared KV pool fits GPU buffer limits. Any
    /// failure (or an oversized pool) is reported and leaves the engine on the
    /// legacy per-runner KV path.
    fn try_enable_md(&mut self) {
        if self.paged.is_some()
            || self.cfg.is_moe()
            || self.first_layer != 0
            || self.slot_count <= 1
            || self.md.is_some()
        {
            return;
        }
        match self.build_md_resources() {
            Ok(md) => {
                self.coord = Some(CoordCore::new(self.slot_count));
                self.md = Some(md);
            }
            Err(reason) => {
                eprintln!("loki: answers at the same time take turns on the GPU: {reason}");
            }
        }
    }

    /// Build the shared multi-slot decode resources (activation arena, KV
    /// pool, metadata, uniform parameter arena, pipelines and bind groups).
    fn build_md_resources(&self) -> Result<MdResources, String> {
        let device = &self.device;
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let o_dim = cfg.o_dim();
        let ff = cfg.n_ff;
        let vocab = cfg.n_vocab;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let capacity = self.capacity;
        let limits = device.limits();
        let max_buffer = limits.max_buffer_size;
        let max_binding = limits.max_storage_buffer_binding_size as u64;
        if self.first_layer != 0 {
            return Err("multi-slot decode requires all layers on the GPU".to_string());
        }
        check_md_param_alignment(limits.min_uniform_buffer_offset_alignment)?;

        let layer_words = self
            .kv_layer_words
            .checked_mul(self.slot_count)
            .ok_or_else(|| "shared KV pool size overflow".to_string())?;
        if layer_words > u32::MAX as usize {
            return Err("shared KV pool exceeds 32-bit shader addressing".to_string());
        }
        let layer_bytes = (layer_words as u64)
            .checked_mul(4)
            .ok_or_else(|| "shared KV pool byte size overflow".to_string())?;
        if layer_bytes > max_buffer || layer_bytes > max_binding {
            return Err(format!(
                "their attention caches need {} MiB per layer, above the GPU's limit of {} MiB",
                layer_bytes / (1024 * 1024),
                max_buffer.min(max_binding) / (1024 * 1024)
            ));
        }

        // Bind group layout for the multi-row special shaders: act, aux,
        // params (dynamic uniform), kv pool, row metadata.
        let md_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-md-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(MD_PARAM_STRIDE as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let md_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-md-layout"),
            bind_group_layouts: &[&md_bgl],
            push_constant_ranges: &[],
        });
        // Bind group layout for the fused multi-row Q/K/V batch shader:
        // act, aux, params (dynamic uniform), state, Q/K/V weight buffers.
        let md_qkv_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-md-qkv-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(MD_PARAM_STRIDE as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let md_qkv_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-md-qkv-layout"),
            bind_group_layouts: &[&md_qkv_bgl],
            push_constant_ranges: &[],
        });
        let pipelines = std::thread::scope(|scope| {
            let [cache, qkv, batch] =
                [&md_layout, &md_qkv_layout, &self._batch_layout].map(|layout| Compiler {
                    scope,
                    device,
                    layout,
                });
            let products = (self.weight_format == GpuWeightFormat::Auto)
                .then(|| rows::Products::new(&self.kinds, &batch, &qkv));
            // The kernels for other formats.
            let own = products.is_none().then_some(&self.kinds);
            MdPipelines {
                products,
                split_attn: self.row_attention(&cache),
                rope_kv: cache.pipeline(
                    "loki-md-rope-kv",
                    &rows::with_rows(match self.kv_type {
                        KvCacheType::F16 => include_str!("shaders/md_rope_kv.wgsl"),
                        KvCacheType::Int8 => include_str!("shaders/md_rope_kv_i8.wgsl"),
                        KvCacheType::F32 => unreachable!("GPU KV cache rejects f32"),
                    }),
                ),
                attn: cache.pipeline(
                    "loki-md-attn",
                    &rows::with_rows(match self.kv_type {
                        KvCacheType::F16 => concat!(
                            include_str!("shaders/md_attn.wgsl"),
                            include_str!("shaders/attn_values.wgsl")
                        ),
                        KvCacheType::Int8 => include_str!("shaders/md_attn_i8.wgsl"),
                        KvCacheType::F32 => unreachable!("GPU KV cache rejects f32"),
                    }),
                ),
                qk_norm: cache.pipeline("loki-md-qk-norm", include_str!("shaders/md_qk_norm.wgsl")),
                qkv: own
                    .iter()
                    .flat_map(|kinds| &kinds.qkv)
                    .map(|_| {
                        let source = match self.weight_format {
                            GpuWeightFormat::Auto => unreachable!("they have `products`"),
                            GpuWeightFormat::F16 => include_str!("shaders/md_qkv_batch_f16.wgsl"),
                            GpuWeightFormat::Q8_0 => include_str!("shaders/md_qkv_batch_q8.wgsl"),
                            GpuWeightFormat::F32 => include_str!("shaders/md_qkv_batch_f32.wgsl"),
                        };
                        qkv.pipeline("loki-md-qkv", source)
                    })
                    .collect(),
                // 256-thread multi-row gate+up+SwiGLU matching solo accumulation
                // order (the 128-thread prefill tile kernel is not bit-identical
                // to solo decode, which int8 KV quantization can amplify).
                gate_up: own
                    .iter()
                    .flat_map(|kinds| &kinds.gate_up)
                    .map(|_| {
                        let source = match self.weight_format {
                            GpuWeightFormat::Auto => unreachable!("they have `products`"),
                            GpuWeightFormat::F16 => include_str!("shaders/md_gate_up_f16.wgsl"),
                            GpuWeightFormat::Q8_0 => include_str!("shaders/md_gate_up_q8.wgsl"),
                            GpuWeightFormat::F32 => include_str!("shaders/md_gate_up_f32.wgsl"),
                        };
                        batch.pipeline("loki-md-gate-up", source)
                    })
                    .collect(),
            }
        });

        // Row-major activation arena: `[rows, dim]` per region.
        let most = self.slot_count.min(MD_MAX_ROWS);
        let mut total_floats: usize = 0;
        let mut alloc = |n: usize| -> Result<u32, String> {
            let off = total_floats;
            // Some kernels write vec4s.
            total_floats = total_floats
                .checked_add(n.next_multiple_of(4))
                .ok_or_else(|| "multi-slot scratch size overflow".to_string())?;
            if total_floats > u32::MAX as usize {
                return Err("multi-slot scratch exceeds 2^32 floats".to_string());
            }
            Ok(off as u32)
        };
        let mul = |a: usize, b: usize, what: &str| -> Result<usize, String> {
            a.checked_mul(b)
                .ok_or_else(|| format!("multi-slot scratch overflow ({what})"))
        };
        let scores_len = if pipelines.split_attn.is_some() {
            mul(most, self.row_part_floats(), "scores")?
        } else {
            mul(mul(most, n_head, "scores")?, capacity, "scores")?
        };
        let layout = MdLayout {
            x: alloc(mul(most, e, "x")?)?,
            norm: alloc(mul(most, e, "norm")?)?,
            q: alloc(mul(most, q_dim, "q")?)?,
            k: alloc(mul(most, kv_dim, "k")?)?,
            v: alloc(mul(most, v_dim, "v")?)?,
            attn: alloc(mul(most, o_dim, "attn")?)?,
            attn_out: alloc(mul(most, e, "attn_out")?)?,
            ffn_act: alloc(mul(most, ff, "ffn_act")?)?,
            ffn_out: alloc(mul(most, e, "ffn_out")?)?,
            scores: alloc(scores_len)?,
            logits: alloc(mul(most, self.logits_step(), "logits")?)?,
        };
        let act_bytes = (total_floats as u64)
            .checked_mul(4)
            .ok_or_else(|| "multi-slot scratch byte size overflow".to_string())?;
        if act_bytes > max_buffer || act_bytes > max_binding {
            return Err(format!(
                "multi-slot activation arena needs {} MiB, above GPU limits",
                act_bytes / (1024 * 1024)
            ));
        }
        let act = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-md-act"),
            size: act_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let kv = self.new_kv("loki-md-kv", self.slot_count)?;
        let meta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-md-meta"),
            size: (MD_META_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-md-state"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_size = (most as u64)
            .checked_mul(vocab as u64)
            .and_then(|x| x.checked_mul(4))
            .ok_or_else(|| "multi-slot staging size overflow".to_string())?;
        if staging_size > max_buffer {
            return Err("multi-slot logits staging exceeds GPU limit".to_string());
        }
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-md-staging"),
            size: staging_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let align = limits.min_uniform_buffer_offset_alignment as usize;
        debug_assert!(MD_PARAM_STRIDE >= align.max(64));
        let mut arena: Vec<u8> = Vec::new();

        let embed_gx = self.embed_grid();
        let embed_item = push_md_item(
            &mut arena,
            BatchBgKey::Embed,
            MdKind::Embed { gx: embed_gx },
            EmbedParams {
                n_embd: e as u32,
                out_off: layout.x,
                _p0: 0,
                _p1: 0,
                _p2: 0,
                _p3: 0,
                _p4: 0,
                _p5: 0,
            },
        );
        let pre_item = push_md_item(
            &mut arena,
            BatchBgKey::Dummy,
            MdKind::RmsNorm { gx_per_token: 1 },
            NormParams {
                n: e as u32,
                in_off: layout.x,
                out_off: layout.norm,
                weight_off: self.layer_aux[0].attn_norm,
                eps: cfg.rms_eps,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            },
        );

        let mut layer_ops: Vec<Vec<MdPlanItem>> = Vec::with_capacity(self.num_layers);
        for idx in 0..self.num_layers {
            let l = idx; // first_layer == 0
            let lp = |s: &str| format!("blk.{l}.{s}");
            let la = &self.layer_aux[idx];
            let mut items: Vec<MdPlanItem> = Vec::with_capacity(16);
            macro_rules! md_matvec {
                ($name:expr, $rows:expr, $cols:expr, $in_off:expr, $out_off:expr, $bias:expr) => {{
                    let rows: usize = $rows;
                    let cols: usize = $cols;
                    let key = lp($name);
                    let wi = *self
                        .weight_index
                        .get(&key)
                        .ok_or_else(|| format!("missing GPU weight '{key}'"))?;
                    let kernel = self.kinds.of_matrix(wi);
                    items.push(push_md_item(
                        &mut arena,
                        BatchBgKey::Weight(wi),
                        MdKind::Matvec { rows, kernel },
                        MatvecParams {
                            rows: rows as u32,
                            cols: cols as u32,
                            in_off: $in_off,
                            out_off: $out_off,
                            bias_off: $bias,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        },
                    ));
                }};
            }

            let wi_q = *self
                .weight_index
                .get(&lp("attn_q.weight"))
                .ok_or_else(|| format!("missing GPU weight '{}'", lp("attn_q.weight")))?;
            let wi_k = *self
                .weight_index
                .get(&lp("attn_k.weight"))
                .ok_or_else(|| format!("missing GPU weight '{}'", lp("attn_k.weight")))?;
            let wi_v = *self
                .weight_index
                .get(&lp("attn_v.weight"))
                .ok_or_else(|| format!("missing GPU weight '{}'", lp("attn_v.weight")))?;
            items.push(push_md_qkv_item(
                &mut arena,
                MdKind::Qkv {
                    rows: [q_dim, kv_dim, v_dim],
                    kernel: self.kinds.of_qkv([wi_q, wi_k, wi_v]),
                },
                QkvParams {
                    rows_q: q_dim as u32,
                    rows_k: kv_dim as u32,
                    rows_v: v_dim as u32,
                    cols: e as u32,
                    in_off: layout.norm,
                    q_out: layout.q,
                    k_out: layout.k,
                    v_out: layout.v,
                    q_bias: la.q_bias.unwrap_or(NO_BIAS),
                    k_bias: la.k_bias.unwrap_or(NO_BIAS),
                    v_bias: la.v_bias.unwrap_or(NO_BIAS),
                    _p0: 0,
                },
                [wi_q, wi_k, wi_v],
            ));
            match (la.q_norm, la.k_norm) {
                (Some(q_weight_off), Some(k_weight_off)) => {
                    items.push(push_md_item(
                        &mut arena,
                        BatchBgKey::Dummy,
                        MdKind::QkNorm {
                            gx_heads: (n_head + n_head_kv) as u32,
                        },
                        MdQkNormParams {
                            n: cfg.key_len as u32,
                            q_off: layout.q,
                            k_off: layout.k,
                            q_stride: q_dim as u32,
                            k_stride: kv_dim as u32,
                            q_weight_off,
                            k_weight_off,
                            q_heads: n_head as u32,
                            k_heads: n_head_kv as u32,
                            eps: cfg.rms_eps,
                            _p0: 0,
                            _p1: 0,
                        },
                    ));
                }
                (q_norm, k_norm) => {
                    if let Some(weight_off) = q_norm {
                        items.push(push_md_item(
                            &mut arena,
                            BatchBgKey::Dummy,
                            MdKind::RmsNorm {
                                gx_per_token: n_head as u32,
                            },
                            NormParams {
                                n: cfg.key_len as u32,
                                in_off: layout.q,
                                out_off: layout.q,
                                weight_off,
                                eps: cfg.rms_eps,
                                _p0: 0,
                                _p1: 0,
                                _p2: 0,
                            },
                        ));
                    }
                    if let Some(weight_off) = k_norm {
                        items.push(push_md_item(
                            &mut arena,
                            BatchBgKey::Dummy,
                            MdKind::RmsNorm {
                                gx_per_token: n_head_kv as u32,
                            },
                            NormParams {
                                n: cfg.key_len as u32,
                                in_off: layout.k,
                                out_off: layout.k,
                                weight_off,
                                eps: cfg.rms_eps,
                                _p0: 0,
                                _p1: 0,
                                _p2: 0,
                            },
                        ));
                    }
                }
            }
            let k_base_layer = Self::K_DATA_BASE;
            let v_base_layer = self.v_data_base();
            match self.kv_type {
                KvCacheType::F32 => {
                    return Err("f32 KV cache is not supported on the GPU backend".to_string())
                }
                KvCacheType::F16 => {
                    items.push(push_md_item(
                        &mut arena,
                        BatchBgKey::Dummy,
                        MdKind::RopeKv {
                            gx_heads: (n_head + n_head_kv) as u32,
                        },
                        MdRopeKvParams {
                            q_off: layout.q,
                            k_off: layout.k,
                            v_in: layout.v,
                            n_head: n_head as u32,
                            n_head_kv: n_head_kv as u32,
                            head_dim: cfg.key_len as u32,
                            value_len: cfg.value_len as u32,
                            rope_dim: cfg.rope_dim as u32,
                            freq_off: self.rope_freq_off,
                            attn_factor: self.rope_attn_factor,
                            q_stride: q_dim as u32,
                            k_stride: kv_dim as u32,
                            v_stride: v_dim as u32,
                            k_base_layer,
                            v_base_layer,
                            k_pairs: (kv_dim / 2) as u32,
                            v_pairs: (v_dim / 2) as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        },
                    ));
                    if pipelines.split_attn.is_some() {
                        let params = gpu_attention::AttendParams {
                            q: layout.q / 4,
                            out: layout.attn / 4,
                            keys: k_base_layer / 2,
                            values: v_base_layer / 2,
                            kv_heads: n_head_kv as u32,
                            kv_step: (kv_dim / 4) as u32,
                            scale: 1.0 / (cfg.key_len as f32).sqrt(),
                            parts: layout.scores / 4,
                            span: 0,
                            window: 0,
                            start: 0,
                            tokens: 0,
                        };
                        let part = MdKind::AttnPart {
                            kv_heads: n_head_kv as u32,
                        };
                        let join = MdKind::AttnJoin {
                            heads: n_head as u32,
                        };
                        items.push(push_md_item(&mut arena, BatchBgKey::Dummy, part, params));
                        items.push(push_md_item(&mut arena, BatchBgKey::Dummy, join, params));
                    } else {
                        items.push(push_md_item(
                            &mut arena,
                            BatchBgKey::Dummy,
                            MdKind::Attn {
                                gx_heads: n_head as u32,
                            },
                            MdAttnParams {
                                q_off: layout.q,
                                scores_off: layout.scores,
                                out_off: layout.attn,
                                key_dim: cfg.key_len as u32,
                                value_dim: cfg.value_len as u32,
                                group_size: cfg.gqa_group() as u32,
                                k_base_layer,
                                k_dim: (kv_dim / 2) as u32,
                                v_base_layer,
                                v_dim: (v_dim / 2) as u32,
                                score_stride: capacity as u32,
                                scale: 1.0 / (cfg.key_len as f32).sqrt(),
                                q_stride: q_dim as u32,
                                out_stride: o_dim as u32,
                                scores_row_stride: (n_head * capacity) as u32,
                                _p0: 0,
                                _p1: 0,
                                _p2: 0,
                                _p3: 0,
                                _p4: 0,
                            },
                        ));
                    }
                }
                KvCacheType::Int8 => {
                    items.push(push_md_item(
                        &mut arena,
                        BatchBgKey::Dummy,
                        MdKind::RopeKv {
                            gx_heads: (n_head + n_head_kv) as u32,
                        },
                        MdRopeKvI8Params {
                            q_off: layout.q,
                            k_off: layout.k,
                            v_in: layout.v,
                            n_head: n_head as u32,
                            n_head_kv: n_head_kv as u32,
                            head_dim: cfg.key_len as u32,
                            value_len: cfg.value_len as u32,
                            rope_dim: cfg.rope_dim as u32,
                            freq_off: self.rope_freq_off,
                            attn_factor: self.rope_attn_factor,
                            q_stride: q_dim as u32,
                            k_stride: kv_dim as u32,
                            v_stride: v_dim as u32,
                            k_base_layer,
                            v_base_layer,
                            k_scale_layer_base: self.k_scale_base(),
                            v_scale_layer_base: self.v_scale_base(),
                            k_words: (kv_dim / 4) as u32,
                            v_words: (v_dim / 4) as u32,
                            capacity: capacity as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                            _p3: 0,
                        },
                    ));
                    items.push(push_md_item(
                        &mut arena,
                        BatchBgKey::Dummy,
                        MdKind::Attn {
                            gx_heads: n_head as u32,
                        },
                        MdAttnI8Params {
                            q_off: layout.q,
                            scores_off: layout.scores,
                            out_off: layout.attn,
                            key_dim: cfg.key_len as u32,
                            value_dim: cfg.value_len as u32,
                            group_size: cfg.gqa_group() as u32,
                            k_base_layer,
                            k_dim: (kv_dim / 4) as u32,
                            v_base_layer,
                            v_dim: (v_dim / 4) as u32,
                            score_stride: capacity as u32,
                            scale: 1.0 / (cfg.key_len as f32).sqrt(),
                            k_scale_layer_base: self.k_scale_base(),
                            v_scale_layer_base: self.v_scale_base(),
                            q_stride: q_dim as u32,
                            out_stride: o_dim as u32,
                            scores_row_stride: (n_head * capacity) as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        },
                    ));
                }
            }
            md_matvec!(
                "attn_output.weight",
                e,
                o_dim,
                layout.attn,
                layout.attn_out,
                la.o_bias.unwrap_or(NO_BIAS)
            );
            items.push(push_md_item(
                &mut arena,
                BatchBgKey::Dummy,
                MdKind::ResNorm,
                ResNormParams {
                    n: e as u32,
                    x_off: layout.x,
                    delta_off: layout.attn_out,
                    norm_off: layout.norm,
                    weight_off: la.ffn_norm,
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                },
            ));
            let gate_i = *self
                .weight_index
                .get(&lp("ffn_gate.weight"))
                .ok_or_else(|| format!("missing GPU weight '{}'", lp("ffn_gate.weight")))?;
            let up_i = *self
                .weight_index
                .get(&lp("ffn_up.weight"))
                .ok_or_else(|| format!("missing GPU weight '{}'", lp("ffn_up.weight")))?;
            items.push(push_md_item(
                &mut arena,
                BatchBgKey::GateUp(gate_i, up_i),
                MdKind::GateUp {
                    rows: ff,
                    kernel: self.kinds.of_gate_up([gate_i, up_i]),
                },
                GateUpParams {
                    rows: ff as u32,
                    cols: e as u32,
                    in_off: layout.norm,
                    out_off: layout.ffn_act,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                },
            ));
            md_matvec!(
                "ffn_down.weight",
                e,
                ff,
                layout.ffn_act,
                layout.ffn_out,
                NO_BIAS
            );
            let next_norm = if idx + 1 < self.num_layers {
                self.layer_aux[idx + 1].attn_norm
            } else {
                self.output_norm
            };
            items.push(push_md_item(
                &mut arena,
                BatchBgKey::Dummy,
                MdKind::ResNorm,
                ResNormParams {
                    n: e as u32,
                    x_off: layout.x,
                    delta_off: layout.ffn_out,
                    norm_off: layout.norm,
                    weight_off: next_norm,
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                },
            ));
            layer_ops.push(items);
        }
        let head_item = push_md_item(
            &mut arena,
            BatchBgKey::Weight(self.output_idx),
            MdKind::Matvec {
                rows: vocab,
                kernel: self.kinds.of_matrix(self.output_idx),
            },
            MatvecParams {
                rows: vocab as u32,
                cols: e as u32,
                in_off: layout.norm,
                out_off: layout.logits,
                bias_off: NO_BIAS,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            },
        );
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-md-params"),
            contents: &arena,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let special_bg = |kv: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("loki-md-special"),
                layout: &md_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: act.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.aux.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params,
                            offset: 0,
                            size: NonZeroU64::new(MD_PARAM_STRIDE as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: kv.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: meta.as_entire_binding(),
                    },
                ],
            })
        };
        let special_bgs = kv.iter().map(special_bg).collect();

        let mut bg_map: HashMap<BatchBgKey, usize> = HashMap::new();
        let mut bind_groups: Vec<wgpu::BindGroup> = Vec::new();
        let make_bg = |key: BatchBgKey| -> wgpu::BindGroup {
            let (w1, w2): (&wgpu::Buffer, &wgpu::Buffer) = match key {
                BatchBgKey::Dummy | BatchBgKey::Kv(_) => (&self.dummy_weight, &self.dummy_weight),
                BatchBgKey::Embed => (&self.weights[self.embed_idx], &meta),
                BatchBgKey::Weight(i) => (&self.weights[i], &self.dummy_weight),
                BatchBgKey::GateUp(i, j) => (&self.weights[i], &self.weights[j]),
                BatchBgKey::Copy => (&self.dummy_weight, &self.dummy_weight),
                BatchBgKey::PagedKv => (&self.dummy_weight, &self.dummy_weight),
            };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("loki-md-op"),
                layout: &self._batch_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: act.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.aux.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params,
                            offset: 0,
                            size: NonZeroU64::new(MD_PARAM_STRIDE as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: state.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: w1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.dummy_kv.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: w2.as_entire_binding(),
                    },
                ],
            })
        };
        let mut qkv_specs: Vec<[usize; 3]> = Vec::new();
        let mut to_ops = |layer: usize, items: Vec<MdPlanItem>| -> Vec<MdOp> {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let bg = if let Some(weights) = item.qkv_weights {
                    let idx = qkv_specs.len();
                    qkv_specs.push(weights);
                    idx
                } else if item.kind.is_special() {
                    layer
                } else {
                    match bg_map.get(&item.key) {
                        Some(&idx) => idx,
                        None => {
                            let idx = bind_groups.len();
                            bind_groups.push(make_bg(item.key));
                            bg_map.insert(item.key, idx);
                            idx
                        }
                    }
                };
                out.push(MdOp {
                    kind: item.kind,
                    bg,
                    param_off: item.param_off,
                });
            }
            out
        };
        let op_embed = to_ops(0, vec![embed_item]).pop();
        let ops_pre = to_ops(0, vec![pre_item]);
        let mut layers = Vec::with_capacity(layer_ops.len());
        for (layer, items) in layer_ops.into_iter().enumerate() {
            layers.push(to_ops(layer, items));
        }
        let ops_head = to_ops(0, vec![head_item]);
        let qkv_bgs: Vec<wgpu::BindGroup> = qkv_specs
            .iter()
            .map(|&[wi_q, wi_k, wi_v]| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("loki-md-qkv"),
                    layout: &md_qkv_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: act.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.aux.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &params,
                                offset: 0,
                                size: NonZeroU64::new(MD_PARAM_STRIDE as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: state.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.weights[wi_q].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.weights[wi_k].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.weights[wi_v].as_entire_binding(),
                        },
                    ],
                })
            })
            .collect();
        Ok(MdResources {
            act,
            kv,
            meta,
            state,
            staging,
            _params: params,
            pipelines,
            special_bgs,
            bind_groups,
            qkv_bgs,
            op_embed,
            ops_pre,
            layers,
            ops_head,
            logits_off: layout.logits,
        })
    }

    /// Encode one multi-slot decode dispatch into a shared compute pass.
    /// wgpu inserts the required storage barriers between dispatches within
    /// the pass (`flush_states` before every dispatch), so opening a single
    /// pass for the whole step keeps ordering identical while avoiding
    /// per-pass encode overhead.
    fn encode_md_op<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        md: &'a MdResources,
        op: &MdOp,
        rows: usize,
        parts: u32,
    ) {
        let batch_pipes = &self.batch_pipelines;
        let products = md.pipelines.products.as_ref();
        let split = md.pipelines.split_attn.as_ref();
        let special = op.kind.is_special();
        let with_tiles = |pipeline: &'a Pipeline, n: usize| {
            let (gx, gy) = self.batch_grid(n);
            let pipeline: &wgpu::ComputePipeline = pipeline;
            (pipeline, gx, gy, div_ceil(rows, MD_TILE))
        };
        let (pipeline, gx, gy, gz): (&wgpu::ComputePipeline, _, _, _) = match op.kind {
            MdKind::Embed { gx } => (&batch_pipes.embed, gx, rows as u32, 1),
            MdKind::Matvec { rows: n, kernel } => match products {
                Some(products) => products.matvec(kernel, n, rows),
                None => with_tiles(&batch_pipes.matvec[kernel], n),
            },
            MdKind::Qkv { rows: n, kernel } => match products {
                Some(products) => products.qkv(kernel, n, rows),
                None => with_tiles(&md.pipelines.qkv[kernel], n.iter().sum()),
            },
            MdKind::GateUp { rows: n, kernel } => match products {
                Some(products) => products.gate_up(kernel, n, rows),
                None => with_tiles(&md.pipelines.gate_up[kernel], n),
            },
            MdKind::AttnPart { kv_heads } => {
                let [part, _] = split.expect("planned with these kernels");
                (part, kv_heads, parts, rows as u32)
            }
            MdKind::AttnJoin { heads } => {
                let [_, join] = split.expect("planned with these kernels");
                (join, heads, 1, rows as u32)
            }
            MdKind::RmsNorm { gx_per_token } => (
                &batch_pipes.rmsnorm,
                (rows as u32).saturating_mul(gx_per_token),
                1,
                1,
            ),
            MdKind::ResNorm => (&batch_pipes.resnorm, rows as u32, 1, 1),
            MdKind::RopeKv { gx_heads } => (&md.pipelines.rope_kv, gx_heads, rows as u32, 1),
            MdKind::Attn { gx_heads } => (&md.pipelines.attn, gx_heads, rows as u32, 1),
            MdKind::QkNorm { gx_heads } => (&md.pipelines.qk_norm, gx_heads, rows as u32, 1),
        };
        pass.set_pipeline(pipeline);
        let bg = match op.kind {
            MdKind::Qkv { .. } => &md.qkv_bgs[op.bg],
            _ if special => &md.special_bgs[op.bg],
            _ => &md.bind_groups[op.bg],
        };
        pass.set_bind_group(0, bg, &[op.param_off]);
        pass.dispatch_workgroups(gx.max(1), gy.max(1), gz.max(1));
    }

    /// Floats between the logits of two tokens that a kernel for several computes.
    fn logits_step(&self) -> usize {
        match self.weight_format {
            // `stored_matrix.wgsl` writes four rows at once.
            GpuWeightFormat::Auto => self.cfg.n_vocab.next_multiple_of(4),
            _ => self.cfg.n_vocab,
        }
    }

    /// Copy the logits of `rows` tokens from a buffer and the float in it where they
    /// begin, and leave out what is between them.
    fn copy_logits(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        (from, at): (&wgpu::Buffer, u32),
        to: &wgpu::Buffer,
        rows: usize,
    ) {
        let bytes = self.cfg.n_vocab as u64 * 4;
        let step = self.logits_step() as u64 * 4;
        for row in 0..rows as u64 {
            let source = u64::from(at) * 4 + row * step;
            encoder.copy_buffer_to_buffer(from, source, to, row * bytes, bytes);
        }
    }

    /// Read a row of logits for each of `wanted` from the multi-slot staging buffer,
    /// applying logit scale / softcap. Rows that are not wanted stay empty.
    fn read_md_logits(&self, md: &MdResources, wanted: &[bool]) -> Result<Vec<Vec<f32>>, String> {
        let rows = wanted.len();
        let n_vocab = self.cfg.n_vocab;
        let floats = rows
            .checked_mul(n_vocab)
            .ok_or_else(|| "multi-slot logits overflow".to_string())?;
        let bytes = (floats * 4) as u64;
        if bytes > md.staging.size() {
            return Err("multi-slot logits readback exceeds staging".to_string());
        }
        let (tx, rx) = mpsc::channel();
        md.staging
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = self.device.poll(wgpu::Maintain::Wait);
        let res = rx
            .recv()
            .map_err(|_| "GPU logits map callback dropped".to_string())?;
        res.map_err(|e| format!("GPU logits map failed: {e}"))?;
        let _unmap = ReadbackUnmap {
            buffer: &md.staging,
        };
        let data = md.staging.slice(..bytes).get_mapped_range();
        let all: &[f32] = bytemuck::cast_slice(&data[..bytes as usize]);
        // Megabytes for each row, so every one gets a thread.
        let read = |(row, &wanted): (&[f32], &bool)| {
            if !wanted {
                return Vec::new();
            }
            let mut out = row.to_vec();
            if let Some(s) = self.cfg.logit_scale {
                for l in out.iter_mut() {
                    *l *= s;
                }
            }
            if let Some(cap) = self.cfg.final_logit_softcap {
                for l in out.iter_mut() {
                    *l = cap * (*l / cap).tanh();
                }
            }
            out
        };
        Ok(all.par_chunks(n_vocab).zip(wanted).map(read).collect())
    }

    /// Execute one multi-slot batched decode step for `reqs` (2..=MD_MAX_ROWS
    /// independent slots). Returns per-row logits (empty for rows that did not
    /// request logits).
    fn execute_multi_batch(
        &self,
        reqs: &[(usize, PendingReq)],
    ) -> Result<Vec<Result<Vec<f32>, String>>, String> {
        let md = self
            .md
            .as_ref()
            .ok_or_else(|| "multi-slot decode state missing".to_string())?;
        let rows = reqs.len();
        if rows == 0 || rows > MD_MAX_ROWS.min(self.slot_count) {
            return Err(format!("invalid multi-slot batch size {rows}"));
        }
        let mut meta = [0u32; MD_META_WORDS];
        for (i, (slot, req)) in reqs.iter().enumerate() {
            if *slot >= self.slot_count {
                return Err(format!("slot {slot} out of range"));
            }
            if req.pos >= self.capacity {
                return Err(format!(
                    "position {} exceeds KV capacity {}",
                    req.pos, self.capacity
                ));
            }
            if req.token as usize >= self.cfg.n_vocab {
                return Err(format!("invalid token id {}", req.token));
            }
            meta[i] = req.token;
            meta[MD_MAX_ROWS + i] = req.pos as u32;
            let off = (*slot as u32)
                .checked_mul(self.kv_layer_words as u32)
                .ok_or_else(|| "slot KV offset overflow".to_string())?;
            meta[2 * MD_MAX_ROWS + i] = off;
        }
        let longest = reqs.iter().map(|(_, req)| req.pos + 1).max();
        let parts = rows::parts(longest.unwrap_or(1));
        self.queue
            .write_buffer(&md.meta, 0, bytemuck::cast_slice(&meta));
        let state = BatchState {
            start_pos: 0,
            tokens: rows as u32,
            kv_off: 0,
            _p1: 0,
        };
        self.queue
            .write_buffer(&md.state, 0, bytemuck::bytes_of(&state));
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("loki-md-decode"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("loki-md-decode-pass"),
                timestamp_writes: None,
            });
            if let Some(op) = &md.op_embed {
                self.encode_md_op(&mut pass, md, op, rows, parts);
            }
            for op in &md.ops_pre {
                self.encode_md_op(&mut pass, md, op, rows, parts);
            }
            for layer in &md.layers {
                for op in layer {
                    self.encode_md_op(&mut pass, md, op, rows, parts);
                }
            }
            for op in &md.ops_head {
                self.encode_md_op(&mut pass, md, op, rows, parts);
            }
        }
        self.copy_logits(&mut encoder, (&md.act, md.logits_off), &md.staging, rows);
        self.queue.submit(Some(encoder.finish()));
        let wanted: Vec<bool> = reqs.iter().map(|(_, req)| req.need_logits).collect();
        let logits = self.read_md_logits(md, &wanted)?;
        Ok(logits.into_iter().map(Ok).collect())
    }

    /// Decode step for a full-GPU runner when peer slots are recently active:
    /// coalesce queued slots into one multi-row step, falling back to the
    /// runner's own solo fused path when it is the only queued request.
    fn coordinated_forward(
        self: &Arc<Self>,
        runner: &mut GpuRunner,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        let Some(coord) = self.coord.as_ref() else {
            return runner.forward_solo(token, pos, need_logits);
        };
        let slot = runner.slot;
        if slot >= self.slot_count {
            return runner.forward_solo(token, pos, need_logits);
        }
        let req = PendingReq {
            token,
            pos,
            need_logits,
            seq: coord.next_seq(),
        };
        let res: Result<Vec<f32>, String> = {
            let solo = || -> Result<Vec<f32>, String> {
                runner
                    .forward_solo(token, pos, need_logits)
                    .map_err(|e| e.to_string())?;
                if need_logits {
                    Ok(runner.logits_cpu.clone())
                } else {
                    Ok(Vec::new())
                }
            };
            let multi =
                |reqs: &[(usize, PendingReq)]| -> Result<Vec<Result<Vec<f32>, String>>, String> {
                    self.execute_multi_batch(reqs)
                };
            coord.coordinate(slot, req, solo, multi)
        };
        match res {
            Ok(logits) => {
                if need_logits {
                    runner.logits_cpu = logits;
                }
                runner.pos = pos + 1;
                Ok(())
            }
            Err(msg) => Err(EngineError::Inference(msg)),
        }
    }

    /// Allocate a per-sequence KV cache and scratch buffers and build its bind groups.
    fn create_runner(self: &Arc<Self>, slot: usize) -> Result<GpuRunner, String> {
        let device = &self.device;
        let cfg = &self.cfg;
        let capacity = self.capacity;
        let act_layout = self.act_layout;
        let e = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let o_dim = cfg.o_dim();
        let ff = cfg.n_ff.max(cfg.n_ff_expert);
        let vocab = cfg.n_vocab;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let is_moe = cfg.is_moe();
        let int8_kv = self.kv_type == KvCacheType::Int8;
        let bgl = &self._bgl;
        let aux = &self.aux;
        let dummy_weight = &self.dummy_weight;
        let weight_buffers = &self.weights;
        let weight_index = &self.weight_index;
        let layer_aux = &self.layer_aux;
        let first_layer = self.first_layer;
        let num_layers = self.num_layers;
        let embed_idx = self.embed_idx;
        let output_idx = self.output_idx;
        let output_norm = self.output_norm;
        let rope_freq_off = self.rope_freq_off;
        let rope_attn_factor = self.rope_attn_factor;

        let act = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-act"),
            size: self.act_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Paged runners use the shared page-pool buffer; full-GPU runners with
        // multi-slot batching share the MD KV pool; hybrid / legacy runners
        // keep a per-runner buffer. COPY_SRC keeps legacy pools readable for
        // slot snapshot export.
        let (kv_own, kv_slot_off) = if self.paged.is_some() {
            (None, 0u32)
        } else if self.md.is_some() {
            let off = (slot as u32)
                .checked_mul(self.kv_layer_words as u32)
                .ok_or_else(|| "slot KV offset overflow".to_string())?;
            (None, off)
        } else {
            (Some(self.new_kv("loki-kv", 1)?), 0u32)
        };
        let pooled = kv_own.is_none();
        // Empty if the cache is in pages.
        let kv: &[wgpu::Buffer] = match (&kv_own, &self.md) {
            (Some(own), _) => own,
            (None, Some(md)) => &md.kv,
            (None, None) => &[],
        };
        let state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-state"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-staging"),
            size: self.staging_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut builder = Builder {
            device,
            bgl,
            act: &act,
            aux,
            state: &state_buf,
            kv: self
                .paged
                .as_ref()
                .map_or(&self.dummy_kv, |paged| &paged.pages),
            dummy: dummy_weight,
            page_table: self.paged.as_ref().map(|p| &p.table),
            params: Vec::new(),
        };
        let embed_step = if first_layer == 0 {
            let embed_gx = self.embed_grid();
            Some(builder.push(
                StepKind::Embed { gx: embed_gx },
                EmbedParams {
                    n_embd: e as u32,
                    out_off: act_layout.x,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                    _p4: 0,
                    _p5: 0,
                },
                &weight_buffers[embed_idx],
            ))
        } else {
            None
        };

        let kv_dim_u = kv_dim as u32;
        let v_dim_u = v_dim as u32;
        let scores_stride = capacity as u32;
        let attn_scale = 1.0 / (cfg.key_len as f32).sqrt();

        // Initial attention RMSNorm (layer 0) before entering the layer loop.
        let mut pre_steps = Vec::with_capacity(1);
        pre_steps.push(builder.push(
            StepKind::RmsNorm { gx: 1 },
            NormParams {
                n: e as u32,
                in_off: act_layout.x,
                out_off: act_layout.norm,
                weight_off: layer_aux[0].attn_norm,
                eps: cfg.rms_eps,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            },
            dummy_weight,
        ));

        let mut layer_steps: Vec<Vec<Step>> = Vec::with_capacity(num_layers);
        let mut post_steps: Vec<Step> = Vec::new();
        if is_moe {
            post_steps.reserve(num_layers);
        }
        for idx in 0..num_layers {
            let l = first_layer + idx;
            let lp = |s: &str| format!("blk.{l}.{s}.weight");
            let la = &layer_aux[idx];
            let mut steps: Vec<Step> = Vec::with_capacity(12);

            macro_rules! matvec {
                ($rows:expr, $cols:expr, $in_off:expr, $out_off:expr, $bias:expr, $name:expr) => {{
                    let rows: usize = $rows;
                    let (gx, gy) = self.single_grid(rows);
                    let weight = weight_index[&lp($name)];
                    let kernel = self.kinds.of_matrix(weight);
                    builder.push(
                        StepKind::Matvec { gx, gy, kernel },
                        MatvecParams {
                            rows: rows as u32,
                            cols: $cols as u32,
                            in_off: $in_off,
                            out_off: $out_off,
                            bias_off: $bias,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        },
                        &weight_buffers[weight],
                    )
                }};
            }

            // Fused Q/K/V projections from the already-normalized `norm` buffer.
            let qkv_rows = q_dim + kv_dim + v_dim;
            let (qkv_gx, qkv_gy) = self.single_grid(qkv_rows);
            let qkv = ["attn_q", "attn_k", "attn_v"].map(|name| weight_index[&lp(name)]);
            steps.push(builder.push3(
                StepKind::Qkv {
                    gx: qkv_gx,
                    gy: qkv_gy,
                    kernel: self.kinds.of_qkv(qkv),
                },
                QkvParams {
                    rows_q: q_dim as u32,
                    rows_k: kv_dim as u32,
                    rows_v: v_dim as u32,
                    cols: e as u32,
                    in_off: act_layout.norm,
                    q_out: act_layout.q,
                    k_out: act_layout.k,
                    v_out: act_layout.v,
                    q_bias: la.q_bias.unwrap_or(NO_BIAS),
                    k_bias: la.k_bias.unwrap_or(NO_BIAS),
                    v_bias: la.v_bias.unwrap_or(NO_BIAS),
                    _p0: 0,
                },
                &weight_buffers[qkv[0]],
                &weight_buffers[qkv[1]],
                &weight_buffers[qkv[2]],
            ));
            match (la.q_norm, la.k_norm) {
                (Some(q_weight_off), Some(k_weight_off)) => {
                    // Qwen3-style QK-norm: one dispatch over Q and K heads.
                    steps.push(builder.push(
                        StepKind::QkNorm {
                            gx: (n_head + n_head_kv) as u32,
                        },
                        QkNormParams {
                            n: cfg.key_len as u32,
                            q_off: act_layout.q,
                            k_off: act_layout.k,
                            q_weight_off,
                            k_weight_off,
                            q_heads: n_head as u32,
                            k_heads: n_head_kv as u32,
                            eps: cfg.rms_eps,
                        },
                        dummy_weight,
                    ));
                }
                (q_norm, k_norm) => {
                    // Partial QK-norm (only one of Q/K norm weights present):
                    // keep the per-projection norm steps.
                    if let Some(weight_off) = q_norm {
                        steps.push(builder.push(
                            StepKind::RmsNorm { gx: n_head as u32 },
                            NormParams {
                                n: cfg.key_len as u32,
                                in_off: act_layout.q,
                                out_off: act_layout.q,
                                weight_off,
                                eps: cfg.rms_eps,
                                _p0: 0,
                                _p1: 0,
                                _p2: 0,
                            },
                            dummy_weight,
                        ));
                    }
                    if let Some(weight_off) = k_norm {
                        steps.push(builder.push(
                            StepKind::RmsNorm {
                                gx: n_head_kv as u32,
                            },
                            NormParams {
                                n: cfg.key_len as u32,
                                in_off: act_layout.k,
                                out_off: act_layout.k,
                                weight_off,
                                eps: cfg.rms_eps,
                                _p0: 0,
                                _p1: 0,
                                _p2: 0,
                            },
                            dummy_weight,
                        ));
                    }
                }
            }
            if let Some(paged) = self.paged.as_ref() {
                let table_base = paged.table_base(slot as u32, idx as u32);
                let kv_layout = &paged.layout;
                steps.push(builder.push_paged_kv(
                    StepKind::RopeKv {
                        gx: (n_head + n_head_kv) as u32,
                    },
                    paged::PagedStoreParams {
                        q_off: act_layout.q,
                        k_off: act_layout.k,
                        n_head: n_head as u32,
                        n_head_kv: n_head_kv as u32,
                        head_dim: cfg.key_len as u32,
                        value_len: cfg.value_len as u32,
                        rope_dim: cfg.rope_dim as u32,
                        freq_off: rope_freq_off,
                        attn_factor: rope_attn_factor,
                        v_in: act_layout.v,
                        table_base,
                        k_words_tok: kv_layout.k_words_tok,
                        v_words_tok: kv_layout.v_words_tok,
                        page_words: kv_layout.page_words,
                        page_shift: kv_layout.page_shift,
                        _pad: 0,
                    },
                ));
                steps.push(builder.push_paged_kv(
                    StepKind::Attn { gx: n_head as u32 },
                    paged::PagedAttnParams {
                        q_off: act_layout.q,
                        scores_off: act_layout.scores,
                        out_off: act_layout.attn,
                        key_dim: cfg.key_len as u32,
                        value_dim: cfg.value_len as u32,
                        group_size: cfg.gqa_group() as u32,
                        score_stride: scores_stride,
                        scale: attn_scale,
                        token: 0,
                        table_base,
                        k_words_tok: kv_layout.k_words_tok,
                        v_words_tok: kv_layout.v_words_tok,
                        n_head_kv: n_head_kv as u32,
                        page_words: kv_layout.page_words,
                        page_shift: kv_layout.page_shift,
                        _pad: 0,
                    },
                ));
            } else {
                builder.kv = &kv[idx];
                let k_base = Self::K_DATA_BASE + kv_slot_off;
                let v_base = self.v_data_base() + kv_slot_off;
                // Fused RoPE + KV-cache store: one workgroup per head.
                if int8_kv {
                    steps.push(builder.push(
                        StepKind::RopeKv {
                            gx: (n_head + n_head_kv) as u32,
                        },
                        RopeKvI8Params {
                            q_off: act_layout.q,
                            k_off: act_layout.k,
                            n_head: n_head as u32,
                            n_head_kv: n_head_kv as u32,
                            head_dim: cfg.key_len as u32,
                            value_len: cfg.value_len as u32,
                            rope_dim: cfg.rope_dim as u32,
                            freq_off: rope_freq_off,
                            attn_factor: rope_attn_factor,
                            v_in: act_layout.v,
                            k_base,
                            v_base,
                            k_scale_base: self.k_scale_base() + kv_slot_off,
                            v_scale_base: self.v_scale_base() + kv_slot_off,
                            k_words: kv_dim_u / 4,
                            v_words: v_dim_u / 4,
                            capacity: capacity as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        },
                        dummy_weight,
                    ));
                    // Fused int8 attention: scores + softmax + weighted V per head.
                    steps.push(builder.push(
                        StepKind::Attn { gx: n_head as u32 },
                        AttnI8Params {
                            q_off: act_layout.q,
                            scores_off: act_layout.scores,
                            out_off: act_layout.attn,
                            key_dim: cfg.key_len as u32,
                            value_dim: cfg.value_len as u32,
                            group_size: cfg.gqa_group() as u32,
                            k_base,
                            k_dim: kv_dim_u / 4,
                            v_base,
                            v_dim: v_dim_u / 4,
                            score_stride: scores_stride,
                            scale: attn_scale,
                            k_scale_base: self.k_scale_base() + kv_slot_off,
                            v_scale_base: self.v_scale_base() + kv_slot_off,
                            _p0: 0,
                            _p1: 0,
                        },
                        dummy_weight,
                    ));
                } else {
                    steps.push(builder.push(
                        StepKind::RopeKv {
                            gx: (n_head + n_head_kv) as u32,
                        },
                        RopeKvParams {
                            q_off: act_layout.q,
                            k_off: act_layout.k,
                            n_head: n_head as u32,
                            n_head_kv: n_head_kv as u32,
                            head_dim: cfg.key_len as u32,
                            value_len: cfg.value_len as u32,
                            rope_dim: cfg.rope_dim as u32,
                            freq_off: rope_freq_off,
                            attn_factor: rope_attn_factor,
                            v_in: act_layout.v,
                            k_base,
                            v_base,
                            k_pairs: kv_dim_u / 2,
                            v_pairs: v_dim_u / 2,
                            _p0: 0,
                            _p1: 0,
                        },
                        dummy_weight,
                    ));
                    // Fused attention: scores + softmax + weighted V in one dispatch per head.
                    steps.push(builder.push(
                        StepKind::Attn { gx: n_head as u32 },
                        AttnParams {
                            q_off: act_layout.q,
                            scores_off: act_layout.scores,
                            out_off: act_layout.attn,
                            key_dim: cfg.key_len as u32,
                            value_dim: cfg.value_len as u32,
                            group_size: cfg.gqa_group() as u32,
                            k_base,
                            k_dim: kv_dim_u / 2,
                            v_base,
                            v_dim: v_dim_u / 2,
                            score_stride: scores_stride,
                            scale: attn_scale,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                            _p3: 0,
                        },
                        dummy_weight,
                    ));
                    if self.pipelines.split_attn.is_some() && k_base % 2 == 0 && v_base % 2 == 0 {
                        let params = gpu_attention::AttendParams {
                            q: act_layout.q / 4,
                            out: act_layout.attn / 4,
                            keys: k_base / 2,
                            values: v_base / 2,
                            kv_heads: n_head_kv as u32,
                            kv_step: kv_dim_u / 4,
                            scale: attn_scale,
                            parts: act_layout.scores / 4,
                            span: 0,
                            window: 0,
                            start: 0,
                            tokens: 0,
                        };
                        let part = StepKind::AttnPart {
                            kv_heads: n_head_kv as u32,
                        };
                        let join = StepKind::AttnJoin {
                            heads: n_head as u32,
                        };
                        steps.push(builder.push(part, params, dummy_weight));
                        steps.push(builder.push(join, params, dummy_weight));
                    }
                }
            }
            // Output projection.
            steps.push(matvec!(
                e,
                o_dim,
                act_layout.attn,
                act_layout.attn_out,
                la.o_bias.unwrap_or(NO_BIAS),
                "attn_output"
            ));
            // Residual add + next RMSNorm (FFN norm) fused.
            steps.push(builder.push(
                StepKind::ResNorm { gx: 1 },
                ResNormParams {
                    n: e as u32,
                    x_off: act_layout.x,
                    delta_off: act_layout.attn_out,
                    norm_off: act_layout.norm,
                    weight_off: la.ffn_norm,
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                },
                dummy_weight,
            ));
            if is_moe {
                // Router matvec writes `n_expert` logits into `act.router`;
                // the host reads them back, routes, then runs the expert FFN.
                let ne = cfg.n_expert;
                let (r_gx, r_gy) = self.single_grid(ne);
                let router = weight_index[&lp("ffn_gate_inp")];
                steps.push(builder.push(
                    StepKind::Matvec {
                        gx: r_gx,
                        gy: r_gy,
                        kernel: self.kinds.of_matrix(router),
                    },
                    MatvecParams {
                        rows: ne as u32,
                        cols: e as u32,
                        in_off: act_layout.norm,
                        out_off: act_layout.router,
                        bias_off: NO_BIAS,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    },
                    &weight_buffers[router],
                ));
                let next_norm = if idx + 1 < num_layers {
                    layer_aux[idx + 1].attn_norm
                } else {
                    output_norm
                };
                // Post-FFN residual add + next layer/attention or output norm,
                // encoded separately after the host-orchestrated expert FFN.
                post_steps.push(builder.push(
                    StepKind::ResNorm { gx: 1 },
                    ResNormParams {
                        n: e as u32,
                        x_off: act_layout.x,
                        delta_off: act_layout.ffn_out,
                        norm_off: act_layout.norm,
                        weight_off: next_norm,
                        eps: cfg.rms_eps,
                        _p0: 0,
                        _p1: 0,
                    },
                    dummy_weight,
                ));
            } else {
                // Fused gate + up projections and SwiGLU activation.
                let (gate_gx, gate_gy) = self.single_grid(ff);
                let gate_up = ["ffn_gate", "ffn_up"].map(|name| weight_index[&lp(name)]);
                steps.push(builder.push2(
                    StepKind::GateUp {
                        gx: gate_gx,
                        gy: gate_gy,
                        kernel: self.kinds.of_gate_up(gate_up),
                    },
                    GateUpParams {
                        rows: ff as u32,
                        cols: e as u32,
                        in_off: act_layout.norm,
                        out_off: act_layout.ffn_act,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                    },
                    &weight_buffers[gate_up[0]],
                    &weight_buffers[gate_up[1]],
                ));
                steps.push(matvec!(
                    e,
                    ff,
                    act_layout.ffn_act,
                    act_layout.ffn_out,
                    NO_BIAS,
                    "ffn_down"
                ));
                let next_norm = if idx + 1 < num_layers {
                    layer_aux[idx + 1].attn_norm
                } else {
                    output_norm
                };
                // Residual add + next layer attention norm (or final output norm).
                steps.push(builder.push(
                    StepKind::ResNorm { gx: 1 },
                    ResNormParams {
                        n: e as u32,
                        x_off: act_layout.x,
                        delta_off: act_layout.ffn_out,
                        norm_off: act_layout.norm,
                        weight_off: next_norm,
                        eps: cfg.rms_eps,
                        _p0: 0,
                        _p1: 0,
                    },
                    dummy_weight,
                ));
            }
            layer_steps.push(steps);
        }

        // Vocabulary projection from the final `norm` produced by the last layer.
        let mut out_steps = Vec::with_capacity(1);
        let (out_gx, out_gy) = self.single_grid(vocab);
        out_steps.push(builder.push(
            StepKind::Matvec {
                gx: out_gx,
                gy: out_gy,
                kernel: self.kinds.of_matrix(output_idx),
            },
            MatvecParams {
                rows: vocab as u32,
                cols: e as u32,
                in_off: act_layout.norm,
                out_off: act_layout.logits,
                bias_off: NO_BIAS,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            },
            &weight_buffers[output_idx],
        ));
        let params_keepalive = builder.params;
        let batch = if first_layer == 0 {
            Some(self.create_batch_runner(kv, &act, slot)?)
        } else {
            None
        };
        let moe = if is_moe {
            let moe_shared = self
                .moe
                .as_ref()
                .ok_or_else(|| "MoE GPU shared state missing".to_string())?;
            Some(MoeRunnerState::new(
                device,
                &self.queue,
                cfg,
                moe_shared,
                &act,
                &act_layout,
                batch.as_ref(),
            )?)
        } else {
            None
        };

        Ok(GpuRunner {
            prefetch_cmd: None,
            shared: Arc::clone(self),
            act,
            kv_own,
            slot,
            kv_slot_off,
            pos: 0,
            state_buf,
            staging,
            _params: params_keepalive,
            embed_step,
            pre_steps,
            layer_steps,
            post_steps,
            out_steps,
            batch,
            long_prompt: match pooled {
                true => Arc::clone(&self.long_prompt),
                false => SharedPrompt::default(),
            },
            moe,
            logits_cpu: Vec::new(),
        })
    }
}

impl InVram for GpuRunner {
    fn gpu(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.shared.device, &self.shared.queue)
    }

    /// Keys, values and, for int8, the scales of each head.
    fn rows(&self) -> Vec<Rows<'_>> {
        let shared = &self.shared;
        let cfg = &shared.cfg;
        let number = match shared.kv_type {
            KvCacheType::F16 => 2,
            KvCacheType::Int8 => 1,
            KvCacheType::F32 => 4,
        };
        let row = |buffer, word: usize, bytes: usize| Rows {
            at: (word as u64 + u64::from(self.kv_slot_off)) * 4,
            ..Rows::new(buffer, bytes as u64)
        };
        let mut rows = Vec::new();
        for buffer in self.kv_layers().unwrap_or_default() {
            let keys = GpuShared::K_DATA_BASE as usize;
            rows.push(row(buffer, keys, cfg.kv_dim() * number));
            let values = shared.v_data_base() as usize;
            rows.push(row(buffer, values, cfg.n_head_kv * cfg.value_len * number));
            if shared.kv_type == KvCacheType::Int8 {
                for scales in [shared.k_scale_base(), shared.v_scale_base()] {
                    let heads = 0..cfg.n_head_kv;
                    let head = |head| scales as usize + head * shared.capacity;
                    rows.extend(heads.map(|at| row(buffer, head(at), 4)));
                }
            }
        }
        rows
    }

    fn at(&self) -> usize {
        self.pos
    }

    fn go_on(&mut self, tokens: &[u32], _known: usize, _marks: Marks) {
        self.pos = tokens.len();
    }
}

impl GpuRunner {
    pub fn config(&self) -> &ModelConfig {
        &self.shared.cfg
    }

    pub fn adapter_label(&self) -> &str {
        &self.shared.adapter_label
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Rewind the KV position to reuse a cached prefix (`pos <= self.pos`).
    pub fn rewind(&mut self, pos: usize) {
        self.pos = pos.min(self.pos);
    }

    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// Index of the first transformer layer resident on the GPU. Layers
    /// `0..first_layer()` run on the CPU in hybrid mode; in full-GPU mode this
    /// is `0`.
    pub fn first_layer(&self) -> usize {
        self.shared.first_layer
    }

    /// Number of transformer layers resident on the GPU.
    pub fn num_layers(&self) -> usize {
        self.shared.num_layers
    }

    /// Whether this runner contains the embedding step (full GPU offload).
    pub fn has_embed_step(&self) -> bool {
        self.embed_step.is_some()
    }

    pub fn kv_bytes(&self) -> usize {
        self.shared.kv_bytes as usize
    }

    pub fn kv_type(&self) -> KvCacheType {
        self.shared.kv_type
    }

    /// The KV buffers of the layers, with those of other slots in them if there is a
    /// shared pool.
    fn kv_layers(&self) -> Result<&[wgpu::Buffer], EngineError> {
        match (&self.kv_own, &self.shared.md) {
            (Some(own), _) => Ok(own),
            (None, Some(md)) => Ok(&md.kv),
            (None, None) => Err(EngineError::Inference(
                "this sequence has no attention cache of its own on the GPU".to_string(),
            )),
        }
    }

    /// The cache is in pages that may be on the disk.
    pub(crate) fn is_paged(&self) -> bool {
        self.shared.paged.is_some()
    }

    /// Export cached KV rows `0..rows` for the GPU-resident layers in the
    /// canonical snapshot layout (see `slot_cache`): per layer `[K rows][V
    /// rows]`, plus `[K scales][V scales]` (head-major `[kv_head][pos]`) for
    /// int8 KV. K/V row bytes match the packed GPU layout on little-endian
    /// devices and the CPU f16/int8 storage order.
    pub(crate) fn snapshot_kv_prefix(&mut self, rows: usize) -> Result<Vec<u8>, EngineError> {
        if let Some(paged) = self.shared.paged.as_ref() {
            let slot = self.slot as u32;
            return paged.snapshot_rows(&self.shared.device, &self.shared.queue, slot, rows);
        }
        let shared = &self.shared;
        let cfg = &shared.cfg;
        let capacity = shared.capacity;
        let kv = self.kv_layers()?;
        let slot_off = u64::from(self.kv_slot_off);
        if rows > capacity {
            return Err(EngineError::InvalidSnapshot(format!(
                "KV snapshot token count {rows} exceeds GPU cache capacity {capacity}"
            )));
        }
        let layer_bytes = crate::slot_cache::layer_payload_bytes(cfg, rows, shared.kv_type)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        let total = layer_bytes
            .checked_mul(shared.num_layers)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        if total == 0 {
            return Ok(Vec::new());
        }
        if total as u64 > shared.device.limits().max_buffer_size {
            return Err(EngineError::InvalidSnapshot(format!(
                "GPU KV snapshot readback needs {} MiB, above the GPU buffer limit",
                total / (1024 * 1024)
            )));
        }
        let readback = shared.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-kv-snapshot-readback"),
            size: total as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let k_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let nh = cfg.n_head_kv;
        let (k_row_bytes, v_row_bytes) = match shared.kv_type {
            KvCacheType::F16 => (k_dim * 2, v_dim * 2),
            KvCacheType::Int8 => (k_dim, v_dim),
            KvCacheType::F32 => (k_dim * 4, v_dim * 4),
        };
        let k_bytes = rows * k_row_bytes;
        let v_bytes = rows * v_row_bytes;
        let mut encoder = shared
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("loki-kv-snapshot"),
            });
        for idx in 0..shared.num_layers {
            let kv_buf = &kv[idx];
            let dst_layer = idx * layer_bytes;
            let k_src = (u64::from(GpuShared::K_DATA_BASE) + slot_off) * 4;
            let v_src = (u64::from(shared.v_data_base()) + slot_off) * 4;
            encoder.copy_buffer_to_buffer(
                kv_buf,
                k_src,
                &readback,
                dst_layer as u64,
                k_bytes as u64,
            );
            encoder.copy_buffer_to_buffer(
                kv_buf,
                v_src,
                &readback,
                (dst_layer + k_bytes) as u64,
                v_bytes as u64,
            );
            if shared.kv_type == KvCacheType::Int8 {
                let head_bytes = rows * 4;
                let ks_dst = dst_layer + k_bytes + v_bytes;
                let vs_dst = ks_dst + nh * head_bytes;
                for h in 0..nh {
                    let src_k =
                        (u64::from(shared.k_scale_base()) + slot_off + (h * capacity) as u64) * 4;
                    let src_v =
                        (u64::from(shared.v_scale_base()) + slot_off + (h * capacity) as u64) * 4;
                    encoder.copy_buffer_to_buffer(
                        kv_buf,
                        src_k,
                        &readback,
                        (ks_dst + h * head_bytes) as u64,
                        head_bytes as u64,
                    );
                    encoder.copy_buffer_to_buffer(
                        kv_buf,
                        src_v,
                        &readback,
                        (vs_dst + h * head_bytes) as u64,
                        head_bytes as u64,
                    );
                }
            }
        }
        shared.queue.submit(Some(encoder.finish()));
        let (tx, rx) = mpsc::channel();
        readback
            .slice(..total as u64)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = shared.device.poll(wgpu::Maintain::Wait);
        let res = rx
            .recv()
            .map_err(|_| EngineError::Inference("GPU KV snapshot map callback dropped".into()))?;
        res.map_err(|e| EngineError::Inference(format!("GPU KV snapshot map failed: {e}")))?;
        let mut out = Vec::with_capacity(total);
        {
            let _unmap = ReadbackUnmap { buffer: &readback };
            let data = readback.slice(..total as u64).get_mapped_range();
            out.extend_from_slice(&data);
        }
        debug_assert_eq!(out.len(), total);
        Ok(out)
    }

    /// Restore canonical snapshot payload rows into the GPU KV cache and set
    /// the runner position. All validation happens before any upload.
    ///
    /// `restore_kv_prefix_checked` reports whether a failure invalidated the
    /// slot (paged container write failure): callers must then reset cached
    /// tokens; validation errors leave the slot untouched.
    #[cfg(test)]
    pub(crate) fn restore_kv_prefix(
        &mut self,
        rows: usize,
        payload: &[u8],
    ) -> Result<(), EngineError> {
        self.restore_kv_prefix_checked(rows, payload)
            .map_err(|f| f.error)
    }

    pub(crate) fn restore_kv_prefix_checked(
        &mut self,
        rows: usize,
        payload: &[u8],
    ) -> Result<(), RestoreKvFailure> {
        if let Some(paged) = self.shared.paged.as_ref() {
            let slot = self.slot as u32;
            return match paged.restore_rows(slot, rows, payload) {
                Ok(()) => {
                    self.pos = rows;
                    Ok(())
                }
                Err(failure) => {
                    if failure.slot_invalidated {
                        self.pos = 0;
                    }
                    Err(RestoreKvFailure {
                        error: failure.error,
                        slot_invalidated: failure.slot_invalidated,
                    })
                }
            };
        }
        self.restore_kv_prefix_single(rows, payload)
            .map_err(|error| RestoreKvFailure {
                error,
                slot_invalidated: false,
            })
    }

    fn restore_kv_prefix_single(&mut self, rows: usize, payload: &[u8]) -> Result<(), EngineError> {
        let shared = &self.shared;
        let cfg = &shared.cfg;
        let capacity = shared.capacity;
        let kv = self.kv_layers()?;
        let slot_off = u64::from(self.kv_slot_off);
        if rows > capacity {
            return Err(EngineError::InvalidSnapshot(format!(
                "KV snapshot token count {rows} exceeds target GPU cache capacity {capacity}"
            )));
        }
        cfg.validate_gpu_kv_dims(shared.kv_type)
            .map_err(EngineError::InvalidSnapshot)?;
        let layer_bytes = crate::slot_cache::layer_payload_bytes(cfg, rows, shared.kv_type)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        let expected = layer_bytes
            .checked_mul(shared.num_layers)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        if payload.len() != expected {
            return Err(EngineError::InvalidSnapshot(format!(
                "KV payload has {} bytes but GPU target layout expects {expected}",
                payload.len()
            )));
        }
        if rows == 0 {
            self.pos = 0;
            return Ok(());
        }
        let k_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let nh = cfg.n_head_kv;
        let (k_row_bytes, v_row_bytes) = match shared.kv_type {
            KvCacheType::F16 => (k_dim * 2, v_dim * 2),
            KvCacheType::Int8 => (k_dim, v_dim),
            KvCacheType::F32 => (k_dim * 4, v_dim * 4),
        };
        let k_bytes = rows * k_row_bytes;
        let v_bytes = rows * v_row_bytes;
        for idx in 0..shared.num_layers {
            let base = idx * layer_bytes;
            let kv_buf = &kv[idx];
            let k_dst = (u64::from(GpuShared::K_DATA_BASE) + slot_off) * 4;
            let v_dst = (u64::from(shared.v_data_base()) + slot_off) * 4;
            shared
                .queue
                .write_buffer(kv_buf, k_dst, &payload[base..base + k_bytes]);
            shared.queue.write_buffer(
                kv_buf,
                v_dst,
                &payload[base + k_bytes..base + k_bytes + v_bytes],
            );
            if shared.kv_type == KvCacheType::Int8 {
                let head_bytes = rows * 4;
                let ks_src = base + k_bytes + v_bytes;
                let vs_src = ks_src + nh * head_bytes;
                for h in 0..nh {
                    let k_scale_dst =
                        (u64::from(shared.k_scale_base()) + slot_off + (h * capacity) as u64) * 4;
                    let v_scale_dst =
                        (u64::from(shared.v_scale_base()) + slot_off + (h * capacity) as u64) * 4;
                    shared.queue.write_buffer(
                        kv_buf,
                        k_scale_dst,
                        &payload[ks_src + h * head_bytes..ks_src + (h + 1) * head_bytes],
                    );
                    shared.queue.write_buffer(
                        kv_buf,
                        v_scale_dst,
                        &payload[vs_src + h * head_bytes..vs_src + (h + 1) * head_bytes],
                    );
                }
            }
        }
        self.pos = rows;
        Ok(())
    }

    /// Shared dispatch resolver for single-pass (`dispatch_step`) and
    /// per-step (`encode_step`) encoders, including paged-KV pipeline choice.
    /// Parts of the attention for the token at `pos`, see [`gpu_attention::parts`].
    fn attention_parts(&self, pos: usize) -> u32 {
        match self.shared.pipelines.split_attn {
            Some(_) => gpu_attention::parts(pos + 1, gpu_attention::SPLITS),
            None => 1,
        }
    }

    /// `None` if the step does nothing for this number of parts of the attention.
    fn resolve_step_pipeline<'a>(
        shared: &'a GpuShared,
        step: &Step,
        parts: u32,
    ) -> Option<(&'a wgpu::ComputePipeline, u32, u32)> {
        let paged = shared.paged.as_ref();
        let split = shared.pipelines.split_attn.as_ref().filter(|_| parts > 1);
        Some(match step.kind {
            StepKind::AttnPart { kv_heads } => (&split?[0], kv_heads, parts),
            StepKind::AttnJoin { heads } => (&split?[1], heads, 1),
            StepKind::Attn { .. } if split.is_some() => return None,
            StepKind::Matvec { gx, gy, kernel } => (&shared.pipelines.matvec[kernel], gx, gy),
            StepKind::Qkv { gx, gy, kernel } => (&shared.pipelines.qkv[kernel], gx, gy),
            StepKind::RmsNorm { gx } => (&shared.pipelines.rmsnorm, gx, 1),
            StepKind::QkNorm { gx } => (&shared.pipelines.qk_norm, gx, 1),
            StepKind::Embed { gx } => (&shared.pipelines.embed, gx, 1),
            StepKind::RopeKv { gx } => (
                if step.paged_kv {
                    &paged
                        .expect("paged KV step without paged state")
                        .pipelines
                        .rope_kv
                } else {
                    &shared.pipelines.rope_kv
                },
                gx,
                1,
            ),
            StepKind::Attn { gx } => (
                if step.paged_kv {
                    &paged
                        .expect("paged KV step without paged state")
                        .pipelines
                        .attn
                } else {
                    &shared.pipelines.attn
                },
                gx,
                1,
            ),
            StepKind::GateUp { gx, gy, kernel } => (&shared.pipelines.gate_up[kernel], gx, gy),
            StepKind::ResNorm { gx } => (&shared.pipelines.residual_rmsnorm, gx, 1),
        })
    }

    fn dispatch_step<'a>(
        pass: &mut wgpu::ComputePass<'a>,
        shared: &'a GpuShared,
        step: &'a Step,
        parts: u32,
    ) {
        let Some((pipeline, gx, gy)) = Self::resolve_step_pipeline(shared, step, parts) else {
            return;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &step.bg, &[]);
        pass.dispatch_workgroups(gx.max(1), gy.max(1), 1);
    }

    fn encode_step(
        encoder: &mut wgpu::CommandEncoder,
        shared: &GpuShared,
        step: &Step,
        parts: u32,
    ) {
        let Some((pipeline, gx, gy)) = Self::resolve_step_pipeline(shared, step, parts) else {
            return;
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &step.bg, &[]);
        pass.dispatch_workgroups(gx.max(1), gy.max(1), 1);
    }

    fn read_logits(&mut self) -> Result<(), EngineError> {
        let bytes = (self.shared.cfg.n_vocab * 4) as u64;
        let (tx, rx) = mpsc::channel();
        self.staging
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = self.shared.device.poll(wgpu::Maintain::Wait);
        let res = rx
            .recv()
            .map_err(|_| EngineError::Inference("GPU logits map callback dropped".into()))?;
        res.map_err(|e| EngineError::Inference(format!("GPU logits map failed: {e}")))?;
        {
            let _unmap = ReadbackUnmap {
                buffer: &self.staging,
            };
            let slice = self.staging.slice(..bytes);
            let data = slice.get_mapped_range();
            let vals: &[f32] = bytemuck::cast_slice(&data[..bytes as usize]);
            self.logits_cpu.clear();
            self.logits_cpu.extend_from_slice(vals);
        }
        if let Some(s) = self.shared.cfg.logit_scale {
            for l in self.logits_cpu.iter_mut() {
                *l *= s;
            }
        }
        if let Some(cap) = self.shared.cfg.final_logit_softcap {
            for l in self.logits_cpu.iter_mut() {
                *l = cap * (*l / cap).tanh();
            }
        }
        Ok(())
    }

    /// Copy back `rows` contiguous vocabulary rows from staging and apply
    /// logit scaling/softcap to each row.
    fn read_logits_rows(&mut self, rows: usize) -> Result<Vec<f32>, EngineError> {
        let n_vocab = self.shared.cfg.n_vocab;
        let floats = rows
            .checked_mul(n_vocab)
            .ok_or_else(|| EngineError::Inference("GPU logits row count overflow".to_string()))?;
        let bytes = (floats * 4) as u64;
        if bytes > self.shared.staging_size {
            return Err(EngineError::Inference(format!(
                "GPU logits readback of {bytes} bytes exceeds staging buffer {}",
                self.shared.staging_size
            )));
        }
        let (tx, rx) = mpsc::channel();
        self.staging
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = self.shared.device.poll(wgpu::Maintain::Wait);
        let res = rx
            .recv()
            .map_err(|_| EngineError::Inference("GPU logits map callback dropped".into()))?;
        res.map_err(|e| EngineError::Inference(format!("GPU logits map failed: {e}")))?;
        let mut out: Vec<f32> = vec![0.0; floats];
        {
            let _unmap = ReadbackUnmap {
                buffer: &self.staging,
            };
            let slice = self.staging.slice(..bytes);
            let data = slice.get_mapped_range();
            let vals: &[f32] = bytemuck::cast_slice(&data[..bytes as usize]);
            out.copy_from_slice(vals);
        }
        if let Some(s) = self.shared.cfg.logit_scale {
            for l in out.iter_mut() {
                *l *= s;
            }
        }
        if let Some(cap) = self.shared.cfg.final_logit_softcap {
            for l in out.iter_mut() {
                *l = cap * (*l / cap).tanh();
            }
        }
        Ok(out)
    }

    /// Batched greedy-verification step for the full-GPU runner.
    ///
    /// Feeds `tokens` (`1..=VERIFY_MAX`) from `start_pos` in one batch chunk,
    /// reusing the batched embedding, transformer and vocabulary-head kernels,
    /// and returns row-major `[tokens.len(), n_vocab]` logits: row `i` is the
    /// distribution for the token following `tokens[i]`. On success the KV
    /// position advances by `tokens.len()`; callers rewind to keep the accepted
    /// prefix.
    pub fn verify_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if self.shared.paged.is_some() {
            return self.verify_tokens_paged(tokens, start_pos);
        }
        if self.shared.cfg.is_moe() {
            return self.verify_tokens_moe(tokens, start_pos);
        }
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {start_pos}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() > VERIFY_MAX {
            return Err(EngineError::Inference(format!(
                "GPU verification batch supports at most {VERIFY_MAX} tokens, got {}",
                tokens.len()
            )));
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("KV cache position overflow".to_string()))?;
        if end > shared.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: shared.capacity,
            });
        }
        let n_vocab = cfg.n_vocab;
        for &token in tokens {
            if token as usize >= n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let b = tokens.len();
        {
            let batch = self.batch.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no batched prefill state".to_string())
            })?;
            if batch.ops_head.is_empty() {
                return Err(EngineError::Inference(
                    "GPU runner has no batched output head".to_string(),
                ));
            }
            let state = BatchState {
                start_pos: start_pos as u32,
                tokens: b as u32,
                kv_off: self.kv_slot_off,
                _p1: 0,
            };
            shared
                .queue
                .write_buffer(&batch.state, 0, bytemuck::bytes_of(&state));
            let mut token_ids = [0u32; BATCH_MAX];
            token_ids[..b].copy_from_slice(tokens);
            shared
                .queue
                .write_buffer(&batch.tokens_buf, 0, bytemuck::cast_slice(&token_ids));
            let mut encoder =
                shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-verify-batch"),
                    });
            if let Some(op) = &batch.ops_embed {
                Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
            }
            for op in &batch.ops_pre {
                Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
            }
            for layer in &batch.layer_ops {
                for op in layer {
                    Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                }
            }
            for op in &batch.ops_head {
                Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
            }
            let logits = (&batch.act, batch.logits_off);
            shared.copy_logits(&mut encoder, logits, &self.staging, b);
            shared.queue.submit(Some(encoder.finish()));
        }
        let logits = self.read_logits_rows(b)?;
        self.pos = start_pos + b;
        Ok(logits)
    }

    fn verify_tokens_paged(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {start_pos}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() > VERIFY_MAX {
            return Err(EngineError::Inference(format!(
                "GPU verification batch supports at most {VERIFY_MAX} tokens, got {}",
                tokens.len()
            )));
        }
        let b = tokens.len();
        let end = start_pos
            .checked_add(b)
            .ok_or_else(|| EngineError::Inference("KV cache position overflow".to_string()))?;
        if end > shared.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: shared.capacity,
            });
        }
        let n_vocab = cfg.n_vocab;
        for &token in tokens {
            if token as usize >= n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let paged = shared
            .paged
            .as_ref()
            .ok_or_else(|| EngineError::Inference("paged KV state missing".to_string()))?;
        let slot = self.slot as u32;
        let last_pos = start_pos + b - 1;
        {
            let batch = self.batch.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no batched prefill state".to_string())
            })?;
            if batch.ops_head.is_empty() {
                return Err(EngineError::Inference(
                    "GPU runner has no batched output head".to_string(),
                ));
            }
            if batch.layer_ops.len() != paged.gpu_layers as usize {
                return Err(EngineError::Inference(
                    "paged KV GPU layer count does not match the batch plan".to_string(),
                ));
            }
            let state = BatchState {
                start_pos: start_pos as u32,
                tokens: b as u32,
                kv_off: 0,
                _p1: 0,
            };
            shared
                .queue
                .write_buffer(&batch.state, 0, bytemuck::bytes_of(&state));
            let mut token_ids = [0u32; BATCH_MAX];
            token_ids[..b].copy_from_slice(tokens);
            shared
                .queue
                .write_buffer(&batch.tokens_buf, 0, bytemuck::cast_slice(&token_ids));
            let encode_head = |encoder: &mut wgpu::CommandEncoder| {
                for op in &batch.ops_head {
                    Self::encode_batch_op(encoder, &shared, op, batch, b);
                }
                let logits = (&batch.act, batch.logits_off);
                shared.copy_logits(encoder, logits, &self.staging, b);
            };
            let mut lock = paged.lock();
            let resident = lock.resident_mode_fits(paged.gpu_layers, last_pos);
            if resident {
                for layer in 0..paged.gpu_layers {
                    lock.ensure_layer(&shared.device, &shared.queue, slot, layer, last_pos)?;
                }
                for layer in 0..paged.gpu_layers {
                    lock.mark_dirty_range(
                        &shared.device,
                        &shared.queue,
                        slot,
                        layer,
                        start_pos,
                        last_pos,
                    )?;
                }
                let mut encoder =
                    shared
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("loki-paged-verify"),
                        });
                if let Some(op) = &batch.ops_embed {
                    Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                }
                for op in &batch.ops_pre {
                    Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                }
                for layer in &batch.layer_ops {
                    for op in layer {
                        Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                    }
                }
                encode_head(&mut encoder);
                shared.queue.submit(Some(encoder.finish()));
            } else {
                let layer_count = batch.layer_ops.len();
                for (li, layer) in batch.layer_ops.iter().enumerate() {
                    let layer_u32 = li as u32;
                    lock.ensure_layer(&shared.device, &shared.queue, slot, layer_u32, last_pos)?;
                    lock.mark_dirty_range(
                        &shared.device,
                        &shared.queue,
                        slot,
                        layer_u32,
                        start_pos,
                        last_pos,
                    )?;
                    let mut encoder =
                        shared
                            .device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("loki-paged-verify-layer"),
                            });
                    if li == 0 {
                        if let Some(op) = &batch.ops_embed {
                            Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                        }
                        for op in &batch.ops_pre {
                            Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                        }
                    }
                    for op in layer {
                        Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                    }
                    if li + 1 == layer_count {
                        encode_head(&mut encoder);
                    }
                    shared.queue.submit(Some(encoder.finish()));
                    lock.note_streamed_submit();
                }
            }
        }
        let logits = self.read_logits_rows(b)?;
        self.pos = start_pos + b;
        Ok(logits)
    }

    fn validate_pos(&self, pos: usize) -> Result<(), EngineError> {
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {pos}",
                self.pos
            )));
        }
        if pos >= self.shared.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.shared.capacity,
            });
        }
        Ok(())
    }

    fn encode_layers(&self, encoder: &mut wgpu::CommandEncoder, pos: usize, need_logits: bool) {
        let parts = self.attention_parts(pos);
        for step in &self.pre_steps {
            Self::encode_step(encoder, &self.shared, step, parts);
        }
        for steps in &self.layer_steps {
            for step in steps {
                Self::encode_step(encoder, &self.shared, step, parts);
            }
        }
        if need_logits {
            for step in &self.out_steps {
                Self::encode_step(encoder, &self.shared, step, parts);
            }
            let bytes = (self.shared.cfg.n_vocab * 4) as u64;
            encoder.copy_buffer_to_buffer(
                &self.act,
                self.shared.act_layout.logits as u64 * 4,
                &self.staging,
                0,
                bytes,
            );
        }
    }

    fn write_state(&self, pos: usize, token: u32) {
        let state = ForwardState {
            pos: pos as u32,
            token,
            _p0: 0,
            _p1: 0,
        };
        self.shared
            .queue
            .write_buffer(&self.state_buf, 0, bytemuck::bytes_of(&state));
    }

    /// Decode one token for a full-GPU runner. A lone active slot runs its
    /// existing solo fused path immediately (no coalescing delay); full-GPU
    /// runners with recently active peers enter the multi-slot coordinator so
    /// concurrently decoding slots share one batched weight-reuse step.
    fn forward(&mut self, token: u32, pos: usize, need_logits: bool) -> Result<(), EngineError> {
        let cfg = &self.shared.cfg;
        if token as usize >= cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        self.validate_pos(pos)?;
        if self.embed_step.is_none() {
            return Err(EngineError::Inference(
                "GPU runner has no embedding step; use forward_from_hidden".to_string(),
            ));
        }
        if self.shared.cfg.is_moe() {
            return self.forward_moe_core(token, pos, need_logits, None);
        }
        let shared = Arc::clone(&self.shared);
        if shared.paged.is_some() {
            return self.forward_paged(token, pos, need_logits);
        }
        if let Some(coord) = shared.coord.as_ref() {
            if !coord.has_recent_peer(self.slot) {
                let _guard = SoloGuard::new(coord, self.slot);
                return self.forward_solo(token, pos, need_logits);
            }
            return shared.coordinated_forward(self, token, pos, need_logits);
        }
        self.forward_solo(token, pos, need_logits)
    }

    /// Paged decode step: resident mode makes all layers' pages resident and
    /// submits one encoder; streamed mode ensures/marks/encodes/submits one
    /// layer at a time for contexts larger than the page pool.
    fn forward_paged(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        let n_vocab = self.shared.cfg.n_vocab;
        if token as usize >= n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        self.validate_pos(pos)?;
        if self.embed_step.is_none() {
            return Err(EngineError::Inference(
                "GPU runner has no embedding step; use forward_from_hidden".to_string(),
            ));
        }
        self.paged_forward_core(pos, need_logits, Some(token), None)
    }

    fn forward_from_hidden_paged(
        &mut self,
        hidden: &[f32],
        pos: usize,
        need_logits: bool,
    ) -> Result<Option<&[f32]>, EngineError> {
        let n_embd = self.shared.cfg.n_embd;
        if hidden.len() != n_embd {
            return Err(EngineError::Inference(format!(
                "hidden state length {} does not match embedding width {n_embd}",
                hidden.len()
            )));
        }
        self.validate_pos(pos)?;
        self.paged_forward_core(pos, need_logits, None, Some(hidden))?;
        if need_logits {
            Ok(Some(&self.logits_cpu))
        } else {
            Ok(None)
        }
    }

    fn paged_forward_core(
        &mut self,
        pos: usize,
        need_logits: bool,
        token: Option<u32>,
        hidden: Option<&[f32]>,
    ) -> Result<(), EngineError> {
        // The kernels for parts do not know pages.
        let parts = 1;
        let shared = Arc::clone(&self.shared);
        let paged = shared
            .paged
            .as_ref()
            .ok_or_else(|| EngineError::Inference("paged KV state missing".to_string()))?;
        let slot = self.slot as u32;
        match token {
            Some(token) => self.write_state(pos, token),
            None => self.write_state(pos, 0),
        }
        if let Some(hidden) = hidden {
            shared.queue.write_buffer(
                &self.act,
                shared.act_layout.x as u64 * 4,
                bytemuck::cast_slice(hidden),
            );
        }
        {
            let mut lock = paged.lock();
            if self.layer_steps.len() != paged.gpu_layers as usize {
                return Err(EngineError::Inference(
                    "paged KV GPU layer count does not match the runner".to_string(),
                ));
            }
            let resident = lock.resident_mode_fits(paged.gpu_layers, pos);
            if resident {
                for layer in 0..paged.gpu_layers {
                    lock.ensure_layer(&shared.device, &shared.queue, slot, layer, pos)?;
                }
                for layer in 0..paged.gpu_layers {
                    lock.mark_dirty_range(&shared.device, &shared.queue, slot, layer, pos, pos)?;
                }
                let mut encoder =
                    shared
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("loki-paged-forward"),
                        });
                if let Some(embed) = &self.embed_step {
                    Self::encode_step(&mut encoder, &shared, embed, parts);
                }
                for step in &self.pre_steps {
                    Self::encode_step(&mut encoder, &shared, step, parts);
                }
                for steps in &self.layer_steps {
                    for step in steps {
                        Self::encode_step(&mut encoder, &shared, step, parts);
                    }
                }
                if need_logits {
                    for step in &self.out_steps {
                        Self::encode_step(&mut encoder, &shared, step, parts);
                    }
                    let bytes = (shared.cfg.n_vocab * 4) as u64;
                    encoder.copy_buffer_to_buffer(
                        &self.act,
                        shared.act_layout.logits as u64 * 4,
                        &self.staging,
                        0,
                        bytes,
                    );
                }
                shared.queue.submit(Some(encoder.finish()));
            } else {
                let layer_count = self.layer_steps.len();
                for (li, steps) in self.layer_steps.iter().enumerate() {
                    let layer = li as u32;
                    lock.ensure_layer(&shared.device, &shared.queue, slot, layer, pos)?;
                    lock.mark_dirty_range(&shared.device, &shared.queue, slot, layer, pos, pos)?;
                    let mut encoder =
                        shared
                            .device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("loki-paged-forward-layer"),
                            });
                    if li == 0 {
                        if let Some(embed) = &self.embed_step {
                            Self::encode_step(&mut encoder, &shared, embed, parts);
                        }
                        for step in &self.pre_steps {
                            Self::encode_step(&mut encoder, &shared, step, parts);
                        }
                    }
                    for step in steps {
                        Self::encode_step(&mut encoder, &shared, step, parts);
                    }
                    if li + 1 == layer_count && need_logits {
                        for step in &self.out_steps {
                            Self::encode_step(&mut encoder, &shared, step, parts);
                        }
                        let bytes = (shared.cfg.n_vocab * 4) as u64;
                        encoder.copy_buffer_to_buffer(
                            &self.act,
                            shared.act_layout.logits as u64 * 4,
                            &self.staging,
                            0,
                            bytes,
                        );
                    }
                    shared.queue.submit(Some(encoder.finish()));
                    lock.note_streamed_submit();
                }
            }
        }
        self.pos = pos + 1;
        if need_logits {
            if let Err(e) = self.read_logits() {
                self.pos = pos;
                return Err(e);
            }
        }
        Ok(())
    }

    /// Existing single-runner fused decode step (own activation buffer, KV in
    /// this runner's shared-pool slot or own buffer).
    fn forward_solo(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        let cfg = &self.shared.cfg;
        if token as usize >= cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        self.validate_pos(pos)?;
        if self.embed_step.is_none() {
            return Err(EngineError::Inference(
                "GPU runner has no embedding step; use forward_from_hidden".to_string(),
            ));
        }
        self.write_state(pos, token);
        let parts = self.attention_parts(pos);
        let cb = if need_logits {
            match self.prefetch_cmd.take() {
                Some((prepared, cb)) if prepared == parts => cb,
                _ => self.encode_decode_cb(parts, true),
            }
        } else {
            // Keep any prefetched logits command buffer for the next decode call.
            self.encode_decode_cb(parts, false)
        };
        self.shared.queue.submit(Some(cb));
        if need_logits {
            // Encode the next step's command buffer while the GPU executes the
            // current one. The command buffer only binds buffers and static
            // params; the per-token position/token uniform is written by
            // `write_state` immediately before the next submit, so one
            // pre-encoded buffer can run any decode position with as many parts of
            // the attention. It stays valid
            // across prefill/verify/reset because those only change buffer
            // contents (KV/state), not bind groups or static params.
            let parts = self.attention_parts(pos + 1);
            self.prefetch_cmd = Some((parts, self.encode_decode_cb(parts, true)));
        }
        self.pos = pos + 1;
        if need_logits {
            if let Err(e) = self.read_logits() {
                // The KV row at `pos` will be overwritten by the next call;
                // roll the position back so CPU/GPU caches stay in lockstep.
                self.pos = pos;
                return Err(e);
            }
        }
        Ok(())
    }

    /// Encode one single-token decode step (embedding -> layers -> optional
    /// vocabulary head + logits copy) as one compute pass. One pass avoids
    /// per-step pass setup/validation overhead (~3x cheaper host encoding).
    /// Correctness relies on wgpu-core's per-dispatch bind-group tracker
    /// emitting storage barriers between dependent dispatches (verified on the
    /// pinned wgpu-core 0.21.1: `flush_states`/`drain_barriers` before every
    /// dispatch); this is not a WGSL/WebGPU language guarantee, so re-verify
    /// on wgpu upgrades or other backends. Paged KV keeps the per-step
    /// `encode_step` path.
    fn encode_decode_cb(&self, parts: u32, need_logits: bool) -> wgpu::CommandBuffer {
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-forward"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("loki-forward-all"),
                timestamp_writes: None,
            });
            if let Some(embed) = &self.embed_step {
                Self::dispatch_step(&mut pass, &self.shared, embed, parts);
            }
            for step in &self.pre_steps {
                Self::dispatch_step(&mut pass, &self.shared, step, parts);
            }
            for steps in &self.layer_steps {
                for step in steps {
                    Self::dispatch_step(&mut pass, &self.shared, step, parts);
                }
            }
            if need_logits {
                for step in &self.out_steps {
                    Self::dispatch_step(&mut pass, &self.shared, step, parts);
                }
            }
        }
        if need_logits {
            let bytes = (self.shared.cfg.n_vocab * 4) as u64;
            encoder.copy_buffer_to_buffer(
                &self.act,
                self.shared.act_layout.logits as u64 * 4,
                &self.staging,
                0,
                bytes,
            );
        }
        encoder.finish()
    }

    /// Run one token at `pos`, returning logits for the next token.
    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        self.forward(token, pos, true)?;
        Ok(&self.logits_cpu)
    }

    /// Prefill helper: update KV state without computing/copying logits.
    pub fn forward_token_no_logits(&mut self, token: u32, pos: usize) -> Result<(), EngineError> {
        self.forward(token, pos, false)
    }

    fn encode_batch_op(
        encoder: &mut wgpu::CommandEncoder,
        shared: &GpuShared,
        op: &BatchOp,
        batch: &BatchRunner,
        tokens: usize,
    ) {
        let paged = shared.paged.as_ref();
        let pipes = &shared.batch_pipelines;
        let (pipeline, gx, gy, gz): (&wgpu::ComputePipeline, _, _, _) = match op.kind {
            BatchStepKind::Kv { gx } if op.paged_kv => (
                &paged
                    .expect("paged KV batch op without paged state")
                    .pipelines
                    .kv_batch,
                gx,
                tokens as u32,
                1,
            ),
            BatchStepKind::Attn { gx, token } if op.paged_kv => {
                if token >= tokens {
                    return;
                }
                (
                    &paged
                        .expect("paged KV batch op without paged state")
                        .pipelines
                        .attn_batch,
                    gx,
                    1,
                    1,
                )
            }
            BatchStepKind::Embed { gx } => (&pipes.embed, gx, tokens as u32, 1),
            BatchStepKind::Matvec { gx, gy, kernel } => {
                (&pipes.matvec[kernel], gx, gy, div_ceil(tokens, BATCH_TILE))
            }
            BatchStepKind::GateUp { gx, gy, kernel } => {
                (&pipes.gate_up[kernel], gx, gy, div_ceil(tokens, BATCH_TILE))
            }
            BatchStepKind::RmsNorm { gx_per_token } => (
                &pipes.rmsnorm,
                (tokens as u32).saturating_mul(gx_per_token),
                1,
                1,
            ),
            BatchStepKind::ResNorm => (&pipes.resnorm, tokens as u32, 1, 1),
            BatchStepKind::Rope { gx } => (&pipes.rope, gx, tokens as u32, 1),
            BatchStepKind::Kv { gx } => (&pipes.kv, gx, tokens as u32, 1),
            BatchStepKind::Attn { gx, token } => {
                if token >= tokens {
                    return;
                }
                (&pipes.attn, gx, 1, 1)
            }
            BatchStepKind::CopyLast { gx } => (&pipes.copy_last, gx, 1, 1),
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &batch.bind_groups[op.bg], &[op.param_off]);
        pass.dispatch_workgroups(gx.max(1), gy.max(1), gz.max(1));
    }

    fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        if self.shared.cfg.is_moe() {
            return self.prefill_chunk_moe(tokens, start_pos, need_logits);
        }
        if self.shared.paged.is_some() {
            return self.prefill_chunk_paged(tokens, start_pos, need_logits);
        }
        let b = tokens.len();
        debug_assert!(b > 0 && b <= BATCH_MAX);
        {
            let batch = self.batch.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no batched prefill state".to_string())
            })?;
            let state = BatchState {
                start_pos: start_pos as u32,
                tokens: b as u32,
                kv_off: self.kv_slot_off,
                _p1: 0,
            };
            self.shared
                .queue
                .write_buffer(&batch.state, 0, bytemuck::bytes_of(&state));
            let mut token_ids = [0u32; BATCH_MAX];
            token_ids[..b].copy_from_slice(tokens);
            self.shared
                .queue
                .write_buffer(&batch.tokens_buf, 0, bytemuck::cast_slice(&token_ids));
            let mut encoder =
                self.shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-prefill-batch"),
                    });
            if let Some(op) = &batch.ops_embed {
                Self::encode_batch_op(&mut encoder, &self.shared, op, batch, b);
            }
            for op in &batch.ops_pre {
                Self::encode_batch_op(&mut encoder, &self.shared, op, batch, b);
            }
            for layer in &batch.layer_ops {
                for op in layer {
                    Self::encode_batch_op(&mut encoder, &self.shared, op, batch, b);
                }
            }
            if need_logits {
                for op in &batch.ops_copy {
                    Self::encode_batch_op(&mut encoder, &self.shared, op, batch, b);
                }
                for step in &self.out_steps {
                    Self::encode_step(&mut encoder, &self.shared, step, 1);
                }
                encoder.copy_buffer_to_buffer(
                    &self.act,
                    self.shared.act_layout.logits as u64 * 4,
                    &self.staging,
                    0,
                    (self.shared.cfg.n_vocab * 4) as u64,
                );
            }
            self.shared.queue.submit(Some(encoder.finish()));
        }
        self.pos = start_pos + b;
        if need_logits {
            self.read_logits()?;
        }
        Ok(())
    }

    fn prefill_chunk_paged(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        let b = tokens.len();
        if b == 0 || b > BATCH_MAX {
            return Err(EngineError::Inference(format!(
                "invalid paged prefill chunk length {b}"
            )));
        }
        let shared = Arc::clone(&self.shared);
        let last_pos = start_pos
            .checked_add(b - 1)
            .ok_or_else(|| EngineError::Inference("KV cache position overflow".to_string()))?;
        if last_pos >= shared.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: start_pos + b,
                capacity: shared.capacity,
            });
        }
        let paged = shared
            .paged
            .as_ref()
            .ok_or_else(|| EngineError::Inference("paged KV state missing".to_string()))?;
        let slot = self.slot as u32;
        {
            let batch = self.batch.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no batched prefill state".to_string())
            })?;
            if batch.layer_ops.len() != paged.gpu_layers as usize {
                return Err(EngineError::Inference(
                    "paged KV GPU layer count does not match the batch plan".to_string(),
                ));
            }
            let state = BatchState {
                start_pos: start_pos as u32,
                tokens: b as u32,
                kv_off: 0,
                _p1: 0,
            };
            shared
                .queue
                .write_buffer(&batch.state, 0, bytemuck::bytes_of(&state));
            let mut token_ids = [0u32; BATCH_MAX];
            token_ids[..b].copy_from_slice(tokens);
            shared
                .queue
                .write_buffer(&batch.tokens_buf, 0, bytemuck::cast_slice(&token_ids));
            let encode_tail = |encoder: &mut wgpu::CommandEncoder| {
                for op in &batch.ops_copy {
                    Self::encode_batch_op(encoder, &shared, op, batch, b);
                }
                for step in &self.out_steps {
                    Self::encode_step(encoder, &shared, step, 1);
                }
                encoder.copy_buffer_to_buffer(
                    &self.act,
                    shared.act_layout.logits as u64 * 4,
                    &self.staging,
                    0,
                    (shared.cfg.n_vocab * 4) as u64,
                );
            };
            let mut lock = paged.lock();
            let resident = lock.resident_mode_fits(paged.gpu_layers, last_pos);
            let layer_count = batch.layer_ops.len();
            if resident {
                for layer in 0..paged.gpu_layers {
                    lock.ensure_layer(&shared.device, &shared.queue, slot, layer, last_pos)?;
                }
                for layer in 0..paged.gpu_layers {
                    lock.mark_dirty_range(
                        &shared.device,
                        &shared.queue,
                        slot,
                        layer,
                        start_pos,
                        last_pos,
                    )?;
                }
                let mut encoder =
                    shared
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("loki-paged-prefill"),
                        });
                if let Some(op) = &batch.ops_embed {
                    Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                }
                for op in &batch.ops_pre {
                    Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                }
                for layer in &batch.layer_ops {
                    for op in layer {
                        Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                    }
                }
                if need_logits {
                    encode_tail(&mut encoder);
                }
                shared.queue.submit(Some(encoder.finish()));
            } else {
                for (li, layer) in batch.layer_ops.iter().enumerate() {
                    let layer_u32 = li as u32;
                    lock.ensure_layer(&shared.device, &shared.queue, slot, layer_u32, last_pos)?;
                    lock.mark_dirty_range(
                        &shared.device,
                        &shared.queue,
                        slot,
                        layer_u32,
                        start_pos,
                        last_pos,
                    )?;
                    let mut encoder =
                        shared
                            .device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("loki-paged-prefill-layer"),
                            });
                    if li == 0 {
                        if let Some(op) = &batch.ops_embed {
                            Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                        }
                        for op in &batch.ops_pre {
                            Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                        }
                    }
                    for op in layer {
                        Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                    }
                    if li + 1 == layer_count && need_logits {
                        encode_tail(&mut encoder);
                    }
                    shared.queue.submit(Some(encoder.finish()));
                    lock.note_streamed_submit();
                }
            }
        }
        self.pos = start_pos + b;
        if need_logits {
            self.read_logits()?;
        }
        Ok(())
    }

    /// Prompt tokens that [`Self::prefill_tokens`] takes at once, at best.
    pub(crate) fn prompt_chunk(&self) -> usize {
        self.shared.long_prompt_tokens().unwrap_or(BATCH_MAX)
    }

    /// Run the first tokens of `input` through the kernels for long prompts, and return how
    /// many: `None` if there are too few, or the kernels cannot be used.
    fn prefill_long(
        &mut self,
        input: prompt::Input,
        pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<usize>, EngineError> {
        let tokens = input.tokens(self.shared.cfg.n_embd);
        if tokens < prompt::WORTH_TOKENS {
            return Ok(None);
        }
        let shared = Arc::clone(&self.shared);
        let Some((fewest, most)) = shared.long_prompt_range() else {
            return Ok(None);
        };
        let kv: &[wgpu::Buffer] = match (&self.kv_own, &shared.md) {
            (Some(own), _) => own,
            (None, Some(md)) => &md.kv,
            (None, None) => return Ok(None),
        };
        let new = |tokens| shared.long_prompt(kv, tokens);
        let long_prompt = Arc::clone(&self.long_prompt);
        let mut long_prompt = long_prompt.lock().unwrap_or_else(|e| e.into_inner());
        let Some(long) = long_prompt.get(fewest, most, new) else {
            return Ok(None);
        };
        let finish = |encoder: &mut wgpu::CommandEncoder, (last, at): (&wgpu::Buffer, u64)| {
            let to = u64::from(shared.act_layout.norm) * 4;
            let bytes = (shared.cfg.n_embd * 4) as u64;
            encoder.copy_buffer_to_buffer(last, at, &self.act, to, bytes);
            for step in &self.out_steps {
                Self::encode_step(encoder, &shared, step, 1);
            }
            let from = shared.act_layout.logits as u64 * 4;
            let bytes = (shared.cfg.n_vocab * 4) as u64;
            encoder.copy_buffer_to_buffer(&self.act, from, &self.staging, 0, bytes);
        };
        let kv_off = self.kv_slot_off;
        let count = long.run(&shared, input, pos, kv_off, finish, need_last_logits);
        drop(long_prompt);
        self.pos = pos + count;
        if need_last_logits && count == tokens {
            self.read_logits()?;
        }
        Ok(Some(count))
    }

    /// Batched prompt prefill for the full-GPU runner: process `tokens` in
    /// chunks of up to `BATCH_MAX`, reusing each weight read across tokens and
    /// returning the logits of the final token when `need_last_logits` is set.
    pub fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {start_pos}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("KV cache position overflow".to_string()))?;
        if end > self.shared.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.shared.capacity,
            });
        }
        let n_vocab = self.shared.cfg.n_vocab;
        for &token in tokens {
            if token as usize >= n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        if self.batch.is_none() {
            return Err(EngineError::Inference(
                "GPU runner has no batched prefill state".to_string(),
            ));
        }
        let mut pos = start_pos;
        let mut idx = 0usize;
        while idx < tokens.len() {
            let rest = &tokens[idx..];
            if let Some(b) =
                self.prefill_long(prompt::Input::Tokens(rest), pos, need_last_logits)?
            {
                pos += b;
                idx += b;
                continue;
            }
            let b = rest.len().min(BATCH_MAX);
            let last_chunk = idx + b == tokens.len();
            self.prefill_chunk(&tokens[idx..idx + b], pos, need_last_logits && last_chunk)?;
            pos += b;
            idx += b;
        }
        if need_last_logits {
            Ok(Some(self.logits_cpu.clone()))
        } else {
            Ok(None)
        }
    }

    /// [`Self::prefill_tokens`] from the hidden states of the layers on the CPU:
    /// `[token][n_embd]`.
    pub(crate) fn prefill_from_hidden(
        &mut self,
        hidden: &[f32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let n_embd = self.shared.cfg.n_embd;
        let count = hidden.len() / n_embd;
        if count == 0 || hidden.len() % n_embd != 0 {
            return Err(EngineError::Inference(format!(
                "{} values are no hidden states of {n_embd} values",
                hidden.len()
            )));
        }
        self.validate_pos(start_pos)?;
        if start_pos + count > self.shared.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: start_pos + count,
                capacity: self.shared.capacity,
            });
        }
        let mut done = 0;
        while done < count {
            let rest = &hidden[done * n_embd..];
            let input = prompt::Input::Hidden(rest);
            if let Some(tokens) = self.prefill_long(input, start_pos + done, need_last_logits)? {
                done += tokens;
                continue;
            }
            let last = need_last_logits && done + 1 == count;
            self.forward_from_hidden(&rest[..n_embd], start_pos + done, last)?;
            done += 1;
        }
        Ok(need_last_logits.then(|| self.logits_cpu.clone()))
    }

    /// Run GPU-resident layers from an externally computed hidden state (hybrid offload).
    pub fn forward_from_hidden(
        &mut self,
        hidden: &[f32],
        pos: usize,
        need_logits: bool,
    ) -> Result<Option<&[f32]>, EngineError> {
        if self.shared.paged.is_some() {
            return self.forward_from_hidden_paged(hidden, pos, need_logits);
        }
        if self.shared.cfg.is_moe() {
            let n_embd = self.shared.cfg.n_embd;
            if hidden.len() != n_embd {
                return Err(EngineError::Inference(format!(
                    "hidden state length {} does not match embedding width {n_embd}",
                    hidden.len()
                )));
            }
            self.validate_pos(pos)?;
            self.forward_moe_core(0, pos, need_logits, Some(hidden))?;
            return if need_logits {
                Ok(Some(&self.logits_cpu))
            } else {
                Ok(None)
            };
        }
        let cfg = &self.shared.cfg;
        if hidden.len() != cfg.n_embd {
            return Err(EngineError::Inference(format!(
                "hidden state length {} does not match embedding width {}",
                hidden.len(),
                cfg.n_embd
            )));
        }
        self.validate_pos(pos)?;
        self.write_state(pos, 0);
        self.shared.queue.write_buffer(
            &self.act,
            self.shared.act_layout.x as u64 * 4,
            bytemuck::cast_slice(hidden),
        );
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-forward-hybrid"),
                });
        self.encode_layers(&mut encoder, pos, need_logits);
        self.shared.queue.submit(Some(encoder.finish()));
        self.pos = pos + 1;
        if need_logits {
            if let Err(e) = self.read_logits() {
                // Roll back on logits read failure (KV row at `pos` is simply
                // overwritten by the next call).
                self.pos = pos;
                return Err(e);
            }
            Ok(Some(&self.logits_cpu))
        } else {
            Ok(None)
        }
    }

    /// Shared GPU context handle (used by the engine for paging stats).
    pub(crate) fn shared_handle(&self) -> Arc<GpuShared> {
        Arc::clone(&self.shared)
    }
}

/// Create one shared GPU context and `slots` independent sequences sharing the weights.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn create_gpu_runners(
    gguf: &Arc<GgufFile>,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    kv_type: KvCacheType,
    paging: Option<&KvPagingRequest>,
    fingerprint: u64,
    moe_cache_bytes: u64,
    moe_storage: Option<crate::moe_cache::ExpertStorageMode>,
    moe_fast_path: crate::config::MoeFastPath,
) -> Result<(Vec<GpuRunner>, String), String> {
    create_gpu_runners_with_tier(
        gguf,
        cfg,
        capacity,
        slots,
        weight_format,
        kv_type,
        paging,
        fingerprint,
        moe_cache_bytes,
        moe_storage,
        moe_fast_path,
        None,
    )
}

/// Like [`create_gpu_runners`] with an optional host/disk expert tier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_gpu_runners_with_tier(
    gguf: &Arc<GgufFile>,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    kv_type: KvCacheType,
    paging: Option<&KvPagingRequest>,
    fingerprint: u64,
    moe_cache_bytes: u64,
    moe_storage: Option<crate::moe_cache::ExpertStorageMode>,
    moe_fast_path: crate::config::MoeFastPath,
    offload_tier: Option<Arc<crate::expert_tier::ExpertTier>>,
) -> Result<(Vec<GpuRunner>, String), String> {
    create_gpu_runners_partial_with_tier(
        gguf,
        cfg,
        capacity,
        slots,
        weight_format,
        cfg.n_layer,
        kv_type,
        paging,
        fingerprint,
        moe_cache_bytes,
        moe_storage,
        moe_fast_path,
        offload_tier,
    )
}

/// Create shared partial GPU context: the last `gpu_layers` layers plus the output head.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn create_gpu_runners_partial(
    gguf: &Arc<GgufFile>,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    gpu_layers: usize,
    kv_type: KvCacheType,
    paging: Option<&KvPagingRequest>,
    fingerprint: u64,
    moe_cache_bytes: u64,
    moe_storage: Option<crate::moe_cache::ExpertStorageMode>,
    moe_fast_path: crate::config::MoeFastPath,
) -> Result<(Vec<GpuRunner>, String), String> {
    create_gpu_runners_partial_with_tier(
        gguf,
        cfg,
        capacity,
        slots,
        weight_format,
        gpu_layers,
        kv_type,
        paging,
        fingerprint,
        moe_cache_bytes,
        moe_storage,
        moe_fast_path,
        None,
    )
}

/// Like [`create_gpu_runners_partial`] with an optional host/disk expert tier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_gpu_runners_partial_with_tier(
    gguf: &Arc<GgufFile>,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    gpu_layers: usize,
    kv_type: KvCacheType,
    paging: Option<&KvPagingRequest>,
    fingerprint: u64,
    moe_cache_bytes: u64,
    moe_storage: Option<crate::moe_cache::ExpertStorageMode>,
    moe_fast_path: crate::config::MoeFastPath,
    offload_tier: Option<Arc<crate::expert_tier::ExpertTier>>,
) -> Result<(Vec<GpuRunner>, String), String> {
    if gpu_layers == 0 || gpu_layers > cfg.n_layer {
        return Err(format!(
            "invalid partial GPU layer count {gpu_layers}: model has {} layers",
            cfg.n_layer
        ));
    }
    let count = slots.max(1);
    let shared = Arc::new(GpuShared::new_with_tier(
        gguf,
        cfg.clone(),
        capacity,
        weight_format,
        gpu_layers,
        kv_type,
        count,
        paging,
        fingerprint,
        moe_cache_bytes,
        moe_storage,
        moe_fast_path,
        offload_tier,
    )?);
    let mut label = if let Some(paged) = shared.paged.as_ref() {
        let pool_bytes = u64::from(paged.pool_pages) * u64::from(paged.layout.page_bytes);
        let fmt_bytes = |bytes: u64| -> String {
            if bytes % (1024 * 1024) == 0 {
                format!("{} MiB", bytes / (1024 * 1024))
            } else {
                format!("{} KiB", bytes / 1024)
            }
        };
        format!(
            "{}, paged kv {} pages x {} KiB ({} pool + {} staging/readback, dir {})",
            shared.adapter_label,
            paged.pool_pages,
            paged.layout.page_bytes / 1024,
            fmt_bytes(pool_bytes),
            fmt_bytes(paged.aux_bytes()),
            paged.dir.display()
        )
    } else {
        shared.adapter_label.clone()
    };
    if let Some(moe) = shared.moe.as_ref() {
        if let crate::moe_cache::ExpertStorageMode::Raw(kind) = moe.plan.layout.storage {
            label.push_str(&format!(
                ", moe experts raw {} ({} B/slot)",
                kind.label(),
                moe.plan.layout.slot_bytes
            ));
        }
        label.push_str(&format!(
            ", moe expert cache {} slots / {} shards ({} KiB), moe upload ring {} slots ({} KiB)",
            moe.plan.total_slots,
            moe.plan.shards,
            moe.plan.total_bytes / 1024,
            moe.plan.upload_ring_slots,
            moe.plan.upload_ring_bytes / 1024
        ));
    }
    let mut runners = Vec::with_capacity(count);
    for slot in 0..count {
        runners.push(shared.create_runner(slot)?);
    }
    Ok((runners, label))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_q8_block(words: &[u32]) -> Vec<f32> {
        let scale = f32::from_bits(words[8]);
        let mut out = Vec::with_capacity(32);
        for w in 0..8 {
            for j in 0..4 {
                let b = ((words[w] >> (j * 8)) & 0xff) as u8 as i8;
                out.push((b as f32 / 127.0) * scale);
            }
        }
        out
    }

    /// WGSL sets a variable without an initial value to zero whenever its
    /// declaration runs, but the shader compiler does so only once per call. In a
    /// loop, such a variable would keep the values of the previous round.
    #[test]
    fn graphics_interfaces_can_be_chosen() {
        use wgpu::Backends;
        assert_eq!(backends_named(""), Backends::PRIMARY);
        assert_eq!(backends_named("opengl"), Backends::PRIMARY);
        assert_eq!(backends_named("DX12"), Backends::DX12);
        assert_eq!(
            backends_named("vulkan, metal"),
            Backends::VULKAN | Backends::METAL
        );
    }

    #[test]
    fn shader_variables_in_loops_have_initial_values() {
        let shaders = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
        let mut checked = 0;
        for file in std::fs::read_dir(shaders).unwrap() {
            let path = file.unwrap().path();
            let source = std::fs::read_to_string(&path).unwrap();
            // Whether each open block belongs to a loop.
            let mut blocks: Vec<bool> = Vec::new();
            for (number, line) in source.lines().enumerate() {
                let code = line.split("//").next().unwrap_or_default().trim();
                let looping = ["for ", "for(", "loop ", "loop{", "while "]
                    .iter()
                    .any(|start| code.starts_with(start));
                assert!(
                    !(code.starts_with("var ") && code.ends_with(';') && !code.contains('='))
                        || !blocks.contains(&true),
                    "{}:{}: `{code}` needs an initial value",
                    path.display(),
                    number + 1
                );
                for symbol in code.chars() {
                    match symbol {
                        '{' => blocks.push(looping),
                        '}' => {
                            blocks.pop();
                        }
                        _ => {}
                    }
                }
            }
            checked += 1;
        }
        assert!(checked > 100, "only {checked} shaders found");
    }

    /// A GPU may write a whole vector where a shader writes one component of it. Metal
    /// does, so that two workgroups undid what the other one had written.
    #[test]
    fn shaders_write_whole_vectors_to_buffers() {
        let shaders = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
        for file in std::fs::read_dir(shaders).unwrap() {
            let path = file.unwrap().path();
            let source = std::fs::read_to_string(&path).unwrap();
            let buffers: Vec<&str> = source
                .lines()
                .filter(|line| line.contains("read_write>") && line.contains("array<vec4"))
                .filter_map(|line| line.split_once("read_write>")?.1.split(':').next())
                .map(str::trim)
                .collect();
            for (number, line) in source.lines().enumerate() {
                let code = line.split("//").next().unwrap_or_default().trim();
                let Some((target, _)) = code.split_once(" = ") else {
                    continue;
                };
                let component = target.contains("][") || target.contains("].");
                let written = target.split('[').next().unwrap_or_default();
                // One workgroup writes all four rows of a vector there.
                let known = path.ends_with("muse_gemv.wgsl");
                assert!(
                    known || !component || !buffers.contains(&written),
                    "{}:{}: `{code}` writes a part of a vector",
                    path.display(),
                    number + 1
                );
            }
        }
    }

    #[test]
    fn row_grid_maps_every_row_once() {
        for &(rows, expected_gx, expected_gy) in &[
            (1usize, 1u32, 1u32),
            (256, 256, 1),
            (65534, 65534, 1),
            (65535, 65535, 1),
            (65536, 65535, 2),
            (151936, 65535, 3),
        ] {
            let (gx, gy) = row_grid(rows);
            assert_eq!((gx, gy), (expected_gx, expected_gy), "rows={rows}");
            let mut hit = vec![false; rows];
            for y in 0..gy {
                for x in 0..gx {
                    let row = (x + y * 65535) as usize;
                    if row < rows {
                        assert!(!hit[row], "row {row} visited twice");
                        hit[row] = true;
                    }
                }
            }
            assert!(hit.into_iter().all(|seen| seen), "rows={rows}");
        }
    }

    #[test]
    fn matvec_grid_maps_every_row_once() {
        for &rows in &[1usize, 7, 8, 9, 15, 16, 151936, 524281, 1_000_000] {
            let blocks = rows.div_ceil(MATVEC_ROWS_PER_WG);
            let expected = (blocks.min(65535) as u32, blocks.div_ceil(65535) as u32);
            assert_eq!(matvec_grid(rows), expected, "rows={rows}");
        }
    }

    #[test]
    fn md_param_alignment_limit_rejects_oversized_uniform_offsets() {
        // Multi-slot decode spaces dynamic uniform offsets by MD_PARAM_STRIDE (256 bytes).
        for ok in [0u32, 64, 256] {
            assert!(
                check_md_param_alignment(ok).is_ok(),
                "alignment {ok} should be supported"
            );
        }
        for bad in [512u32, 1024, 4096] {
            let err = check_md_param_alignment(bad).unwrap_err();
            assert!(err.contains("min_uniform_buffer_offset_alignment"), "{err}");
            assert!(err.contains(&bad.to_string()), "{err}");
        }
    }

    #[test]
    fn uniform_alignment_bound_rejects_over_planner_limit() {
        for ok in [0u32, 64, 256, 4096] {
            assert!(
                check_uniform_alignment_bound(ok).is_ok(),
                "alignment {ok} should be within the planner bound"
            );
        }
        for bad in [4097u32, 8192, 16384, u32::MAX] {
            let err = check_uniform_alignment_bound(bad).unwrap_err();
            assert!(err.contains("min_uniform_buffer_offset_alignment"), "{err}");
            assert!(err.contains(&bad.to_string()), "{err}");
            assert!(err.contains("4096"), "{err}");
            assert!(err.contains("--device cpu"), "{err}");
        }
    }

    #[test]
    fn fused_step_params_match_wgsl_uniform_layouts() {
        // Uniform buffers are sized to multiples of 16 bytes so host structs
        // and WGSL structs have identical field offsets and binding size.
        assert_eq!(std::mem::size_of::<QkvParams>(), 48);
        assert_eq!(std::mem::size_of::<QkNormParams>(), 32);
        assert_eq!(std::mem::size_of::<RopeKvParams>(), 64);
        assert_eq!(std::mem::size_of::<RopeKvI8Params>(), 80);
    }

    #[test]
    fn q8_0_quantize_layout_and_roundtrip() {
        let mut values = Vec::new();
        for i in 0..64 {
            values.push((i as f32 - 32.0) * 0.125 + 0.01);
        }
        values.extend_from_slice(&[0.0f32; 32]);
        let words = quantize_q8_0("test", &values, 32).unwrap();
        assert_eq!(words.len(), 3 * 9);
        assert!(words[18..27].iter().all(|&w| w == 0));
        assert!(decode_q8_block(&words[18..27]).iter().all(|&v| v == 0.0));
        for b in 0..2 {
            let src = &values[b * 32..(b + 1) * 32];
            let decoded = decode_q8_block(&words[b * 9..(b + 1) * 9]);
            let amax = src.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let step = amax / 127.0;
            for (&x, &y) in src.iter().zip(decoded.iter()) {
                assert!((x - y).abs() <= step + 1e-5, "x={x} y={y} step={step}");
            }
        }
    }

    #[test]
    fn q8_0_rejects_width_not_multiple_of_32() {
        let err = quantize_q8_0("bad", &[1.0; 48], 48).unwrap_err();
        assert!(err.contains("divisible by 32"));
        assert!(err.contains("--gpu-weights f16 or f32"));
    }

    #[test]
    fn q8_0_layout_matches_shader_indexing() {
        let mut values = vec![0.0f32; 128];
        for (i, v) in values.iter_mut().enumerate() {
            *v = (i as f32 * 0.37).sin();
        }
        let words = quantize_q8_0("m", &values, 64).unwrap();
        assert_eq!(words.len(), 2 * 2 * 9);
        let cols = 64usize;
        for row in 0..2 {
            for block in 0..2 {
                let base = row * (cols / 32) * 9 + block * 9;
                let scale = f32::from_bits(words[base + 8]);
                let src = &values[row * cols + block * 32..row * cols + (block + 1) * 32];
                let amax = src.iter().fold(0f32, |m, &v| m.max(v.abs()));
                assert!((scale - amax).abs() <= f32::EPSILON * amax.max(1.0));
            }
        }
    }

    fn creq(seq: u64) -> PendingReq {
        PendingReq {
            token: seq as u32,
            pos: 0,
            need_logits: true,
            seq,
        }
    }

    /// Makes every request wait, as if a leader was at work, until `let_go`.
    fn hold(core: &CoordCore<u64>) {
        core.lock().leader_active = true;
    }

    /// Waits for `n` requests and lets one of them lead. How fast the threads start does not
    /// matter then: all of them are there when the leader looks for others.
    fn let_go(core: &CoordCore<u64>, n: usize) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while core.lock().pending.iter().flatten().count() < n {
            assert!(Instant::now() < deadline, "the requests did not arrive");
            std::thread::yield_now();
        }
        core.lock().leader_active = false;
        core.cv.notify_all();
    }

    #[test]
    fn coord_single_waiter_uses_solo_path() {
        let core = CoordCore::<u64>::new(4);
        let r = core.coordinate(
            1,
            creq(1),
            || Ok(77),
            |_| -> Result<Vec<Result<u64, String>>, String> { Err("batch must not run".into()) },
        );
        assert_eq!(r, Ok(77));
        // Solo path stamped activity so peers can detect this slot.
        assert!(core.has_recent_peer(0));
    }

    #[test]
    fn coord_batches_concurrent_waiters() {
        let n = 6usize;
        let core = std::sync::Arc::new(CoordCore::<u64>::new(n));
        hold(&core);
        let batches = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Vec<usize>>::new()));
        let results = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for slot in 0..n {
                let core = std::sync::Arc::clone(&core);
                let batches = std::sync::Arc::clone(&batches);
                handles.push(s.spawn(move || {
                    core.coordinate(
                        slot,
                        creq(slot as u64 + 1),
                        || Err("solo path must not run for a full batch".to_string()),
                        |reqs| {
                            batches
                                .lock()
                                .unwrap()
                                .push(reqs.iter().map(|(s, _)| *s).collect());
                            // Tiny delay so other waiters observe the leader's completion.
                            std::thread::sleep(Duration::from_millis(5));
                            Ok(reqs
                                .iter()
                                .map(|(s, r)| Ok(*s as u64 * 100 + r.token as u64))
                                .collect())
                        },
                    )
                }));
            }
            let_go(&core, n);
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        for (slot, res) in results.iter().enumerate() {
            assert_eq!(res, &Ok(slot as u64 * 100 + slot as u64 + 1));
        }
        let recorded = batches.lock().unwrap().clone();
        let total: usize = recorded.iter().map(|b| b.len()).sum();
        assert_eq!(total, n, "every slot must be processed exactly once");
        assert!(
            recorded.iter().any(|b| b.len() >= 2),
            "concurrent waiters should coalesce into a multi-slot batch"
        );
        for b in &recorded {
            assert!(b.len() <= MD_MAX_ROWS);
        }
    }

    #[test]
    fn coord_handles_late_arrival_without_deadlock() {
        let core = std::sync::Arc::new(CoordCore::<u64>::new(2));
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let batches = std::sync::Arc::new(std::sync::Mutex::new(0usize));
        std::thread::scope(|s| {
            let core_a = std::sync::Arc::clone(&core);
            let ha = s.spawn(move || {
                core_a.coordinate(
                    0,
                    creq(1),
                    || {
                        started_tx.send(()).unwrap();
                        go_rx.recv().unwrap();
                        Ok(10)
                    },
                    |_| -> Result<Vec<Result<u64, String>>, String> { Err("no batch".into()) },
                )
            });
            started_rx.recv().unwrap();
            // Slot 1 arrives while slot 0 is still running its solo step.
            let core_b = std::sync::Arc::clone(&core);
            let batches_b = std::sync::Arc::clone(&batches);
            let hb = s.spawn(move || {
                core_b.coordinate(
                    1,
                    creq(2),
                    || Ok(20),
                    |reqs| {
                        *batches_b.lock().unwrap() += 1;
                        Ok(reqs.iter().map(|(s, _)| Ok(*s as u64 + 100)).collect())
                    },
                )
            });
            // Give slot 1 time to queue behind the active leader, then finish slot 0.
            std::thread::sleep(Duration::from_millis(20));
            go_tx.send(()).unwrap();
            assert_eq!(ha.join().unwrap(), Ok(10));
            let rb = hb.join().unwrap();
            assert!(
                rb == Ok(20) || rb == Ok(101),
                "late waiter must finish via solo or next batch, got {rb:?}"
            );
        });
        let _ = batches;
        // Coordinator remains usable afterwards.
        let r = core.coordinate(
            0,
            creq(3),
            || Ok(30),
            |_| -> Result<Vec<Result<u64, String>>, String> { Err("unexpected".into()) },
        );
        assert_eq!(r, Ok(30));
    }

    #[test]
    fn coord_errors_and_panics_do_not_wedge() {
        // Multi-batch error propagates to every row and releases the leader.
        let core = std::sync::Arc::new(CoordCore::<u64>::new(2));
        hold(&core);
        let results = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for slot in 0..2usize {
                let core = std::sync::Arc::clone(&core);
                hs.push(s.spawn(move || {
                    core.coordinate(
                        slot,
                        creq(slot as u64),
                        || -> Result<u64, String> { Err("solo unused".into()) },
                        |_| Err("boom".to_string()),
                    )
                }));
            }
            let_go(&core, 2);
            hs.into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        for r in results {
            assert!(r.is_err());
        }
        let after = core.coordinate(
            0,
            creq(9),
            || Ok(5),
            |_| -> Result<Vec<Result<u64, String>>, String> { Err("unexpected".into()) },
        );
        assert_eq!(after, Ok(5));

        // Panicking multi closure is caught, reported to all rows and releases leader.
        let core = std::sync::Arc::new(CoordCore::<u64>::new(2));
        hold(&core);
        let results = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for slot in 0..2usize {
                let core = std::sync::Arc::clone(&core);
                hs.push(s.spawn(move || {
                    core.coordinate(
                        slot,
                        creq(slot as u64),
                        || -> Result<u64, String> { Err("solo unused".into()) },
                        |_reqs| -> Result<Vec<Result<u64, String>>, String> {
                            panic!("simulated batch panic")
                        },
                    )
                }));
            }
            let_go(&core, 2);
            hs.into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        for r in results {
            let err = r.unwrap_err();
            assert!(err.contains("panicked"), "unexpected error: {err}");
        }
        let after = core.coordinate(
            1,
            creq(9),
            || Ok(6),
            |_| -> Result<Vec<Result<u64, String>>, String> { Err("unexpected".into()) },
        );
        assert_eq!(after, Ok(6));

        // Panicking solo closure is also caught and releases the leader.
        let core = CoordCore::<u64>::new(3);
        let r = core.coordinate(
            0,
            creq(1),
            || -> Result<u64, String> { panic!("solo panic") },
            |_| -> Result<Vec<Result<u64, String>>, String> { Err("unexpected".into()) },
        );
        assert!(r.unwrap_err().contains("panicked"));
        let after = core.coordinate(
            0,
            creq(2),
            || Ok(8),
            |_| -> Result<Vec<Result<u64, String>>, String> { Err("unexpected".into()) },
        );
        assert_eq!(after, Ok(8));
    }

    #[test]
    fn coord_converges_from_inflight_solo_peer() {
        // The coordinator's post-solo grace window is short (2 ms). Under a
        // heavily parallel test run a thread can be preempted between
        // `end_solo` and `coordinate`, making a single attempt racy. Use a
        // barrier to guarantee slot 1 enters the coordinator while slot 0 is
        // solo, wait until slot 1's request is registered, then retry a
        // bounded number of attempts to tolerate host preemption. A real lost
        // wakeup/coalescing bug would coalesce in none of the attempts.
        let mut coalesced = false;
        for _attempt in 0..32 {
            let core = std::sync::Arc::new(CoordCore::<u64>::new(2));
            let batches = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Vec<usize>>::new()));
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let results = std::thread::scope(|s| {
                let core0 = std::sync::Arc::clone(&core);
                let batches0 = std::sync::Arc::clone(&batches);
                let barrier0 = std::sync::Arc::clone(&barrier);
                let h0 = s.spawn(move || {
                    // Slot 0 starts decoding solo before slot 1 enters the coordinator.
                    core0.begin_solo(0);
                    barrier0.wait();
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while Instant::now() < deadline && core0.lock().pending[1].is_none() {
                        std::thread::yield_now();
                    }
                    core0.end_solo(0);
                    core0.coordinate(
                        0,
                        creq(1),
                        || Ok(10),
                        |reqs| {
                            batches0
                                .lock()
                                .unwrap()
                                .push(reqs.iter().map(|(s, _)| *s).collect());
                            Ok(reqs.iter().map(|(s, _)| Ok(*s as u64 + 100)).collect())
                        },
                    )
                });
                let core1 = std::sync::Arc::clone(&core);
                let batches1 = std::sync::Arc::clone(&batches);
                let h1 = s.spawn(move || {
                    barrier.wait();
                    core1.coordinate(
                        1,
                        creq(2),
                        || Ok(20),
                        |reqs| {
                            batches1
                                .lock()
                                .unwrap()
                                .push(reqs.iter().map(|(s, _)| *s).collect());
                            Ok(reqs.iter().map(|(s, _)| Ok(*s as u64 + 100)).collect())
                        },
                    )
                });
                vec![h0.join().unwrap(), h1.join().unwrap()]
            });
            let recorded = batches.lock().unwrap().clone();
            if results[0] == Ok(100)
                && results[1] == Ok(101)
                && recorded.len() == 1
                && recorded[0].len() == 2
            {
                coalesced = true;
                break;
            }
        }
        assert!(
            coalesced,
            "both slots should coalesce into one batch within bounded attempts"
        );
    }

    #[test]
    fn coord_caps_batch_rows_and_drains_all_slots() {
        let n = 10usize;
        let core = std::sync::Arc::new(CoordCore::<u64>::new(n));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(n + 1));
        let batches = std::sync::Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
        let results = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for slot in 0..n {
                let core = std::sync::Arc::clone(&core);
                let barrier = std::sync::Arc::clone(&barrier);
                let batches = std::sync::Arc::clone(&batches);
                hs.push(s.spawn(move || {
                    barrier.wait();
                    core.coordinate(
                        slot,
                        creq(slot as u64),
                        || Ok(slot as u64 * 100 + 2),
                        |reqs| {
                            batches.lock().unwrap().push(reqs.len());
                            Ok(reqs.iter().map(|(s, _)| Ok(*s as u64 * 100 + 1)).collect())
                        },
                    )
                }));
            }
            for slot in 0..n {
                core.note_activity(slot);
            }
            barrier.wait();
            hs.into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        for (slot, res) in results.iter().enumerate() {
            let v = res.as_ref().unwrap();
            assert!(
                *v == slot as u64 * 100 + 1 || *v == slot as u64 * 100 + 2,
                "slot {slot} got unexpected value {v}"
            );
        }
        let recorded = batches.lock().unwrap().clone();
        for b in &recorded {
            assert!(*b <= MD_MAX_ROWS, "batch {b} exceeds MD_MAX_ROWS");
            assert!(*b >= 2, "multi closure only runs for >= 2 rows");
        }
        assert!(!recorded.is_empty());
    }

    use loki_gguf::{GgmlType, GgufBuilder, GgufFile, Value};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn write_tiny_paged_model(tag: &str) -> (PathBuf, Arc<GgufFile>, ModelConfig) {
        write_tiny_paged_model_dims(tag, 32, 32)
    }

    fn write_tiny_paged_model_dims(
        tag: &str,
        key_len: usize,
        value_len: usize,
    ) -> (PathBuf, Arc<GgufFile>, ModelConfig) {
        write_tiny_paged_model_shapes(tag, key_len, value_len, 128, 64)
    }

    fn write_tiny_paged_model_shapes(
        tag: &str,
        key_len: usize,
        value_len: usize,
        n_ff: usize,
        n_vocab: usize,
    ) -> (PathBuf, Arc<GgufFile>, ModelConfig) {
        const E: usize = 64;
        const N_LAYER: usize = 3;
        const N_HEAD: usize = 2;
        const N_HEAD_KV: usize = 2;
        const ROPE_DIM: usize = 32;
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "loki-paged-gpu-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("general.name", Value::String(format!("tiny-paged-{tag}")));
        b.add_metadata("llama.embedding_length", Value::U32(E as u32));
        b.add_metadata("llama.block_count", Value::U32(N_LAYER as u32));
        b.add_metadata("llama.attention.head_count", Value::U32(N_HEAD as u32));
        b.add_metadata(
            "llama.attention.head_count_kv",
            Value::U32(N_HEAD_KV as u32),
        );
        b.add_metadata("llama.attention.key_length", Value::U32(key_len as u32));
        b.add_metadata("llama.attention.value_length", Value::U32(value_len as u32));
        b.add_metadata("llama.feed_forward_length", Value::U32(n_ff as u32));
        b.add_metadata("llama.context_length", Value::U32(64));
        b.add_metadata("llama.rope.dimension_count", Value::U32(ROPE_DIM as u32));
        let add = |b: &mut GgufBuilder, name: &str, dims: &[u64], values: Vec<f32>| {
            b.add_f32_tensor(name, dims, GgmlType::F32, &values)
                .unwrap();
        };
        let vals = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let v = ((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0;
                    v * 0.02
                })
                .collect()
        };
        let q_dim = N_HEAD * key_len;
        let kv_dim = N_HEAD_KV * key_len;
        let v_dim = N_HEAD_KV * value_len;
        let o_dim = N_HEAD * value_len;
        add(
            &mut b,
            "token_embd.weight",
            &[E as u64, n_vocab as u64],
            vals(E * n_vocab, 1),
        );
        add(&mut b, "output_norm.weight", &[E as u64], vec![1.0; E]);
        add(
            &mut b,
            "output.weight",
            &[E as u64, n_vocab as u64],
            vals(E * n_vocab, 2),
        );
        for l in 0..N_LAYER {
            let pfx = |s: &str| format!("blk.{l}.{s}");
            let lv = |n: usize, seed: usize| vals(n, seed + l * 37);
            add(&mut b, &pfx("attn_norm.weight"), &[E as u64], vec![1.0; E]);
            add(&mut b, &pfx("ffn_norm.weight"), &[E as u64], vec![1.0; E]);
            add(
                &mut b,
                &pfx("attn_q.weight"),
                &[E as u64, q_dim as u64],
                lv(E * q_dim, 3),
            );
            add(
                &mut b,
                &pfx("attn_k.weight"),
                &[E as u64, kv_dim as u64],
                lv(E * kv_dim, 4),
            );
            add(
                &mut b,
                &pfx("attn_v.weight"),
                &[E as u64, v_dim as u64],
                lv(E * v_dim, 5),
            );
            add(
                &mut b,
                &pfx("attn_output.weight"),
                &[o_dim as u64, E as u64],
                lv(o_dim * E, 6),
            );
            add(
                &mut b,
                &pfx("ffn_gate.weight"),
                &[E as u64, n_ff as u64],
                lv(E * n_ff, 7),
            );
            add(
                &mut b,
                &pfx("ffn_up.weight"),
                &[E as u64, n_ff as u64],
                lv(E * n_ff, 8),
            );
            add(
                &mut b,
                &pfx("ffn_down.weight"),
                &[n_ff as u64, E as u64],
                lv(n_ff * E, 9),
            );
        }
        let bytes = b.build().unwrap();
        std::fs::write(&path, bytes).unwrap();
        let gguf = Arc::new(GgufFile::open(&path).unwrap());
        let cfg = ModelConfig::from_gguf(&gguf).unwrap();
        (dir, gguf, cfg)
    }

    fn skip_paged_gpu_test(name: &str) -> bool {
        if crate::gpu_headless::open().is_none() {
            eprintln!("skipping {name}: no usable wgpu adapter");
            true
        } else {
            false
        }
    }

    fn paging_req(dir: &Path, pool_pages: u32, page_kib: u32) -> KvPagingRequest {
        KvPagingRequest {
            dir: dir.join(format!("pages-{pool_pages}-{page_kib}")),
            pool_mib: None,
            page_kib: Some(page_kib),
            pool_pages: Some(pool_pages),
        }
    }

    fn new_test_shared(
        gguf: &Arc<GgufFile>,
        cfg: &ModelConfig,
        weight_format: GpuWeightFormat,
        kv_type: KvCacheType,
        slots: usize,
        gpu_layers: usize,
        paging: Option<&KvPagingRequest>,
    ) -> Arc<GpuShared> {
        Arc::new(
            GpuShared::new(
                gguf,
                cfg.clone(),
                64,
                weight_format,
                gpu_layers,
                kv_type,
                slots,
                paging,
                0x1234_5678_9abc_def0,
                0,
                None,
                crate::config::MoeFastPath::Off,
            )
            .unwrap(),
        )
    }

    /// Halves may differ by the last bit, see [`assert_logits_eq`].
    fn assert_snapshots_eq(a: &[u8], b: &[u8], kv_type: KvCacheType, what: &str) {
        if kv_type != KvCacheType::F16 {
            assert_eq!(a, b, "{what}");
            return;
        }
        assert_eq!(a.len(), b.len(), "{what}");
        let halves = |bytes: &[u8]| -> Vec<f32> {
            let half = |b: &[u8]| half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            bytes.chunks_exact(2).map(half).collect()
        };
        for (i, (x, y)) in halves(a).into_iter().zip(halves(b)).enumerate() {
            let same = (x - y).abs() <= 2e-3 * y.abs().max(0.01);
            assert!(same, "{what}: value {i} is {x} instead of {y}");
        }
    }

    fn assert_logits_eq(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: logits length mismatch");
        // Kernels that share the work in another way add in another order, which also
        // changes how some halves in the cache are rounded.
        let size = b.iter().fold(0.0f32, |size, value| size.max(value.abs()));
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            let difference = (x - y).abs();
            assert!(
                difference <= 2e-4 * size,
                "{what}: logit {i} differs: {x} instead of {y}"
            );
        }
    }

    fn nonpaged_reference(
        gguf: &Arc<GgufFile>,
        cfg: &ModelConfig,
        kv_type: KvCacheType,
        prompt: &[u32],
        decode: &[u32],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let shared = new_test_shared(
            gguf,
            cfg,
            GpuWeightFormat::F16,
            kv_type,
            1,
            cfg.n_layer,
            None,
        );
        let mut runner = shared.create_runner(0).unwrap();
        // The paged runners use the kernels for short batches, which add in another
        // order.
        runner.long_prompt = Arc::new(Mutex::new(OnDemand::Failed));
        let prefill = runner.prefill_tokens(prompt, 0, true).unwrap().unwrap();
        let mut decode_logits = Vec::with_capacity(decode.len());
        for (i, &tok) in decode.iter().enumerate() {
            let pos = prompt.len() + i;
            decode_logits.push(runner.forward_token(tok, pos).unwrap().to_vec());
        }
        (prefill, decode_logits)
    }

    /// Dense vs paged parity and CPU-reference accuracy for every GPU weight
    /// format, including row counts that are not multiples of the 8-row
    /// decode workgroup tile. F16/F32 use n_ff=130 and n_vocab=67 (both
    /// non-multiples of 8); Q8_0 requires inner widths divisible by 32, so it
    /// uses n_ff=128 while n_vocab=67 still exercises the partial output-head
    /// workgroup.
    #[test]
    fn dense_gpu_weight_formats_and_row_tails_match_reference() {
        if skip_paged_gpu_test("dense_gpu_weight_formats_and_row_tails_match_reference") {
            return;
        }
        let cases = [
            (GpuWeightFormat::F16, 130usize, 67usize, 1.5e-2f32),
            (GpuWeightFormat::F32, 130usize, 67usize, 1.0e-4f32),
            (GpuWeightFormat::Q8_0, 128usize, 67usize, 8.0e-2f32),
        ];
        for (weight_format, n_ff, n_vocab, tol) in cases {
            let tag = format!("fmt-{weight_format:?}").to_lowercase();
            let (dir, gguf, cfg) = write_tiny_paged_model_shapes(&tag, 32, 32, n_ff, n_vocab);
            assert_eq!(cfg.n_ff, n_ff);
            assert_eq!(cfg.n_vocab, n_vocab);
            assert_ne!(n_vocab % 8, 0);
            if weight_format != GpuWeightFormat::Q8_0 {
                assert_ne!(n_ff % 8, 0);
            }
            let kv_type = KvCacheType::F16;
            let prompt: Vec<u32> = (0..6).map(|i| ((i * 11 + 3) % n_vocab) as u32).collect();
            let decode: Vec<u32> = (0..8).map(|i| ((i * 13 + 5) % n_vocab) as u32).collect();

            // CPU f32 reference (sequential forward).
            let mut cpu =
                crate::forward::Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv_type).unwrap();
            let mut cpu_pre = Vec::new();
            for (pos, &tok) in prompt.iter().enumerate() {
                let logits = cpu.forward_token(tok, pos).unwrap().to_vec();
                if pos + 1 == prompt.len() {
                    cpu_pre = logits;
                }
            }
            let mut cpu_dec = Vec::new();
            for (i, &tok) in decode.iter().enumerate() {
                cpu_dec.push(cpu.forward_token(tok, prompt.len() + i).unwrap().to_vec());
            }

            let check = |gpu: &[f32], cpu_ref: &[f32], what: &str| {
                assert_eq!(gpu.len(), cpu_ref.len(), "{what}: length");
                assert_eq!(gpu.len(), n_vocab, "{what}: vocab");
                let mut max_diff = 0.0f32;
                for (idx, (&g, &c)) in gpu.iter().zip(cpu_ref.iter()).enumerate() {
                    assert!(g.is_finite(), "{what}: non-finite GPU logit {idx}: {g}");
                    assert!(c.is_finite(), "{what}: non-finite CPU logit {idx}: {c}");
                    max_diff = max_diff.max((g - c).abs());
                }
                assert!(max_diff <= tol, "{what}: max |GPU-CPU| {max_diff} > {tol}");
            };
            let what = |stage: &str| format!("{weight_format:?} {stage}");

            // Non-paged dense runner: single-pass decode + prefetch path.
            let dense_shared =
                new_test_shared(&gguf, &cfg, weight_format, kv_type, 1, cfg.n_layer, None);
            let mut dense = dense_shared.create_runner(0).unwrap();
            let dense_pre = dense.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
            check(&dense_pre, &cpu_pre, &what("dense prefill"));
            let mut dense_dec = Vec::with_capacity(decode.len());
            for (i, &tok) in decode.iter().enumerate() {
                let logits = dense.forward_token(tok, prompt.len() + i).unwrap().to_vec();
                check(&logits, &cpu_dec[i], &what(&format!("dense decode {i}")));
                dense_dec.push(logits);
            }

            // Paged runner: per-step encoding must match dense bit-exactly and
            // stay within tolerance of the CPU reference too.
            let req = paging_req(&dir, 8, 4);
            let paged_shared = new_test_shared(
                &gguf,
                &cfg,
                weight_format,
                kv_type,
                1,
                cfg.n_layer,
                Some(&req),
            );
            let mut paged = paged_shared.create_runner(0).unwrap();
            let paged_pre = paged.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
            assert_logits_eq(&paged_pre, &dense_pre, &what("paged vs dense prefill"));
            check(&paged_pre, &cpu_pre, &what("paged prefill"));
            for (i, &tok) in decode.iter().enumerate() {
                let logits = paged.forward_token(tok, prompt.len() + i).unwrap().to_vec();
                assert_logits_eq(
                    &logits,
                    &dense_dec[i],
                    &what(&format!("paged vs dense decode {i}")),
                );
                check(&logits, &cpu_dec[i], &what(&format!("paged decode {i}")));
            }
            drop(paged);
            drop(paged_shared);
            drop(dense);
            drop(dense_shared);
            drop(cpu);
            drop(gguf);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn paged_gpu_resident_eviction_parity_f16_and_int8() {
        if skip_paged_gpu_test("paged_gpu_resident_eviction_parity_f16_and_int8") {
            return;
        }
        let (dir, gguf, cfg) = write_tiny_paged_model("resident");
        for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
            let p0: Vec<u32> = (0..6).map(|i| 3 + i * 2).collect();
            let p1: Vec<u32> = (0..8).map(|i| 4 + i * 2).collect();
            let d0: Vec<u32> = (0..20).map(|i| (17 + i * 3) % 64).collect();
            let d1: Vec<u32> = (0..20).map(|i| (29 + i * 5) % 64).collect();
            let (pre0_ref, dec0_ref) = nonpaged_reference(&gguf, &cfg, kv_type, &p0, &d0);
            let (pre1_ref, dec1_ref) = nonpaged_reference(&gguf, &cfg, kv_type, &p1, &d1);
            let req = paging_req(&dir, 8, 4);
            let shared = new_test_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                kv_type,
                2,
                cfg.n_layer,
                Some(&req),
            );
            assert!(
                shared.md.is_none(),
                "MD/coordinator must stay disabled in paged mode"
            );
            assert!(shared.coord.is_none());
            let mut r0 = shared.create_runner(0).unwrap();
            let mut r1 = shared.create_runner(1).unwrap();
            let pre0 = r0.prefill_tokens(&p0, 0, true).unwrap().unwrap();
            assert_logits_eq(&pre0, &pre0_ref, "resident prefill slot0");
            let pre1 = r1.prefill_tokens(&p1, 0, true).unwrap().unwrap();
            assert_logits_eq(&pre1, &pre1_ref, "resident prefill slot1");
            for i in 0..20 {
                let l0 = r0.forward_token(d0[i], p0.len() + i).unwrap().to_vec();
                assert_logits_eq(
                    &l0,
                    &dec0_ref[i],
                    &format!("resident {kv_type:?} slot0 step {i}"),
                );
                let l1 = r1.forward_token(d1[i], p1.len() + i).unwrap().to_vec();
                assert_logits_eq(
                    &l1,
                    &dec1_ref[i],
                    &format!("resident {kv_type:?} slot1 step {i}"),
                );
            }
            let st = shared.paged_stats().unwrap();
            assert_eq!(st.pool_pages, 8);
            assert_eq!(st.logical_pages, 24);
            assert!(st.evictions > 0, "cross-slot evictions expected: {st:?}");
            assert!(st.writebacks > 0, "dirty writebacks expected: {st:?}");
            assert!(st.page_loads > 0);
            assert_eq!(
                st.streamed_layer_submits, 0,
                "all steps fit resident mode: {st:?}"
            );
            drop(r0);
            drop(r1);
            drop(shared);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn paged_gpu_streamed_parity_f16_and_int8() {
        if skip_paged_gpu_test("paged_gpu_streamed_parity_f16_and_int8") {
            return;
        }
        let (dir, gguf, cfg) = write_tiny_paged_model("streamed");
        for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
            let p0: Vec<u32> = (0..36).map(|i| (i * 7 + 1) % 64).collect();
            let p1: Vec<u32> = (0..20).map(|i| (i * 5 + 3) % 64).collect();
            let d0: Vec<u32> = (0..8).map(|i| (41 + i * 3) % 64).collect();
            let d1: Vec<u32> = (0..20).map(|i| (11 + i * 7) % 64).collect();
            let (pre0_ref, dec0_ref) = nonpaged_reference(&gguf, &cfg, kv_type, &p0, &d0);
            let (pre1_ref, dec1_ref) = nonpaged_reference(&gguf, &cfg, kv_type, &p1, &d1);
            let req = paging_req(&dir, 4, 4);
            let shared = new_test_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                kv_type,
                2,
                cfg.n_layer,
                Some(&req),
            );
            let mut r0 = shared.create_runner(0).unwrap();
            let mut r1 = shared.create_runner(1).unwrap();
            let pre0 = r0.prefill_tokens(&p0, 0, true).unwrap().unwrap();
            assert_logits_eq(&pre0, &pre0_ref, "streamed prefill slot0");
            let pre1 = r1.prefill_tokens(&p1, 0, true).unwrap().unwrap();
            assert_logits_eq(&pre1, &pre1_ref, "streamed prefill slot1");
            for i in 0..8 {
                let l0 = r0.forward_token(d0[i], p0.len() + i).unwrap().to_vec();
                assert_logits_eq(
                    &l0,
                    &dec0_ref[i],
                    &format!("streamed {kv_type:?} slot0 step {i}"),
                );
            }
            for i in 0..20 {
                let l1 = r1.forward_token(d1[i], p1.len() + i).unwrap().to_vec();
                assert_logits_eq(
                    &l1,
                    &dec1_ref[i],
                    &format!("streamed {kv_type:?} slot1 step {i}"),
                );
            }
            let st = shared.paged_stats().unwrap();
            assert_eq!(st.pool_pages, 4);
            assert!(
                st.streamed_layer_submits > 0,
                "streamed layer submits expected: {st:?}"
            );
            assert!(st.evictions > 0 && st.writebacks > 0, "{st:?}");
            drop(r0);
            drop(r1);
            drop(shared);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn paged_gpu_prefill_verify_rewind_parity() {
        if skip_paged_gpu_test("paged_gpu_prefill_verify_rewind_parity") {
            return;
        }
        let (dir, gguf, cfg) = write_tiny_paged_model("batch");
        let kv_type = KvCacheType::F16;
        let prompt: Vec<u32> = (0..40).map(|i| (i * 9 + 5) % 64).collect();
        let verify_toks: Vec<u32> = vec![7, 13, 21, 34, 55];
        let after_tok = 42u32;
        let ref_shared = new_test_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            kv_type,
            1,
            cfg.n_layer,
            None,
        );
        let mut reference = ref_shared.create_runner(0).unwrap();
        reference.long_prompt = Arc::new(Mutex::new(OnDemand::Failed));
        let ref_prefill = reference.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
        let ref_verify = reference.verify_tokens(&verify_toks, 40).unwrap();
        reference.rewind(43);
        let ref_after = reference.forward_token(after_tok, 43).unwrap().to_vec();

        let req = paging_req(&dir, 12, 4);
        let shared = new_test_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            kv_type,
            1,
            cfg.n_layer,
            Some(&req),
        );
        let mut runner = shared.create_runner(0).unwrap();
        let prefill = runner.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
        assert_logits_eq(&prefill, &ref_prefill, "paged multi-chunk prefill");
        let verify = runner.verify_tokens(&verify_toks, 40).unwrap();
        assert_eq!(verify.len(), verify_toks.len() * cfg.n_vocab);
        assert_logits_eq(&verify, &ref_verify, "paged verify_tokens rows");
        assert_eq!(runner.position(), 45);
        runner.rewind(43);
        let after = runner.forward_token(after_tok, 43).unwrap().to_vec();
        assert_logits_eq(&after, &ref_after, "decode after verify rewind");
        // Batch verify streamed path too (pool = pages_per_layer = 4):
        drop(runner);
        drop(shared);
        let req_stream = paging_req(&dir, 4, 4);
        let shared_s = new_test_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            kv_type,
            1,
            cfg.n_layer,
            Some(&req_stream),
        );
        let mut runner_s = shared_s.create_runner(0).unwrap();
        let prefill_s = runner_s.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
        assert_logits_eq(
            &prefill_s,
            &ref_prefill,
            "streamed paged multi-chunk prefill",
        );
        let verify_s = runner_s.verify_tokens(&verify_toks, 40).unwrap();
        assert_logits_eq(&verify_s, &ref_verify, "paged streamed verify");
        let st = shared_s.paged_stats().unwrap();
        assert!(st.streamed_layer_submits > 0, "{st:?}");
        drop(runner_s);
        drop(shared_s);
        // Capacity boundary on a fresh runner at pos == capacity.
        let req_cap = paging_req(&dir, 12, 4);
        let shared_cap = new_test_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            kv_type,
            1,
            cfg.n_layer,
            Some(&req_cap),
        );
        let mut runner_cap = shared_cap.create_runner(0).unwrap();
        let full: Vec<u32> = vec![1; 64];
        runner_cap.prefill_tokens(&full, 0, false).unwrap();
        assert_eq!(runner_cap.position(), 64);
        let err = runner_cap.verify_tokens(&[2], 64).unwrap_err();
        assert!(
            matches!(err, EngineError::ContextLengthExceeded { .. }),
            "{err}"
        );
        drop(runner_cap);
        drop(shared_cap);
        drop(reference);
        drop(ref_shared);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn paged_gpu_snapshot_restore_cross_parity() {
        if skip_paged_gpu_test("paged_gpu_snapshot_restore_cross_parity") {
            return;
        }
        let (dir, gguf, cfg) = write_tiny_paged_model("snapshot");
        for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
            let prompt: Vec<u32> = vec![3, 5, 7, 9, 11, 13];
            let decode: Vec<u32> = (0..10).map(|i| (19 + i * 3) % 64).collect();
            let cont: Vec<u32> = (0..4).map(|i| (47 + i * 5) % 64).collect();
            let ref_shared = new_test_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                kv_type,
                1,
                cfg.n_layer,
                None,
            );
            let mut reference = ref_shared.create_runner(0).unwrap();
            let _ = reference.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
            for (i, &t) in decode.iter().enumerate() {
                let _ = reference.forward_token(t, prompt.len() + i).unwrap();
            }
            assert_eq!(reference.position(), 16);
            let snap_ref = reference.snapshot_kv_prefix(16).unwrap();
            let mut cont_ref = Vec::new();
            for (i, &t) in cont.iter().enumerate() {
                cont_ref.push(reference.forward_token(t, 16 + i).unwrap().to_vec());
            }

            let req = paging_req(&dir, 8, 4);
            let shared = new_test_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                kv_type,
                1,
                cfg.n_layer,
                Some(&req),
            );
            let mut paged = shared.create_runner(0).unwrap();
            let _ = paged.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
            for (i, &t) in decode.iter().enumerate() {
                let _ = paged.forward_token(t, prompt.len() + i).unwrap();
            }
            assert_eq!(paged.position(), 16);
            let snap_paged = paged.snapshot_kv_prefix(16).unwrap();
            assert_eq!(
                snap_paged.len(),
                snap_ref.len(),
                "snapshot size {kv_type:?}"
            );
            assert_snapshots_eq(
                &snap_paged,
                &snap_ref,
                kv_type,
                "paged vs non-paged snapshot",
            );

            // paged snapshot -> non-paged restore -> continue
            reference.reset();
            reference.restore_kv_prefix(16, &snap_paged).unwrap();
            assert_eq!(reference.position(), 16);
            for (i, &t) in cont.iter().enumerate() {
                let l = reference.forward_token(t, 16 + i).unwrap().to_vec();
                assert_logits_eq(
                    &l,
                    &cont_ref[i],
                    &format!("nonpaged restore {kv_type:?} step {i}"),
                );
            }

            // non-paged snapshot -> paged restore -> continue (lazy disk reload)
            paged.reset();
            paged.restore_kv_prefix(16, &snap_ref).unwrap();
            assert_eq!(paged.position(), 16);
            assert_eq!(shared.paged_stats().unwrap().pages_resident, 0);
            for (i, &t) in cont.iter().enumerate() {
                let l = paged.forward_token(t, 16 + i).unwrap().to_vec();
                assert_logits_eq(
                    &l,
                    &cont_ref[i],
                    &format!("paged restore {kv_type:?} step {i}"),
                );
            }

            // paged snapshot -> fresh paged runner with tight pool -> continue
            drop(paged);
            drop(shared);
            let req_tight = paging_req(&dir, 4, 4);
            let shared_tight = new_test_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                kv_type,
                1,
                cfg.n_layer,
                Some(&req_tight),
            );
            let mut paged_tight = shared_tight.create_runner(0).unwrap();
            paged_tight.restore_kv_prefix(16, &snap_paged).unwrap();
            for (i, &t) in cont.iter().enumerate() {
                let l = paged_tight.forward_token(t, 16 + i).unwrap().to_vec();
                assert_logits_eq(
                    &l,
                    &cont_ref[i],
                    &format!("paged-tight restore {kv_type:?} step {i}"),
                );
            }
            drop(paged_tight);
            drop(shared_tight);
            drop(reference);
            drop(ref_shared);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn paged_gpu_hybrid_suffix_parity() {
        if skip_paged_gpu_test("paged_gpu_hybrid_suffix_parity") {
            return;
        }
        let (dir, gguf, cfg) = write_tiny_paged_model("hybrid");
        let kv_type = KvCacheType::F16;
        let gpu_layers = cfg.n_layer - 1; // first layer simulated CPU prefix
        let nonpaged = new_test_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            kv_type,
            1,
            gpu_layers,
            None,
        );
        let req = paging_req(&dir, 4, 4);
        let paged_shared = new_test_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            kv_type,
            1,
            gpu_layers,
            Some(&req),
        );
        let mut ref_runner = nonpaged.create_runner(0).unwrap();
        let mut paged_runner = paged_shared.create_runner(0).unwrap();
        for pos in 0..40usize {
            let hidden: Vec<f32> = (0..cfg.n_embd)
                .map(|i| (((pos * 7 + i * 3) % 19) as f32 - 9.0) * 0.05)
                .collect();
            let ref_logits = ref_runner
                .forward_from_hidden(&hidden, pos, true)
                .unwrap()
                .unwrap()
                .to_vec();
            let paged_logits = paged_runner
                .forward_from_hidden(&hidden, pos, true)
                .unwrap()
                .unwrap()
                .to_vec();
            assert_logits_eq(
                &paged_logits,
                &ref_logits,
                &format!("hybrid paged pos {pos}"),
            );
        }
        let st = paged_shared.paged_stats().unwrap();
        assert!(
            st.streamed_layer_submits > 0,
            "tight hybrid pool should stream: {st:?}"
        );
        assert!(st.evictions > 0 && st.writebacks > 0, "{st:?}");
        drop(paged_runner);
        drop(ref_runner);
        drop(paged_shared);
        drop(nonpaged);
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn logical_kv_limits_gated_by_paging() {
        let max_buffer = 256u64 * 1024 * 1024;
        let kv_bytes = 512u64 * 1024 * 1024;
        let kv_words = (kv_bytes / 4) as usize;
        assert!(check_logical_kv_limits(kv_words, kv_bytes, max_buffer, true).is_ok());
        let err = check_logical_kv_limits(kv_words, kv_bytes, max_buffer, false).unwrap_err();
        assert!(err.contains("above max buffer"), "{err}");

        // > 32-bit shader word addressing: paging skips the check while non-paged
        // still rejects.
        let too_many_words = u32::MAX as usize + 1;
        assert!(check_logical_kv_limits(too_many_words, 1024, max_buffer, true).is_ok());
        let err = check_logical_kv_limits(too_many_words, 1024, max_buffer, false).unwrap_err();
        assert!(err.contains("32-bit"), "{err}");
    }

    #[test]
    fn paged_gpu_large_page_aux_budget() {
        if skip_paged_gpu_test("paged_gpu_large_page_aux_budget") {
            return;
        }
        let (dir, gguf, cfg) = write_tiny_paged_model("bigpage");
        let req = KvPagingRequest {
            dir: dir.join("pages-big"),
            pool_mib: None,
            page_kib: Some(crate::kv_page::MAX_PAGE_KIB),
            pool_pages: Some(1),
        };
        // Tiny model f16: 256 B/position/layer; 16 MiB target with capacity
        // 65536 gives P=65536 -> one 16 MiB page per layer.
        let shared = GpuShared::new(
            &gguf,
            cfg.clone(),
            65536,
            GpuWeightFormat::F16,
            cfg.n_layer,
            KvCacheType::F16,
            1,
            Some(&req),
            0x1111_2222_3333_4444,
            0,
            None,
            crate::config::MoeFastPath::Off,
        )
        .unwrap();
        let paged = shared.paged.as_ref().unwrap();
        assert_eq!(paged.layout.page_bytes, 16 * 1024 * 1024);
        assert_eq!(paged.pages_per_layer, 1);
        assert_eq!(paged.pool_pages, 1);
        assert_eq!(paged.staging_slots, 1);
        assert_eq!(paged.readback_pages, 1);
        assert_eq!(paged.aux_bytes(), 32 * 1024 * 1024);
        drop(shared);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn paged_gpu_snapshot_partial_tail_asymmetric_dims() {
        if skip_paged_gpu_test("paged_gpu_snapshot_partial_tail_asymmetric_dims") {
            return;
        }
        let (dir, gguf, cfg) = write_tiny_paged_model_dims("asym", 32, 16);
        assert_eq!(cfg.key_len, 32);
        assert_eq!(cfg.value_len, 16);
        for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
            let prompt: Vec<u32> = (0..10).map(|i| (i * 7 + 3) % 64).collect();
            let decode: Vec<u32> = (0..30).map(|i| (13 + i * 5) % 64).collect();
            let cont: Vec<u32> = (0..6).map(|i| (41 + i * 3) % 64).collect();
            let total_rows = 40usize; // not a multiple of P (P=16 f16, P=32 int8)
            let p = cfg.key_len + cfg.value_len;

            let ref_shared = new_test_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                kv_type,
                1,
                cfg.n_layer,
                None,
            );
            let mut reference = ref_shared.create_runner(0).unwrap();
            let ref_prefill = reference.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
            let mut ref_decode = Vec::with_capacity(decode.len());
            for (i, &tok) in decode.iter().enumerate() {
                ref_decode.push(
                    reference
                        .forward_token(tok, prompt.len() + i)
                        .unwrap()
                        .to_vec(),
                );
            }
            assert_eq!(reference.position(), total_rows);
            let snap_ref = reference.snapshot_kv_prefix(total_rows).unwrap();
            let _ = p;
            let mut cont_ref = Vec::new();
            for (i, &tok) in cont.iter().enumerate() {
                cont_ref.push(
                    reference
                        .forward_token(tok, total_rows + i)
                        .unwrap()
                        .to_vec(),
                );
            }

            let req = paging_req(&dir, 12, 4);
            let shared = new_test_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                kv_type,
                1,
                cfg.n_layer,
                Some(&req),
            );
            let mut paged = shared.create_runner(0).unwrap();
            let prefill = paged.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
            assert_logits_eq(&prefill, &ref_prefill, &format!("asym {kv_type:?} prefill"));
            for (i, &tok) in decode.iter().enumerate() {
                let logits = paged.forward_token(tok, prompt.len() + i).unwrap().to_vec();
                assert_logits_eq(
                    &logits,
                    &ref_decode[i],
                    &format!("asym {kv_type:?} decode {i}"),
                );
            }
            assert_eq!(paged.position(), total_rows);
            let snap_paged = paged.snapshot_kv_prefix(total_rows).unwrap();
            assert_eq!(
                snap_paged.len(),
                snap_ref.len(),
                "asym {kv_type:?} snapshot size"
            );
            assert_snapshots_eq(
                &snap_paged,
                &snap_ref,
                kv_type,
                "asym partial-tail snapshot",
            );

            // Restore the partial-tail snapshot into the paged runner and continue.
            paged.reset();
            assert_eq!(paged.position(), 0);
            paged.restore_kv_prefix(total_rows, &snap_paged).unwrap();
            assert_eq!(paged.position(), total_rows);
            for (i, &tok) in cont.iter().enumerate() {
                let logits = paged.forward_token(tok, total_rows + i).unwrap().to_vec();
                assert_logits_eq(
                    &logits,
                    &cont_ref[i],
                    &format!("asym {kv_type:?} restore continuation {i}"),
                );
            }
            drop(paged);
            drop(shared);
            drop(reference);
            drop(ref_shared);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn paged_gpu_restore_write_failure_resets_runner() {
        if skip_paged_gpu_test("paged_gpu_restore_write_failure_resets_runner") {
            return;
        }
        let (dir, gguf, cfg) = write_tiny_paged_model("restorefail");
        let prompt: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % 64).collect();
        let decode: Vec<u32> = (0..8).map(|i| (9 + i * 3) % 64).collect();
        let cont: Vec<u32> = (0..4).map(|i| (47 + i * 7) % 64).collect();
        let total_rows = 20usize;

        let ref_shared = new_test_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            KvCacheType::Int8,
            1,
            cfg.n_layer,
            None,
        );
        let mut reference = ref_shared.create_runner(0).unwrap();
        let ref_prefill = reference.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
        let mut ref_decode = Vec::new();
        for (i, &tok) in decode.iter().enumerate() {
            ref_decode.push(
                reference
                    .forward_token(tok, prompt.len() + i)
                    .unwrap()
                    .to_vec(),
            );
        }
        let snap_ref = reference.snapshot_kv_prefix(total_rows).unwrap();
        let mut cont_ref = Vec::new();
        for (i, &tok) in cont.iter().enumerate() {
            cont_ref.push(
                reference
                    .forward_token(tok, total_rows + i)
                    .unwrap()
                    .to_vec(),
            );
        }

        let req = paging_req(&dir, 12, 4);
        let shared = new_test_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            KvCacheType::Int8,
            1,
            cfg.n_layer,
            Some(&req),
        );
        let mut paged = shared.create_runner(0).unwrap();
        let _ = paged.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
        for (i, &tok) in decode.iter().enumerate() {
            let _ = paged.forward_token(tok, prompt.len() + i).unwrap();
        }
        let snap_paged = paged.snapshot_kv_prefix(total_rows).unwrap();
        assert_snapshots_eq(&snap_paged, &snap_ref, KvCacheType::Int8, "snapshot");

        // Inject a container write failure on layer 1 (after layer 0's pages
        // were written): slot is fully invalidated, layer-0 bytes reached the
        // container, and the runner position resets to 0.
        let layout = shared.paged.as_ref().unwrap().layout;
        let data_path = shared.paged.as_ref().unwrap().data_path.clone();
        let p = layout.positions_per_page as usize;
        let pages_used = (total_rows - 1) / p + 1;
        let layer_bytes = layout.canonical_layer_bytes(total_rows).unwrap();
        let page_bytes = layout.page_bytes as usize;
        let stats_before = shared.paged_stats().unwrap();
        assert!(shared.set_test_paged_restore_failure(Some(1)));
        let err = paged
            .restore_kv_prefix_checked(total_rows, &snap_paged)
            .unwrap_err();
        assert!(err.slot_invalidated);
        assert!(format!("{}", err.error).contains("injected KV restore write failure"));
        assert_eq!(
            paged.position(),
            0,
            "failed paged restore must reset runner pos"
        );
        let stats_after = shared.paged_stats().unwrap();
        assert!(
            !stats_after.poisoned,
            "restore write failure is not a poison"
        );
        assert_eq!(
            stats_after.pages_resident, 0,
            "failed restore must leave no resident pages for the slot"
        );
        assert_eq!(
            stats_after.bytes_written,
            stats_before.bytes_written + (pages_used * page_bytes) as u64,
            "layer 0 pages must have been written before layer 1 failed"
        );
        let container = std::fs::read(&data_path).unwrap();
        let layer0 = &snap_paged[..layer_bytes];
        for page in 0..pages_used {
            let mut expected = vec![0u8; page_bytes];
            layout.gather_page_from_canonical(page as u32, total_rows, layer0, &mut expected);
            let off = page * page_bytes;
            assert_eq!(
                &container[off..off + page_bytes],
                &expected[..],
                "layer 0 page {page} bytes must be present in the container"
            );
        }
        assert!(shared.set_test_paged_restore_failure(None));

        // Recompute from scratch (pos 0) is correct bit-exact.
        let prefill = paged.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
        assert_logits_eq(
            &prefill,
            &ref_prefill,
            "recompute after failed restore prefill",
        );
        for (i, &tok) in decode.iter().enumerate() {
            let logits = paged.forward_token(tok, prompt.len() + i).unwrap().to_vec();
            assert_logits_eq(&logits, &ref_decode[i], &format!("recompute decode {i}"));
        }

        // Retry restore succeeds; validation errors leave pos unchanged.
        paged.reset();
        paged
            .restore_kv_prefix_checked(total_rows, &snap_paged)
            .unwrap();
        assert_eq!(paged.position(), total_rows);
        let err = paged
            .restore_kv_prefix_checked(total_rows, &snap_paged[..snap_paged.len() - 8])
            .unwrap_err();
        assert!(
            !err.slot_invalidated,
            "validation error must not invalidate slot"
        );
        assert_eq!(
            paged.position(),
            total_rows,
            "validation error leaves pos untouched"
        );
        for (i, &tok) in cont.iter().enumerate() {
            let logits = paged.forward_token(tok, total_rows + i).unwrap().to_vec();
            assert_logits_eq(&logits, &cont_ref[i], &format!("restore continuation {i}"));
        }
        drop(paged);
        drop(shared);
        drop(reference);
        drop(ref_shared);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn paged_gpu_poison_and_nonblocking_stats() {
        if skip_paged_gpu_test("paged_gpu_poison_and_nonblocking_stats") {
            return;
        }
        let (dir, gguf, cfg) = write_tiny_paged_model("poison");
        let req = paging_req(&dir, 12, 4);
        let shared = new_test_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            Some(&req),
        );
        let paged = shared.paged.as_ref().unwrap();
        let data_path = paged.data_path.clone();
        let meta_path = paged.meta_path.clone();

        // Cached stats are readable without blocking while the paged lock is
        // held by the same thread (a blocking lock here would deadlock).
        let mut lock = paged.lock();
        lock.note_streamed_submit();
        let st = shared.paged_stats().unwrap();
        assert_eq!(st.streamed_layer_submits, 1);
        assert!(!st.poisoned);
        drop(lock);

        // A panic while holding a paged lock (publish-phase unwind) poisons
        // the manager before the mutex unwinds; stats surface it and further
        // operations fail with a clear error.
        paged.test_panic_inside_lock();
        let st = shared.paged_stats().unwrap();
        assert!(st.poisoned, "poisoned flag must be surfaced in stats");
        assert!(
            st.last_error.as_deref().unwrap_or("").contains("panicked"),
            "unexpected last_error: {:?}",
            st.last_error
        );
        let mut lock = paged.lock();
        let err = lock
            .ensure_layer(&shared.device, &shared.queue, 0, 0, 0)
            .unwrap_err();
        assert!(format!("{err}").contains("failed earlier"), "{err}");
        drop(lock);
        let st2 = shared.paged_stats().unwrap();
        assert!(st2.poisoned);
        // Default Drop cleanup removes the per-process container files.
        assert!(data_path.exists() && meta_path.exists());
        drop(shared);
        assert!(
            !data_path.exists() && !meta_path.exists(),
            "PagedKv drop must remove data/meta container files"
        );

        // A raw mutex poison (without a PagedLock guard Drop) is detected by
        // stats()/lock() through TryLockError::Poisoned and marks the manager.
        let req2 = paging_req(&dir, 12, 4);
        let shared2 = new_test_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            Some(&req2),
        );
        let paged2 = shared2.paged.as_ref().unwrap();
        paged2.test_poison_io_mutex();
        let st = shared2.paged_stats().unwrap();
        assert!(st.poisoned);
        assert!(st.last_error.as_deref().unwrap_or("").contains("poisoned"));
        let mut lock = paged2.lock();
        let err = lock
            .ensure_layer(&shared2.device, &shared2.queue, 0, 0, 0)
            .unwrap_err();
        assert!(format!("{err}").contains("failed earlier"), "{err}");
        drop(lock);
        drop(shared2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn adapter_filter_matches_case_insensitively_and_accepts_empty() {
        assert!(adapter_name_matches_filter("NVIDIA GeForce RTX 4080", ""));
        assert!(adapter_name_matches_filter(
            "NVIDIA GeForce RTX 4080",
            "  rtx 4080 "
        ));
        assert!(!adapter_name_matches_filter(
            "NVIDIA GeForce RTX 4080",
            "__no_such_adapter__"
        ));
    }
}
