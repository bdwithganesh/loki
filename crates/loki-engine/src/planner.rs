//! VRAM budget planner for automatic GPU layer offload (`--gpu-layers auto`).
//!
//! wgpu does not expose the physical VRAM size of an adapter, so the planner
//! works against an explicit budget (`--vram-budget-mib`, default
//! [`DEFAULT_VRAM_BUDGET_MIB`]). The estimate mirrors what the GPU backend
//! allocates:
//!
//! * uploaded weight buffers: per-layer matrices of the GPU-resident suffix,
//!   the output head (always on the GPU when at least one layer is offloaded),
//!   and `token_embd.weight` when full offload needs it for embeddings;
//! * 1-D aux vectors (norms, biases, RoPE frequencies), using the full-model
//!   sum as a conservative upper bound, plus the shared MoE IQ lookup-table
//!   buffer once per GPU MoE context ([`MOE_RAW_TABLES_BYTES`]);
//! * per-slot KV caches for the GPU-resident layers in the selected KV format;
//! * per-slot activation/staging scratch (plus the batched-prefill scratch
//!   when all layers are on the GPU);
//! * a safety margin ([`VRAM_HEADROOM_PERCENT`]) for allocator/driver overhead.
//!
//! All math lives in [`plan_from_components`] so it can be tested with
//! synthetic sizes without a GPU or a GGUF file.

use loki_gguf::{GgmlType, GgufFile, TensorInfo};

use crate::config::{GpuWeightFormat, KvCacheType, ModelConfig, MoeExpertFormat};
use crate::moe_cache::{ExpertSlotLayout, ExpertStorageMode, MOE_RAW_TABLES_BYTES};
use crate::weights::layer_flags;
use crate::EngineError;

/// Default VRAM budget for `--gpu-layers auto` when `--vram-budget-mib` is not
/// given (12 GiB, a safe fit for a 16 GB card after display/driver use).
pub const DEFAULT_VRAM_BUDGET_MIB: u64 = 12288;
/// Safety margin added on top of the estimated allocations.
pub const VRAM_HEADROOM_PERCENT: u64 = 10;
/// Tokens per batched GPU prefill chunk (matches `gpu.rs`).
pub const GPU_BATCH_TOKENS: usize = 32;
/// Maximum speculative verification rows staged in one batch readback
/// (matches `VERIFY_MAX` in `gpu.rs`).
pub const GPU_VERIFY_ROWS: usize = 8;
/// Maximum expert groups dispatched in one uniform-arena wave (matches
/// `MOE_WAVE_GROUP_CAP` in `gpu_moe.rs`).
pub const MOE_WAVE_GROUP_CAP: usize = 64;
/// Largest device `min_uniform_buffer_offset_alignment` (and therefore largest
/// MoE/batch parameter stride) accepted by the planner/model runtime. wgpu's
/// default is 256; 4096 covers devices reporting larger alignments while
/// keeping the planner's scratch bound honest. `GpuMoe::new` rejects devices
/// above this bound with a clear error.
pub const MAX_UNIFORM_ALIGNMENT_BYTES: usize = 4096;
/// Per-buffer allocation alignment assumed by the estimate.
const BUFFER_ALIGNMENT: u64 = 256;
/// Bytes in one MiB.
pub const MIB: u64 = 1024 * 1024;

/// Upper bound for one runner's MoE uniform parameter arena:
/// `MAX_UNIFORM_ALIGNMENT_BYTES * (2 * MOE_WAVE_GROUP_CAP + 1)`.
pub(crate) fn moe_params_arena_bytes_upper() -> u64 {
    (MAX_UNIFORM_ALIGNMENT_BYTES as u64).saturating_mul((2 * MOE_WAVE_GROUP_CAP + 1) as u64)
}

/// Upper bound for one runner's fast-path parameter buffer (Phase 2B-2
/// complete layer-aligned and Phase 2C-1 layer-pinned partial plans):
/// `(1 + 5 * gpu_layers) * MAX_UNIFORM_ALIGNMENT_BYTES` (route block plus
/// gate_up/down/combine blocks per GPU layer at the max supported stride).
/// Partial pinned plans allocate the same capacity and fill only the pinned
/// prefix blocks; pinning adds no buffers and no planner VRAM math.
pub(crate) fn moe_fast_params_bytes_upper(gpu_layers: usize) -> u64 {
    (1u64.saturating_add(5u64.saturating_mul(gpu_layers as u64)))
        .saturating_mul(MAX_UNIFORM_ALIGNMENT_BYTES as u64)
}

const LAYER_WEIGHT_SUFFIXES: [&str; 7] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];
/// GPU-resident weights per MoE layer: attention projections plus the router
/// (`ffn_gate_inp.weight`); expert tensors live in the expert cache pool.
const MOE_LAYER_WEIGHT_SUFFIXES: [&str; 5] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate_inp.weight",
];

fn align_up(n: u64, align: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    n.saturating_add(align - 1) / align * align
}

/// Convert a MiB budget to bytes, rejecting zero and overflowing values.
pub fn budget_bytes_from_mib(mib: u64) -> Result<u64, EngineError> {
    if mib == 0 {
        return Err(EngineError::Inference(
            "VRAM budget must be positive (got 0 MiB); pass --vram-budget-mib N with N >= 1".into(),
        ));
    }
    mib.checked_mul(MIB)
        .ok_or_else(|| EngineError::Inference(format!("VRAM budget {mib} MiB is too large")))
}

/// Name of a weight type in the shaders, see `weights.wgsl`.
pub(crate) fn weight_kind(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::F32 => "f32",
        GgmlType::Q8_0 => "q8_0",
        GgmlType::Q4_0 => "q4_0",
        GgmlType::Q4_1 => "q4_1",
        GgmlType::Q5_0 => "q5_0",
        GgmlType::Q5_1 => "q5_1",
        GgmlType::Q2_K => "q2k",
        GgmlType::Q3_K => "q3k",
        GgmlType::Q4_K => "q4k",
        GgmlType::Q5_K => "q5k",
        GgmlType::Q6_K => "q6k",
        GgmlType::IQ4_XS => "iq4_xs",
        GgmlType::IQ4_NL => "iq4_nl",
        GgmlType::IQ3_S => "iq3_s",
        GgmlType::IQ3_XXS => "iq3_xxs",
        GgmlType::IQ2_XXS => "iq2_xxs",
        GgmlType::IQ2_XS => "iq2_xs",
        GgmlType::IQ2_S => "iq2_s",
        GgmlType::IQ1_M => "iq1_m",
        GgmlType::IQ1_S => "iq1_s",
        GgmlType::Q2_0 => "q2_0",
        _ => return None,
    })
}

/// What a matrix of a standard model becomes in video memory: the name of its kind of
/// weights in the shaders, and the bytes.
pub(crate) fn gpu_storage(
    info: &TensorInfo,
    format: GpuWeightFormat,
) -> Result<(&'static str, u64), EngineError> {
    let ty = info.ty;
    let quantized = weight_kind(ty).filter(|_| ty != GgmlType::F32);
    Ok(match (format, quantized) {
        (GpuWeightFormat::Auto, Some(kind)) => (kind, align_up(info.byte_len, BUFFER_ALIGNMENT)),
        (GpuWeightFormat::Auto | GpuWeightFormat::F16, _) => {
            ("f16", tensor_gpu_bytes(info, GpuWeightFormat::F16)?)
        }
        (GpuWeightFormat::F32, _) => ("f32", tensor_gpu_bytes(info, format)?),
        (GpuWeightFormat::Q8_0, _) => ("q8_gpu", tensor_gpu_bytes(info, format)?),
    })
}

/// [`GpuWeightFormat::Auto`] stays if the kernels for the formats of the file fit the
/// model and it has quantized matrices.
pub(crate) fn resolve_gpu_weights(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    format: GpuWeightFormat,
) -> GpuWeightFormat {
    if format != GpuWeightFormat::Auto {
        return format;
    }
    let widths = [cfg.n_embd, cfg.o_dim(), cfg.n_ff];
    let heads = [cfg.q_dim(), cfg.kv_dim(), cfg.n_head_kv * cfg.value_len];
    let fits = !cfg.is_moe()
        && widths.iter().all(|width| width % 64 == 0)
        && heads.iter().all(|rows| rows % 4 == 0);
    let quantized = |info: &TensorInfo| {
        info.dims.len() == 2 && info.ty != GgmlType::F32 && weight_kind(info.ty).is_some()
    };
    if fits && gguf.tensors().iter().any(quantized) {
        GpuWeightFormat::Auto
    } else {
        GpuWeightFormat::F16
    }
}

/// GPU storage bytes for one uploaded weight matrix in `format`.
///
/// Mirrors the upload paths in `gpu.rs`: f16 packs pairs (2 bytes/value), f32
/// stores 4 bytes/value, q8_0 stores 36 bytes per 32-value block (32 int8
/// bytes + one f32 scale, 9 bits/value). Each buffer is rounded up to
/// [`BUFFER_ALIGNMENT`] to account for GPU allocator alignment.
pub fn tensor_gpu_bytes(info: &TensorInfo, format: GpuWeightFormat) -> Result<u64, EngineError> {
    let numel = info.numel;
    let cols = *info.dims.first().ok_or_else(|| {
        EngineError::Inference(format!("tensor '{}' has no dimensions", info.name))
    })?;
    let raw = match format {
        GpuWeightFormat::Auto => return Ok(gpu_storage(info, format)?.1),
        GpuWeightFormat::F32 => numel.checked_mul(4),
        GpuWeightFormat::F16 => {
            if cols % 2 != 0 {
                return Err(EngineError::Inference(format!(
                    "GPU f16 weights require even matrix widths, but '{}' has {cols} columns; use --gpu-weights f32 or q8_0",
                    info.name
                )));
            }
            numel.checked_mul(2)
        }
        GpuWeightFormat::Q8_0 => {
            if cols % 32 != 0 {
                return Err(EngineError::Inference(format!(
                    "GPU q8_0 weights require matrix widths divisible by 32, but '{}' has {cols} columns; use --gpu-weights f16 or f32",
                    info.name
                )));
            }
            if numel % 32 != 0 {
                return Err(EngineError::Inference(format!(
                    "GPU q8_0 weights require block-aligned tensors, but '{}' has {numel} values",
                    info.name
                )));
            }
            (numel / 32).checked_mul(36)
        }
    }
    .ok_or_else(|| EngineError::Inference(format!("tensor '{}' GPU size overflow", info.name)))?;
    Ok(align_up(raw, BUFFER_ALIGNMENT))
}

/// Inputs to the pure planner. Synthetic tests build this directly; real
/// models use [`plan_gpu_layers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPlanInput {
    pub n_layer: usize,
    /// GPU weight bytes for each transformer layer (index 0 = layer 0).
    pub layer_weight_bytes: Vec<u64>,
    /// Output head matrix bytes (uploaded whenever at least one layer is on GPU).
    pub head_weight_bytes: u64,
    /// Extra token-embedding bytes uploaded only for full (all-layer) offload.
    pub embed_weight_bytes: u64,
    pub aux_bytes: u64,
    /// KV cache bytes for one GPU layer, one slot, at the requested capacity.
    pub kv_bytes_per_layer_per_slot: u64,
    pub slots: usize,
    pub decode_scratch_per_slot: u64,
    /// Extra batched-prefill scratch per slot, added only for full offload.
    pub batch_scratch_per_slot: u64,
    pub budget_bytes: u64,
    pub headroom_percent: u64,
    pub kv_type: KvCacheType,
    pub weight_format: GpuWeightFormat,
}

/// Chosen plan plus its memory breakdown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPlan {
    /// Number of GPU layers (`0..=total_layers`); the last `gpu_layers` layers
    /// plus the output head run on the GPU.
    pub gpu_layers: usize,
    pub total_layers: usize,
    pub budget_bytes: u64,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub aux_bytes: u64,
    pub headroom_bytes: u64,
    pub total_bytes: u64,
    pub headroom_percent: u64,
    pub slots: usize,
    /// Estimated total for `gpu_layers + 1`, when that candidate did not fit.
    pub next_total_bytes: Option<u64>,
    pub kv_type: KvCacheType,
    pub weight_format: GpuWeightFormat,
    /// Expert-cache pool reserve included in `total_bytes` for cache-aware MoE
    /// plans (`None` for dense plans or Auto plans that chose 0 GPU layers).
    /// This is the pool-only budget; the mapped upload ring is additional.
    pub moe_cache_bytes: Option<u64>,
    /// Upload-ring slot count budgeted for the MoE pool (`min(pool_slots, 8)`).
    pub moe_upload_ring_slots: Option<u32>,
    /// Upload-ring byte reserve included in `total_bytes`
    /// (`moe_upload_ring_slots * slot_bytes`).
    pub moe_upload_ring_bytes: Option<u64>,
    /// Resolved MoE expert storage mode (packed GPU format or raw GGML types),
    /// carried from `plan_moe_gpu_layers_with_format` to GPU initialization.
    pub moe_storage: Option<ExpertStorageMode>,
}

impl GpuPlan {
    pub fn fits(&self) -> bool {
        self.total_bytes <= self.budget_bytes
    }

    fn mib(bytes: u64) -> String {
        if bytes >= MIB {
            format!("{:.1} MiB", bytes as f64 / MIB as f64)
        } else if bytes >= 1024 {
            format!("{:.1} KiB", bytes as f64 / 1024.0)
        } else {
            format!("{bytes} B")
        }
    }

    /// Breakdown without the `auto GPU plan:` prefix.
    pub fn breakdown(&self) -> String {
        let mut s = format!(
            "{}/{} layers on GPU (weights {}, kv {} {}, scratch {}, aux {}, headroom {}% {} = {} of {} budget, {} slots, {} weights)",
            self.gpu_layers,
            self.total_layers,
            Self::mib(self.weights_bytes),
            Self::mib(self.kv_bytes),
            self.kv_type,
            Self::mib(self.scratch_bytes),
            Self::mib(self.aux_bytes),
            self.headroom_percent,
            Self::mib(self.headroom_bytes),
            Self::mib(self.total_bytes),
            Self::mib(self.budget_bytes),
            self.slots,
            self.weight_format,
        );
        if let Some(cache) = self.moe_cache_bytes {
            s.push_str(&format!(", moe cache {}", Self::mib(cache)));
        }
        if let Some(ring_bytes) = self.moe_upload_ring_bytes {
            let slots = self.moe_upload_ring_slots.unwrap_or(0);
            s.push_str(&format!(
                ", moe upload ring {slots} slots ({})",
                Self::mib(ring_bytes)
            ));
        }
        if let Some(ExpertStorageMode::Raw(kind)) = self.moe_storage {
            s.push_str(&format!(", moe experts raw {}", kind.label()));
        }
        if let Some(next) = self.next_total_bytes {
            s.push_str(&format!(
                "; {} layer(s) would need {}",
                self.gpu_layers + 1,
                Self::mib(next)
            ));
        }
        s
    }

    /// One-line human-readable breakdown for startup logs / backend labels.
    pub fn summary(&self) -> String {
        format!("auto GPU plan: {}", self.breakdown())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CandidateTotals {
    weights: u64,
    kv: u64,
    scratch: u64,
    aux: u64,
    headroom: u64,
    total: u64,
}

fn candidate_totals(input: &GpuPlanInput, n: usize) -> CandidateTotals {
    if n == 0 {
        return CandidateTotals::default();
    }
    let slots = input.slots.max(1) as u64;
    let layer_sum = input.layer_weight_bytes[input.n_layer - n..]
        .iter()
        .fold(0u64, |acc, &b| acc.saturating_add(b));
    let mut weights = input.head_weight_bytes.saturating_add(layer_sum);
    if n == input.n_layer {
        weights = weights.saturating_add(input.embed_weight_bytes);
    }
    let aux = input.aux_bytes;
    let kv = input
        .kv_bytes_per_layer_per_slot
        .saturating_mul(n as u64)
        .saturating_mul(slots);
    let mut scratch = input.decode_scratch_per_slot.saturating_mul(slots);
    if n == input.n_layer {
        scratch = scratch.saturating_add(input.batch_scratch_per_slot.saturating_mul(slots));
    }
    let subtotal = weights
        .saturating_add(aux)
        .saturating_add(kv)
        .saturating_add(scratch);
    let headroom = moe_headroom_bytes(subtotal, input.headroom_percent);
    CandidateTotals {
        weights,
        kv,
        scratch,
        aux,
        headroom,
        total: subtotal.saturating_add(headroom),
    }
}

/// Safety headroom bytes (`ceil(subtotal * percent / 100)`).
fn moe_headroom_bytes(subtotal: u64, percent: u64) -> u64 {
    if percent == 0 {
        return 0;
    }
    let raw = (subtotal as u128)
        .saturating_mul(percent as u128)
        .saturating_add(99)
        / 100;
    raw.min(u64::MAX as u128) as u64
}

fn dense_subtotal(totals: &CandidateTotals) -> u64 {
    totals
        .weights
        .saturating_add(totals.kv)
        .saturating_add(totals.scratch)
        .saturating_add(totals.aux)
}

fn validate_plan_input(input: &GpuPlanInput, what: &str) -> Result<(), EngineError> {
    if input.budget_bytes == 0 {
        return Err(EngineError::Inference(
            "VRAM budget must be positive (got 0 bytes)".into(),
        ));
    }
    if input.n_layer == 0 {
        return Err(EngineError::Inference(format!(
            "{what} requires a model with at least one layer"
        )));
    }
    if input.layer_weight_bytes.len() != input.n_layer {
        return Err(EngineError::Inference(format!(
            "{what} expected {} per-layer weight sizes, got {}",
            input.n_layer,
            input.layer_weight_bytes.len()
        )));
    }
    if input.slots == 0 {
        return Err(EngineError::Inference(format!(
            "{what} requires at least one slot"
        )));
    }
    Ok(())
}

/// Estimated total bytes for a candidate with `n` GPU layers.
pub fn plan_total_for(input: &GpuPlanInput, n: usize) -> u64 {
    candidate_totals(input, n.min(input.n_layer)).total
}

/// Choose the largest `n` in `0..=n_layer` whose estimated total fits the
/// budget. `n == 0` always fits a positive budget (pure CPU).
pub fn plan_from_components(input: &GpuPlanInput) -> Result<GpuPlan, EngineError> {
    validate_plan_input(input, "GPU layer planner")?;

    let mut chosen = 0usize;
    let mut chosen_totals = CandidateTotals::default();
    for n in 1..=input.n_layer {
        let totals = candidate_totals(input, n);
        if totals.total <= input.budget_bytes {
            chosen = n;
            chosen_totals = totals;
        }
    }
    let next_total_bytes = if chosen < input.n_layer {
        Some(candidate_totals(input, chosen + 1).total)
    } else {
        None
    };
    Ok(GpuPlan {
        gpu_layers: chosen,
        total_layers: input.n_layer,
        budget_bytes: input.budget_bytes,
        weights_bytes: chosen_totals.weights,
        kv_bytes: chosen_totals.kv,
        scratch_bytes: chosen_totals.scratch,
        aux_bytes: chosen_totals.aux,
        headroom_bytes: chosen_totals.headroom,
        total_bytes: chosen_totals.total,
        headroom_percent: input.headroom_percent,
        slots: input.slots,
        next_total_bytes,
        kv_type: input.kv_type,
        weight_format: input.weight_format,
        moe_cache_bytes: None,
        moe_upload_ring_slots: None,
        moe_upload_ring_bytes: None,
        moe_storage: None,
    })
}

fn estimate_aux_bytes(gguf: &GgufFile, cfg: &ModelConfig) -> u64 {
    let e = cfg.n_embd as u64;
    let mut floats: u64 = 0;
    for l in 0..cfg.n_layer {
        let flags = layer_flags(gguf, l, cfg);
        floats += 2 * e; // attn_norm + ffn_norm
        if flags.q_bias {
            floats += cfg.q_dim() as u64;
        }
        if flags.k_bias {
            floats += (cfg.n_head_kv * cfg.key_len) as u64;
        }
        if flags.v_bias {
            floats += (cfg.n_head_kv * cfg.value_len) as u64;
        }
        if flags.o_bias {
            floats += e;
        }
        if flags.q_norm {
            floats += cfg.key_len as u64;
        }
        if flags.k_norm {
            floats += cfg.key_len as u64;
        }
    }
    floats = floats.saturating_add(e); // output_norm
    floats = floats.saturating_add((cfg.rope_dim / 2) as u64); // rope freqs
                                                               // aux buffer, dummy weight, and small uniform/bind-group overhead.
    align_up(floats.saturating_mul(4), BUFFER_ALIGNMENT).saturating_add(BUFFER_ALIGNMENT)
}

fn build_input(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    kv_type: KvCacheType,
    budget_bytes: u64,
) -> Result<GpuPlanInput, EngineError> {
    if capacity == 0 {
        return Err(EngineError::Inference(
            "KV cache capacity must be positive".into(),
        ));
    }
    let weight_format = resolve_gpu_weights(gguf, cfg, weight_format);
    let e = cfg.n_embd as u64;
    let q_dim = cfg.q_dim() as u64;
    let kv_dim = cfg.kv_dim() as u64;
    let v_dim = (cfg.n_head_kv * cfg.value_len) as u64;
    let o_dim = cfg.o_dim() as u64;
    let ff = cfg.n_ff.max(cfg.n_ff_expert) as u64;
    let ffe = cfg.n_ff_expert as u64;
    let vocab = cfg.n_vocab as u64;
    let n_head = cfg.n_head as u64;

    let mut layer_weight_bytes = Vec::with_capacity(cfg.n_layer);
    for l in 0..cfg.n_layer {
        let mut sum = 0u64;
        if cfg.is_moe() {
            for suffix in MOE_LAYER_WEIGHT_SUFFIXES {
                let name = format!("blk.{l}.{suffix}");
                let info = gguf
                    .tensor(&name)
                    .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
                sum = sum.saturating_add(tensor_gpu_bytes(info, weight_format)?);
            }
        } else {
            for suffix in LAYER_WEIGHT_SUFFIXES {
                let name = format!("blk.{l}.{suffix}");
                let info = gguf
                    .tensor(&name)
                    .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
                sum = sum.saturating_add(tensor_gpu_bytes(info, weight_format)?);
            }
        }
        layer_weight_bytes.push(sum);
    }
    let output_info = gguf.tensor("output.weight");
    let has_output = output_info.is_some();
    let embed_info = gguf
        .tensor("token_embd.weight")
        .ok_or_else(|| EngineError::MissingTensor("token_embd.weight".into()))?;
    let head_weight_bytes = if let Some(info) = output_info {
        tensor_gpu_bytes(info, weight_format)?
    } else {
        tensor_gpu_bytes(embed_info, weight_format)?
    };
    // When the head is tied to token_embd it is already uploaded; when an
    // untied output.weight exists, token_embd is only uploaded for full offload.
    let embed_weight_bytes = if has_output {
        tensor_gpu_bytes(embed_info, weight_format)?
    } else {
        0
    };

    let kv_one_layer =
        cfg.kv_cache_bytes(capacity, 1, kv_type)
            .ok_or_else(|| EngineError::Inference("KV cache size overflow".into()))? as u64;

    let scores_floats = n_head
        .checked_mul(capacity as u64)
        .ok_or_else(|| EngineError::Inference("attention score estimate overflow".into()))?;
    // Decode ActLayout: x, norm, attn_out and ffn_out are four `n_embd` regions.
    let mut decode_floats = e
        .saturating_mul(4)
        .saturating_add(q_dim)
        .saturating_add(kv_dim)
        .saturating_add(v_dim)
        .saturating_add(o_dim)
        .saturating_add(ff)
        .saturating_add(vocab)
        .saturating_add(scores_floats);
    if cfg.is_moe() {
        // `ActLayout.router` region (n_expert logits).
        decode_floats = decode_floats.saturating_add(cfg.n_expert as u64);
    }
    // Per-runner staging holds up to `VERIFY_MAX` vocabulary rows.
    let staging_bytes = vocab
        .saturating_mul(4)
        .saturating_mul(GPU_VERIFY_ROWS as u64);
    // Decode act buffer + staging + state/uniform params.
    let mut decode_scratch_per_slot = decode_floats
        .saturating_mul(4)
        .saturating_add(staging_bytes)
        .saturating_add(512);
    if cfg.is_moe() {
        // Per-runner MoE routing/activation scratch: route words (token ids,
        // pair map, weights), expert activations `moe_act` + `moe_tmp` over
        // `pairs_cap = GPU_BATCH_TOKENS * topk`, the router readback staging
        // buffer, and the worst-case uniform parameter arena bound.
        let ne = cfg.n_expert as u64;
        // Runtime runner scratch uses `n_expert_used.min(n_expert).max(1)`
        // pairs even if a config sets `n_expert_used == 0`; mirror that.
        let topk = cfg.n_expert_used.min(cfg.n_expert).max(1) as u64;
        let pairs = (GPU_BATCH_TOKENS as u64).saturating_mul(topk);
        // Phase 2B-2 route buffer has 4 sections (experts | pair_of | weights |
        // token_ids); the host path uses the first 3.
        let route_bytes = pairs.saturating_mul(4).saturating_mul(4);
        let moe_act_bytes = pairs.saturating_mul(ffe).saturating_mul(4);
        let moe_tmp_bytes = pairs.saturating_mul(e).saturating_mul(4);
        let router_staging_bytes = (GPU_BATCH_TOKENS as u64)
            .saturating_mul(ne)
            .saturating_mul(4);
        // Fast-path per-runner uniform buffer: route block plus 5 blocks per
        // GPU layer (bounded by n_layer) at the max supported stride. Covers
        // both complete layer-aligned (Phase 2B-2) and layer-pinned partial
        // (Phase 2C-1) plans; partial plans fill only the pinned prefix blocks.
        let fast_params_bytes = moe_fast_params_bytes_upper(cfg.n_layer);
        decode_scratch_per_slot = decode_scratch_per_slot
            .saturating_add(route_bytes)
            .saturating_add(moe_act_bytes)
            .saturating_add(moe_tmp_bytes)
            .saturating_add(router_staging_bytes)
            .saturating_add(moe_params_arena_bytes_upper())
            .saturating_add(fast_params_bytes);
    }

    // Batched prefill scratch (only allocated when first_layer == 0).
    let mut batch_floats = (GPU_BATCH_TOKENS as u64).saturating_mul(
        e.saturating_mul(4)
            .saturating_add(q_dim)
            .saturating_add(kv_dim)
            .saturating_add(v_dim)
            .saturating_add(o_dim)
            .saturating_add(ff),
    );
    if cfg.is_moe() {
        // `BatchLayout.router`: `[BATCH_MAX, n_expert]` logits.
        batch_floats = batch_floats
            .saturating_add((GPU_BATCH_TOKENS as u64).saturating_mul(cfg.n_expert as u64));
    }
    // `BatchLayout.logits`: `[VERIFY_MAX, n_vocab]` rows (verify batches).
    batch_floats = batch_floats.saturating_add((GPU_VERIFY_ROWS as u64).saturating_mul(vocab));
    batch_floats = batch_floats.saturating_add(scores_floats);
    // Uniform arena upper bound: `(16 + BATCH_TOKENS)` parameter slots per
    // layer (covers dense and MoE router/post ops) plus 16 slots for
    // embed/pre/copy/head, at the maximum supported alignment stride.
    let batch_param_slots = (cfg.n_layer as u64)
        .saturating_mul((16 + GPU_BATCH_TOKENS) as u64)
        .saturating_add(16);
    let batch_params_bytes = batch_param_slots.saturating_mul(MAX_UNIFORM_ALIGNMENT_BYTES as u64);
    let batch_scratch_per_slot = batch_floats
        .saturating_mul(4)
        .saturating_add(batch_params_bytes)
        .saturating_add(16)
        .saturating_add((GPU_BATCH_TOKENS as u64) * 4);

    let mut aux_bytes = estimate_aux_bytes(gguf, cfg);
    if cfg.is_moe() {
        // The shared read-only IQ2/IQ1 lookup-table buffer (binding 6) is
        // allocated once per GPU MoE context, independent of runner slots.
        aux_bytes = aux_bytes.saturating_add(MOE_RAW_TABLES_BYTES);
    }

    Ok(GpuPlanInput {
        n_layer: cfg.n_layer,
        layer_weight_bytes,
        head_weight_bytes,
        embed_weight_bytes,
        aux_bytes,
        kv_bytes_per_layer_per_slot: kv_one_layer,
        slots,
        decode_scratch_per_slot,
        batch_scratch_per_slot,
        budget_bytes,
        headroom_percent: VRAM_HEADROOM_PERCENT,
        kv_type,
        weight_format,
    })
}

/// Plan GPU offload for a real GGUF model under `budget_mib` MiB of VRAM.
pub fn plan_gpu_layers(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    kv_type: KvCacheType,
    budget_mib: u64,
) -> Result<GpuPlan, EngineError> {
    let budget_bytes = budget_bytes_from_mib(budget_mib)?;
    let input = build_input(
        gguf,
        cfg,
        capacity,
        slots.max(1),
        weight_format,
        kv_type,
        budget_bytes,
    )?;
    plan_from_components(&input)
}

/// Usable VRAM after the planner's safety headroom (floor).
fn usable_budget_bytes(budget_bytes: u64, headroom_percent: u64) -> u64 {
    if headroom_percent == 0 {
        budget_bytes
    } else {
        ((budget_bytes as u128) * 100 / (100 + headroom_percent as u128)) as u64
    }
}

/// Resolve an explicit `--moe-expert-cache-mib` value: rejects 0 ("disabled")
/// and reserves smaller than one slot, returns the byte reserve.
fn resolve_explicit_cache_mib(requested_mib: u64, slot_bytes: u64) -> Result<u64, EngineError> {
    if requested_mib == 0 {
        return Err(EngineError::Inference(
            "--moe-expert-cache-mib 0 disables GPU MoE execution; use --device cpu, --gpu-layers 0, or a positive cache budget".into(),
        ));
    }
    let bytes = requested_mib.checked_mul(MIB).ok_or_else(|| {
        EngineError::Inference(format!(
            "--moe-expert-cache-mib {requested_mib} MiB is too large"
        ))
    })?;
    if bytes < slot_bytes {
        return Err(EngineError::Inference(format!(
            "MoE expert cache budget {bytes} bytes (--moe-expert-cache-mib {requested_mib}) is smaller than one expert slot ({slot_bytes} bytes); raise --moe-expert-cache-mib or --vram-budget-mib, or use --device cpu"
        )));
    }
    Ok(bytes)
}

fn moe_upload_ring_slots(pool_slots: u64) -> u64 {
    pool_slots.min(u64::from(crate::moe_cache::MOE_UPLOAD_RING_MAX_SLOTS))
}

fn moe_upload_ring_bytes(pool_slots: u64, slot_bytes: u64) -> u64 {
    moe_upload_ring_slots(pool_slots).saturating_mul(slot_bytes)
}

/// Explicit pool reserve -> `(pool_slots, ring_slots, ring_bytes)` capped by
/// the model's key space (pool budget itself is reserved in full).
fn explicit_moe_pool_and_ring(reserve_bytes: u64, slot_bytes: u64, keys: u64) -> (u64, u64, u64) {
    let pool_slots = (reserve_bytes / slot_bytes).min(keys);
    let ring_slots = moe_upload_ring_slots(pool_slots);
    let ring_bytes = ring_slots.saturating_mul(slot_bytes);
    (pool_slots, ring_slots, ring_bytes)
}

/// Maximum pool slots `W` for a default (no explicit cache MiB) MoE plan whose
/// total pool + upload-ring allocation fits in `remaining_bytes`:
/// `(W + min(W,8)) * slot_bytes <= remaining_bytes`, with `W` capped at `keys`.
/// Equivalently with `B = floor(remaining_bytes / slot_bytes)`: `W = min(keys,
/// B - 8)` when `B >= 16`, else `W = min(keys, floor(B / 2))` (requires `W >= 1`).
fn default_moe_pool_slots(remaining_bytes: u64, slot_bytes: u64, keys: u64) -> u64 {
    if slot_bytes == 0 {
        return 0;
    }
    let max_ring = u64::from(crate::moe_cache::MOE_UPLOAD_RING_MAX_SLOTS);
    let available_slots = remaining_bytes / slot_bytes;
    let pool = if available_slots >= 2 * max_ring {
        available_slots - max_ring
    } else {
        available_slots / 2
    };
    pool.min(keys)
}

/// Result of cache-aware MoE `--gpu-layers auto` planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeAutoPlan {
    /// Chosen plan; when `gpu_layers > 0`, `total_bytes` includes
    /// `cache_bytes`, `upload_ring_bytes` and `moe_cache_bytes ==
    /// Some(cache_bytes)`.
    pub plan: GpuPlan,
    /// Expert-cache pool byte budget handed to the GPU MoE runtime (0 when the
    /// plan selects 0 GPU layers).
    pub cache_bytes: u64,
    /// Upload-ring slot count budgeted alongside the pool.
    pub upload_ring_slots: u32,
    /// Upload-ring byte reserve budgeted alongside the pool (`total_bytes`
    /// includes this in addition to `cache_bytes`).
    pub upload_ring_bytes: u64,
}

fn moe_next_total(
    input: &GpuPlanInput,
    n: usize,
    slot_bytes: u64,
    n_expert: usize,
    explicit_cache: Option<u64>,
) -> u64 {
    let totals = candidate_totals(input, n);
    let subtotal = dense_subtotal(&totals);
    let keys = (n as u64).saturating_mul(n_expert as u64);
    match explicit_cache {
        Some(cache) => {
            let (_pool, _ring_slots, ring_bytes) =
                explicit_moe_pool_and_ring(cache, slot_bytes, keys);
            subtotal
                .saturating_add(totals.headroom)
                .saturating_add(cache)
                .saturating_add(ring_bytes)
        }
        None => {
            let usable = usable_budget_bytes(input.budget_bytes, input.headroom_percent);
            let remaining = usable.saturating_sub(subtotal);
            let pool = default_moe_pool_slots(remaining, slot_bytes, keys);
            let (cache, ring_bytes) = if pool == 0 {
                // Display the minimum feasible MoE allocation (1 pool + 1 ring).
                (slot_bytes, slot_bytes)
            } else {
                (
                    pool.saturating_mul(slot_bytes),
                    moe_upload_ring_bytes(pool, slot_bytes),
                )
            };
            subtotal
                .saturating_add(totals.headroom)
                .saturating_add(cache)
                .saturating_add(ring_bytes)
        }
    }
}

/// Pure cache-aware MoE planner over synthetic inputs.
///
/// `--moe-expert-cache-mib` is a **pool-only** budget; the mapped upload ring
/// (`R = min(pool_slots, 8)` slots, `R * slot_bytes`) is budgeted separately
/// and included in `--vram-budget-mib` feasibility:
/// * `requested_mib == Some(m)`: reserve `m * MiB` for the pool (`m == 0` is a
///   disabled error; reserve must hold at least one slot and fit the budget
///   even at 0 GPU layers). Pool slots `W = min(floor(m*MiB/slot_bytes),
///   keys(n))`, ring `R = min(W, 8)`. The largest `n` with
///   `dense_subtotal(n) + headroom(n) + m*MiB + R*slot_bytes <= budget` is
///   chosen; if none fits, `n = 0`.
/// * `requested_mib == None`: `usable = floor(budget * 100 / (100+headroom))`,
///   `remaining = usable - dense_subtotal(n)`, `B = floor(remaining /
///   slot_bytes)`. Pool slots `W = min(keys(n), B - 8)` when `B >= 16`, else
///   `min(keys(n), floor(B / 2))`; `W == 0` is infeasible. Pool bytes are
///   `W * slot_bytes` and ring bytes `min(W,8) * slot_bytes`, so
///   `dense + headroom + pool + ring <= budget`. The largest feasible `n` wins.
pub fn plan_moe_from_components(
    input: &GpuPlanInput,
    slot_bytes: u64,
    n_expert: usize,
    requested_mib: Option<u64>,
) -> Result<MoeAutoPlan, EngineError> {
    validate_plan_input(input, "MoE GPU layer planner")?;
    if slot_bytes == 0 || n_expert == 0 {
        return Err(EngineError::Inference(
            "MoE planner requires positive slot_bytes and n_expert".into(),
        ));
    }
    let explicit_cache = match requested_mib {
        Some(mib) => {
            let reserve = resolve_explicit_cache_mib(mib, slot_bytes)?;
            if reserve > input.budget_bytes {
                return Err(EngineError::Inference(format!(
                    "MoE expert cache reserve {} MiB (--moe-expert-cache-mib {mib}) exceeds --vram-budget-mib {} MiB ({} bytes); raise --vram-budget-mib, lower --moe-expert-cache-mib, or use --device cpu",
                    reserve / MIB,
                    input.budget_bytes / MIB,
                    input.budget_bytes
                )));
            }
            Some(reserve)
        }
        None => None,
    };

    let mut chosen = 0usize;
    let mut chosen_totals = CandidateTotals::default();
    let mut chosen_cache = 0u64;
    let mut chosen_ring_slots = 0u64;
    let mut chosen_ring_bytes = 0u64;
    let mut chosen_total = 0u64;
    for n in 1..=input.n_layer {
        let totals = candidate_totals(input, n);
        let subtotal = dense_subtotal(&totals);
        let keys = (n as u64).saturating_mul(n_expert as u64);
        let candidate = match explicit_cache {
            Some(cache) => {
                let (_pool, ring_slots, ring_bytes) =
                    explicit_moe_pool_and_ring(cache, slot_bytes, keys);
                let total = subtotal
                    .saturating_add(totals.headroom)
                    .saturating_add(cache)
                    .saturating_add(ring_bytes);
                (total <= input.budget_bytes).then_some((cache, ring_slots, ring_bytes, total))
            }
            None => {
                let usable = usable_budget_bytes(input.budget_bytes, input.headroom_percent);
                let remaining = usable.saturating_sub(subtotal);
                let pool = default_moe_pool_slots(remaining, slot_bytes, keys);
                if pool == 0 {
                    None
                } else {
                    let cache = pool.saturating_mul(slot_bytes);
                    let ring_slots = moe_upload_ring_slots(pool);
                    let ring_bytes = ring_slots.saturating_mul(slot_bytes);
                    let total = subtotal
                        .saturating_add(totals.headroom)
                        .saturating_add(cache)
                        .saturating_add(ring_bytes);
                    (total <= input.budget_bytes).then_some((cache, ring_slots, ring_bytes, total))
                }
            }
        };
        if let Some((cache, ring_slots, ring_bytes, total)) = candidate {
            chosen = n;
            chosen_totals = totals;
            chosen_cache = cache;
            chosen_ring_slots = ring_slots;
            chosen_ring_bytes = ring_bytes;
            chosen_total = total;
        }
    }
    let next_total_bytes = if chosen < input.n_layer {
        Some(moe_next_total(
            input,
            chosen + 1,
            slot_bytes,
            n_expert,
            explicit_cache,
        ))
    } else {
        None
    };
    let plan = GpuPlan {
        gpu_layers: chosen,
        total_layers: input.n_layer,
        budget_bytes: input.budget_bytes,
        weights_bytes: chosen_totals.weights,
        kv_bytes: chosen_totals.kv,
        scratch_bytes: chosen_totals.scratch,
        aux_bytes: chosen_totals.aux,
        headroom_bytes: chosen_totals.headroom,
        total_bytes: chosen_total,
        headroom_percent: input.headroom_percent,
        slots: input.slots,
        next_total_bytes,
        kv_type: input.kv_type,
        weight_format: input.weight_format,
        moe_cache_bytes: (chosen > 0).then_some(chosen_cache),
        moe_upload_ring_slots: (chosen > 0).then_some(chosen_ring_slots as u32),
        moe_upload_ring_bytes: (chosen > 0).then_some(chosen_ring_bytes),
        moe_storage: None,
    };
    Ok(MoeAutoPlan {
        plan,
        cache_bytes: chosen_cache,
        upload_ring_slots: chosen_ring_slots as u32,
        upload_ring_bytes: chosen_ring_bytes,
    })
}

/// Cache-aware MoE `--gpu-layers auto` planner for a real GGUF model.
///
/// Uses the default `--moe-expert-format auto` (raw GGML storage when all
/// layers are supported/block-aligned, else packed `weight_format`). Use
/// [`plan_moe_gpu_layers_with_format`] to request an explicit expert format.
#[allow(clippy::too_many_arguments)]
pub fn plan_moe_gpu_layers(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    kv_type: KvCacheType,
    budget_mib: u64,
    requested_mib: Option<u64>,
) -> Result<MoeAutoPlan, EngineError> {
    plan_moe_gpu_layers_with_format(
        gguf,
        cfg,
        capacity,
        slots,
        weight_format,
        kv_type,
        budget_mib,
        requested_mib,
        MoeExpertFormat::Auto,
    )
}

/// Format-aware cache-aware MoE `--gpu-layers auto` planner. Resolves the
/// requested expert storage mode from the GGUF tensor types, sizes the expert
/// cache from the resulting slot bytes (raw slots are smaller), and records
/// the resolved mode in `plan.moe_storage`.
#[allow(clippy::too_many_arguments)]
pub fn plan_moe_gpu_layers_with_format(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    kv_type: KvCacheType,
    budget_mib: u64,
    requested_mib: Option<u64>,
    moe_expert_format: MoeExpertFormat,
) -> Result<MoeAutoPlan, EngineError> {
    if !cfg.is_moe() {
        return Err(EngineError::Inference(
            "MoE GPU layer planning requires a MoE model (n_expert > 0)".into(),
        ));
    }
    let budget_bytes = budget_bytes_from_mib(budget_mib)?;
    let storage =
        crate::moe_cache::resolve_expert_storage(gguf, cfg, moe_expert_format, weight_format)?;
    let layout = ExpertSlotLayout::from_storage(cfg, storage).map_err(EngineError::Inference)?;
    let input = build_input(
        gguf,
        cfg,
        capacity,
        slots.max(1),
        weight_format,
        kv_type,
        budget_bytes,
    )?;
    let mut mp = plan_moe_from_components(&input, layout.slot_bytes, cfg.n_expert, requested_mib)?;
    // A 0-GPU-layer Auto plan uses only CPU layers: do not carry/print raw
    // expert storage for experts that will never be resident on the GPU.
    mp.plan.moe_storage = (mp.plan.gpu_layers > 0).then_some(storage);
    Ok(mp)
}

/// Pure fixed-layer MoE cache budget calculation shared with
/// [`plan_moe_cache_bytes_with_format`]. Operates on bytes so ring/pool
/// boundary behavior is unit-testable without a device or GGUF fixture.
#[allow(clippy::too_many_arguments)]
fn plan_fixed_moe_cache_bytes(
    budget_mib: u64,
    budget_bytes: u64,
    dense: u64,
    headroom: u64,
    slot_bytes: u64,
    keys: u64,
    requested_mib: Option<u64>,
    explicit_reserve: Option<u64>,
) -> Result<u64, EngineError> {
    let budget_error = |cache: u64, ring_slots: u64, ring_bytes: u64, total: u64| {
        EngineError::Inference(format!(
            "MoE plan exceeds --vram-budget-mib {budget_mib} MiB: {} MiB GPU weights/KV/scratch + {} MiB headroom ({}%) + {} MiB expert cache pool{} + upload ring {} slots / {} KiB = {} MiB; raise --vram-budget-mib, lower --moe-expert-cache-mib, or use --device cpu",
            dense / MIB,
            headroom / MIB,
            VRAM_HEADROOM_PERCENT,
            cache / MIB,
            requested_mib
                .map(|m| format!(" (--moe-expert-cache-mib {m})"))
                .unwrap_or_default(),
            ring_slots,
            ring_bytes.div_ceil(1024),
            total.div_ceil(MIB)
        ))
    };
    if let Some(reserve) = explicit_reserve {
        let (_pool, ring_slots, ring_bytes) = explicit_moe_pool_and_ring(reserve, slot_bytes, keys);
        let total = dense
            .saturating_add(headroom)
            .saturating_add(reserve)
            .saturating_add(ring_bytes);
        if total > budget_bytes {
            return Err(budget_error(reserve, ring_slots, ring_bytes, total));
        }
        return Ok(reserve);
    }
    let usable = usable_budget_bytes(budget_bytes, VRAM_HEADROOM_PERCENT);
    let remaining = usable.saturating_sub(dense);
    let pool = default_moe_pool_slots(remaining, slot_bytes, keys);
    if pool == 0 {
        return Err(EngineError::Inference(format!(
            "MoE expert cache has no room for one expert slot and its upload ring slot: usable VRAM budget {} MiB (after {}% headroom) minus {} MiB of GPU weights/KV/scratch leaves {remaining} bytes, but one pool slot + one ring slot need {} bytes (two slots); raise --vram-budget-mib, set --moe-expert-cache-mib, or use --device cpu",
            usable / MIB,
            VRAM_HEADROOM_PERCENT,
            dense / MIB,
            slot_bytes.saturating_mul(2)
        )));
    }
    let cache = pool.saturating_mul(slot_bytes);
    let ring_slots = moe_upload_ring_slots(pool);
    let ring_bytes = ring_slots.saturating_mul(slot_bytes);
    let total = dense
        .saturating_add(headroom)
        .saturating_add(cache)
        .saturating_add(ring_bytes);
    if total > budget_bytes {
        return Err(budget_error(cache, ring_slots, ring_bytes, total));
    }
    Ok(cache)
}

/// Compute and validate the GPU expert-cache **pool** byte budget for a MoE
/// model with a fixed `gpu_layers` count (or `--gpu-layers all` / explicit
/// fixed plans). The mapped upload ring (`min(pool_slots, 8)` slots) is
/// budgeted separately and included in `--vram-budget-mib` checks:
/// * `requested_mib == Some(m)`: pool reserve `m * MiB` (`m == 0` -> disabled
///   error; reserve must hold at least one slot); pool slots `W = min(floor(m *
///   MiB / slot_bytes), keys)`, ring `R = min(W, 8)`. Requires
///   `dense_subtotal(n) + headroom(n) + m*MiB + R*slot_bytes <= budget`.
///   Returns `m * MiB` as the runtime pool budget.
/// * `requested_mib == None`: `usable = floor(budget * 100 / (100+headroom))`,
///   `remaining = usable - dense_subtotal(n)`, `B = floor(remaining /
///   slot_bytes)`. Pool slots `W = min(keys, B - 8)` when `B >= 16` else
///   `min(keys, floor(B / 2))`; `W == 0` errors clearly naming flags. Returns
///   `W * slot_bytes`; the ring (`min(W,8) * slot_bytes`) is additionally
///   reserved inside `remaining`.
#[allow(clippy::too_many_arguments)]
pub fn plan_moe_cache_bytes(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    kv_type: KvCacheType,
    gpu_layers: usize,
    budget_mib: u64,
    requested_mib: Option<u64>,
) -> Result<u64, EngineError> {
    plan_moe_cache_bytes_with_format(
        gguf,
        cfg,
        capacity,
        slots,
        weight_format,
        kv_type,
        gpu_layers,
        budget_mib,
        requested_mib,
        MoeExpertFormat::Auto,
    )
}

/// Format-aware variant of [`plan_moe_cache_bytes`]: resolves
/// `--moe-expert-format` from the GGUF tensor types and sizes the cache budget
/// with the selected storage's slot bytes (raw GGML slots are smaller than
/// packed dense formats).
#[allow(clippy::too_many_arguments)]
pub fn plan_moe_cache_bytes_with_format(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    kv_type: KvCacheType,
    gpu_layers: usize,
    budget_mib: u64,
    requested_mib: Option<u64>,
    moe_expert_format: MoeExpertFormat,
) -> Result<u64, EngineError> {
    if !cfg.is_moe() {
        return Err(EngineError::Inference(
            "MoE expert cache planning requires a MoE model (n_expert > 0)".into(),
        ));
    }
    if gpu_layers == 0 || gpu_layers > cfg.n_layer {
        return Err(EngineError::Inference(format!(
            "invalid MoE GPU layer count {gpu_layers}: model has {} layers",
            cfg.n_layer
        )));
    }
    let storage =
        crate::moe_cache::resolve_expert_storage(gguf, cfg, moe_expert_format, weight_format)?;
    let layout = ExpertSlotLayout::from_storage(cfg, storage).map_err(EngineError::Inference)?;
    let slot_bytes = layout.slot_bytes;
    // Validate the budget even for explicit cache overrides (0 is rejected).
    let budget_bytes = budget_bytes_from_mib(budget_mib)?;
    let explicit = match requested_mib {
        Some(mib) => Some((mib, resolve_explicit_cache_mib(mib, slot_bytes)?)),
        None => None,
    };
    if let Some((mib, reserve)) = explicit {
        if reserve > budget_bytes {
            return Err(EngineError::Inference(format!(
                "MoE expert cache reserve {} MiB (--moe-expert-cache-mib {mib}) exceeds --vram-budget-mib {budget_mib} MiB; raise --vram-budget-mib, lower --moe-expert-cache-mib, or use --device cpu",
                reserve / MIB
            )));
        }
    }
    let input = build_input(
        gguf,
        cfg,
        capacity,
        slots.max(1),
        weight_format,
        kv_type,
        budget_bytes,
    )?;
    let totals = candidate_totals(&input, gpu_layers);
    let dense = dense_subtotal(&totals);
    let keys = (gpu_layers as u64).saturating_mul(cfg.n_expert as u64);
    plan_fixed_moe_cache_bytes(
        budget_mib,
        budget_bytes,
        dense,
        totals.headroom,
        slot_bytes,
        keys,
        requested_mib,
        explicit.map(|(_, reserve)| reserve),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use loki_gguf::GgmlType;

    fn fake_tensor(name: &str, dims: Vec<u64>) -> TensorInfo {
        let numel = dims.iter().product::<u64>();
        TensorInfo {
            name: name.to_string(),
            dims,
            ty: GgmlType::F32,
            offset: 0,
            numel,
            byte_len: numel * 4,
        }
    }

    fn synthetic_input(budget_bytes: u64) -> GpuPlanInput {
        GpuPlanInput {
            n_layer: 4,
            layer_weight_bytes: vec![1000, 1000, 1000, 1000],
            head_weight_bytes: 500,
            embed_weight_bytes: 400,
            aux_bytes: 100,
            kv_bytes_per_layer_per_slot: 200,
            slots: 2,
            decode_scratch_per_slot: 100,
            batch_scratch_per_slot: 300,
            budget_bytes,
            headroom_percent: 10,
            kv_type: KvCacheType::F16,
            weight_format: GpuWeightFormat::F16,
        }
    }

    #[test]
    fn tensor_gpu_bytes_by_format_and_alignment() {
        let t = fake_tensor("w", vec![256, 512]); // 131072 values
        let f32_bytes = tensor_gpu_bytes(&t, GpuWeightFormat::F32).unwrap();
        let f16_bytes = tensor_gpu_bytes(&t, GpuWeightFormat::F16).unwrap();
        let q8_bytes = tensor_gpu_bytes(&t, GpuWeightFormat::Q8_0).unwrap();
        assert_eq!(f32_bytes, 131072 * 4);
        assert_eq!(f16_bytes, 131072 * 2);
        // 4096 blocks * 36 bytes (32 int8 + f32 scale) = 9 bits/value.
        assert_eq!(q8_bytes, 4096 * 36);
        assert!(q8_bytes < f16_bytes && f16_bytes < f32_bytes);
        assert_eq!(q8_bytes * 16, f16_bytes * 9);

        // Small q8_0 tensor rounds up to the 256-byte buffer alignment.
        let small = fake_tensor("s", vec![64, 1]);
        assert_eq!(
            tensor_gpu_bytes(&small, GpuWeightFormat::Q8_0).unwrap(),
            256
        );

        let odd = fake_tensor("odd", vec![3, 4]);
        let err = tensor_gpu_bytes(&odd, GpuWeightFormat::F16).unwrap_err();
        assert!(err.to_string().contains("even matrix widths"));
        let bad_q8 = fake_tensor("bad", vec![48, 4]);
        let err = tensor_gpu_bytes(&bad_q8, GpuWeightFormat::Q8_0).unwrap_err();
        assert!(err.to_string().contains("divisible by 32"));
        assert!(tensor_gpu_bytes(&bad_q8, GpuWeightFormat::F16).is_ok());
    }

    #[test]
    fn planner_chooses_largest_layer_count_across_budgets() {
        // Candidate totals (10% headroom):
        // n=0: 0
        // n=1: (500+1000+100+400+200) = 2200 -> 2420
        // n=2: (500+2000+100+800+200) = 3600 -> 3960
        // n=3: (500+3000+100+1200+200) = 5000 -> 5500
        // n=4: (500+4000+400+100+1600+800) = 7400 -> 8140
        let expected = [0u64, 2420, 3960, 5500, 8140];
        for (n, &total) in expected.iter().enumerate() {
            assert_eq!(plan_total_for(&synthetic_input(1), n), total, "n={n}");
        }
        // Exact boundary: total(n) fits, total(n)-1 only allows n-1.
        for n in 1..=4usize {
            let at = plan_from_components(&synthetic_input(expected[n])).unwrap();
            assert_eq!(at.gpu_layers, n, "exact boundary {n}");
            assert_eq!(at.total_bytes, expected[n]);
            assert!(at.fits());
            let below = plan_from_components(&synthetic_input(expected[n] - 1)).unwrap();
            assert_eq!(below.gpu_layers, n - 1, "just below boundary {n}");
        }
        let full = plan_from_components(&synthetic_input(8140)).unwrap();
        assert_eq!(full.weights_bytes, 4900);
        assert_eq!(full.kv_bytes, 1600);
        assert_eq!(full.scratch_bytes, 800);
        assert_eq!(full.aux_bytes, 100);
        assert_eq!(full.headroom_bytes, 740);
        assert_eq!(full.next_total_bytes, None);
        assert!(full.summary().contains("4/4 layers on GPU"));
        assert!(full.summary().contains("kv 1.6 KiB"));

        // Too small for even the head + one layer: plan 0 GPU layers (CPU).
        let none = plan_from_components(&synthetic_input(1)).unwrap();
        assert_eq!(none.gpu_layers, 0);
        assert_eq!(none.total_bytes, 0);
        assert_eq!(none.next_total_bytes, Some(2420));
        assert!(none.summary().contains("0/4 layers on GPU"));
        assert!(none.summary().contains("1 layer(s) would need"));
        let huge = plan_from_components(&synthetic_input(1_000_000)).unwrap();
        assert_eq!(huge.gpu_layers, 4);
    }

    #[test]
    fn planner_int8_kv_and_fewer_slots_allow_more_layers() {
        let base = GpuPlanInput {
            n_layer: 4,
            layer_weight_bytes: vec![500; 4],
            head_weight_bytes: 300,
            embed_weight_bytes: 100,
            aux_bytes: 50,
            kv_bytes_per_layer_per_slot: 1000,
            slots: 2,
            decode_scratch_per_slot: 50,
            batch_scratch_per_slot: 100,
            budget_bytes: 6000,
            headroom_percent: 10,
            kv_type: KvCacheType::F16,
            weight_format: GpuWeightFormat::F16,
        };
        // f16 KV, 2 slots: n=2 costs 5995 (fits), n=3 costs 8745 (does not).
        assert_eq!(plan_total_for(&base, 2), 5995);
        assert_eq!(plan_total_for(&base, 3), 8745);
        let f16_plan = plan_from_components(&base).unwrap();
        assert_eq!(f16_plan.gpu_layers, 2);

        // int8 KV needs 550 bytes/layer/slot here: n=3 costs 5775 (fits),
        // n=4 costs 7865 (does not).
        let mut int8 = base.clone();
        int8.kv_type = KvCacheType::Int8;
        int8.kv_bytes_per_layer_per_slot = 550;
        assert_eq!(plan_total_for(&int8, 3), 5775);
        assert_eq!(plan_total_for(&int8, 4), 7865);
        let int8_plan = plan_from_components(&int8).unwrap();
        assert_eq!(int8_plan.gpu_layers, 3);
        assert!(int8_plan.gpu_layers > f16_plan.gpu_layers);
        assert_eq!(int8_plan.next_total_bytes, Some(7865));

        // One slot frees enough KV budget for all 4 layers at a 7260 budget
        // where 2 slots only fit 2 layers.
        let mut one_slot = base.clone();
        one_slot.slots = 1;
        assert_eq!(plan_total_for(&one_slot, 3), 5390);
        assert_eq!(plan_total_for(&one_slot, 4), 7260);
        one_slot.budget_bytes = 6000;
        assert_eq!(plan_from_components(&one_slot).unwrap().gpu_layers, 3);
        one_slot.budget_bytes = 7260;
        assert_eq!(plan_from_components(&one_slot).unwrap().gpu_layers, 4);
    }

    #[test]
    fn planner_q8_weights_fit_more_layers_than_f16() {
        // Each layer has 7 matrices of 256x256 values; head and embed are one
        // matrix each. q8_0 is 9/16 the size of f16.
        let matrix = fake_tensor("m", vec![256, 256]);
        let build = |format: GpuWeightFormat| -> GpuPlanInput {
            let m = tensor_gpu_bytes(&matrix, format).unwrap();
            GpuPlanInput {
                n_layer: 4,
                layer_weight_bytes: vec![m * 7; 4],
                head_weight_bytes: m,
                embed_weight_bytes: m,
                aux_bytes: 1000,
                kv_bytes_per_layer_per_slot: 8192,
                slots: 2,
                decode_scratch_per_slot: 50_000,
                batch_scratch_per_slot: 50_000,
                budget_bytes: 2_000_000,
                headroom_percent: 10,
                kv_type: KvCacheType::F16,
                weight_format: format,
            }
        };
        let f16 = build(GpuWeightFormat::F16);
        let q8 = build(GpuWeightFormat::Q8_0);
        assert!(q8.layer_weight_bytes[0] < f16.layer_weight_bytes[0]);
        // f16: n=1 1,282,556 fits; n=2 2,309,833 does not.
        assert_eq!(plan_total_for(&f16, 1), 1_282_556);
        assert_eq!(plan_total_for(&f16, 2), 2_309_833);
        assert_eq!(plan_from_components(&f16).unwrap().gpu_layers, 1);
        // q8_0: n=3 1,949,385 fits; n=4 2,726,214 does not.
        assert_eq!(plan_total_for(&q8, 3), 1_949_385);
        assert_eq!(plan_total_for(&q8, 4), 2_726_214);
        let q8_plan = plan_from_components(&q8).unwrap();
        assert_eq!(q8_plan.gpu_layers, 3);
        assert!(q8_plan.gpu_layers > plan_from_components(&f16).unwrap().gpu_layers);
    }

    #[test]
    fn planner_embed_bytes_only_counted_for_full_offload() {
        let mut input = GpuPlanInput {
            n_layer: 2,
            layer_weight_bytes: vec![100, 100],
            head_weight_bytes: 100,
            embed_weight_bytes: 900,
            aux_bytes: 0,
            kv_bytes_per_layer_per_slot: 10,
            slots: 1,
            decode_scratch_per_slot: 0,
            batch_scratch_per_slot: 0,
            budget_bytes: 0,
            headroom_percent: 0,
            kv_type: KvCacheType::F16,
            weight_format: GpuWeightFormat::F16,
        };
        // n=1: 100 head + 100 layer + 10 kv = 210 (no embed, no batch scratch).
        assert_eq!(plan_total_for(&input, 1), 210);
        // n=2 (full): 100 head + 200 layers + 900 embed + 20 kv = 1220.
        assert_eq!(plan_total_for(&input, 2), 1220);
        input.budget_bytes = 500;
        assert_eq!(plan_from_components(&input).unwrap().gpu_layers, 1);
        input.budget_bytes = 1220;
        assert_eq!(plan_from_components(&input).unwrap().gpu_layers, 2);
        input.embed_weight_bytes = 0;
        input.budget_bytes = 320;
        assert_eq!(plan_from_components(&input).unwrap().gpu_layers, 2);
    }

    #[test]
    fn planner_rejects_zero_budget_and_bad_inputs() {
        let mut input = synthetic_input(0);
        let err = plan_from_components(&input).unwrap_err().to_string();
        assert!(err.contains("VRAM budget must be positive"), "{err}");
        input.budget_bytes = 1000;
        input.layer_weight_bytes.pop();
        let err = plan_from_components(&input).unwrap_err().to_string();
        assert!(err.contains("per-layer weight sizes"), "{err}");
        input = synthetic_input(1000);
        input.slots = 0;
        let err = plan_from_components(&input).unwrap_err().to_string();
        assert!(err.contains("at least one slot"), "{err}");
        input = synthetic_input(1000);
        input.n_layer = 0;
        input.layer_weight_bytes.clear();
        assert!(plan_from_components(&input).is_err());

        assert!(budget_bytes_from_mib(0).is_err());
        assert!(budget_bytes_from_mib(u64::MAX).is_err());
        assert_eq!(
            budget_bytes_from_mib(DEFAULT_VRAM_BUDGET_MIB).unwrap(),
            DEFAULT_VRAM_BUDGET_MIB * 1024 * 1024
        );
        assert_eq!(budget_bytes_from_mib(900).unwrap(), 900 * MIB);
    }

    #[test]
    fn plan_summary_reports_breakdown() {
        // Scale the synthetic sizes into MiB so the summary uses MiB units.
        let mib = MIB;
        let mut input = synthetic_input(3960 * mib);
        input.layer_weight_bytes = vec![1000 * mib; 4];
        input.head_weight_bytes = 500 * mib;
        input.embed_weight_bytes = 400 * mib;
        input.aux_bytes = 100 * mib;
        input.kv_bytes_per_layer_per_slot = 200 * mib;
        input.decode_scratch_per_slot = 100 * mib;
        input.batch_scratch_per_slot = 300 * mib;
        let plan = plan_from_components(&input).unwrap();
        assert_eq!(plan.gpu_layers, 2);
        let s = plan.summary();
        assert!(s.contains("2/4 layers on GPU"), "{s}");
        assert!(s.contains("weights 2500.0 MiB"), "{s}");
        assert!(s.contains("kv 800.0 MiB"), "{s}");
        assert!(s.contains("headroom 10% 360.0 MiB"), "{s}");
        assert!(s.contains("3960.0 MiB of 3960.0 MiB budget"), "{s}");
        assert!(s.contains("3 layer(s) would need 5500.0 MiB"), "{s}");
    }

    fn tiny_moe_fixture(tag: &str) -> (GgufFile, ModelConfig) {
        let spec = crate::test_support::TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        crate::test_support::write_tiny_moe_model_in_memory(tag, &spec)
    }

    #[test]
    fn planner_moe_uses_attention_and_router_weights_only() {
        let (gguf, cfg) = tiny_moe_fixture("planner-moe-weights");
        let plan = plan_gpu_layers(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            20000,
        )
        .unwrap();
        assert_eq!(
            plan.gpu_layers, cfg.n_layer,
            "generous budget must fit all MoE layers"
        );
        let f16 = GpuWeightFormat::F16;
        let mut expected_layer = 0u64;
        for suffix in MOE_LAYER_WEIGHT_SUFFIXES {
            let info = gguf.tensor(&format!("blk.0.{suffix}")).unwrap();
            expected_layer += tensor_gpu_bytes(info, f16).unwrap();
        }
        let embed = gguf.tensor("token_embd.weight").unwrap();
        let head = gguf.tensor("output.weight").unwrap();
        let expected_weights = expected_layer * cfg.n_layer as u64
            + tensor_gpu_bytes(embed, f16).unwrap()
            + tensor_gpu_bytes(head, f16).unwrap();
        assert_eq!(plan.weights_bytes, expected_weights);

        // The generic planner picks a partial suffix when the budget fits one
        // MoE layer but not both.
        let input =
            build_input(&gguf, &cfg, 64, 1, f16, KvCacheType::F16, plan.total_bytes).unwrap();
        assert_eq!(input.layer_weight_bytes.len(), 2);
        let one_total = plan_total_for(&input, 1);
        let mut one_input = input.clone();
        one_input.budget_bytes = one_total;
        let one_layer = plan_from_components(&one_input).unwrap();
        assert_eq!(one_layer.gpu_layers, 1);
        assert!(plan_from_components(&input).unwrap().gpu_layers == 2);
    }

    #[test]
    fn plan_moe_cache_bytes_explicit_override_and_errors() {
        let (gguf, cfg) = tiny_moe_fixture("planner-moe-cache-override");
        let explicit = plan_moe_cache_bytes(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            cfg.n_layer,
            128,
            Some(64),
        )
        .unwrap();
        assert_eq!(explicit, 64 * MIB);

        // Explicit cache reserve must fit --vram-budget-mib.
        let err = plan_moe_cache_bytes(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            cfg.n_layer,
            1,
            Some(64),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("--vram-budget-mib"), "{msg}");
        assert!(msg.contains("--moe-expert-cache-mib"), "{msg}");

        // Budget equal to the explicit reserve still has to cover dense
        // weights/KV/scratch + headroom; this is not a silent over-commit.
        let err = plan_moe_cache_bytes(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            cfg.n_layer,
            1,
            Some(1),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("MoE plan exceeds --vram-budget-mib"), "{msg}");
        assert!(msg.contains("--vram-budget-mib"), "{msg}");
        assert!(msg.contains("--moe-expert-cache-mib"), "{msg}");

        // Budget 0 is rejected even with an explicit cache override.
        let err = plan_moe_cache_bytes(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            cfg.n_layer,
            0,
            Some(1),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("VRAM budget must be positive"),
            "{err}"
        );

        let err = plan_moe_cache_bytes(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            cfg.n_layer,
            1,
            Some(0),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("--moe-expert-cache-mib 0"),
            "{err}"
        );
        assert!(err.to_string().contains("disables GPU MoE"), "{err}");

        // Explicit budget below one expert slot (huge synthetic slot config).
        let mut huge = cfg.clone();
        huge.n_embd = 2048;
        huge.n_ff_expert = 2048;
        let slot = crate::moe_cache::ExpertSlotLayout::new(&huge, GpuWeightFormat::F16)
            .unwrap()
            .slot_bytes;
        assert!(slot > MIB);
        let err = plan_moe_cache_bytes(
            &gguf,
            &huge,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            1,
            12,
            Some(1),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("smaller than one expert slot"), "{msg}");
        assert!(msg.contains("--moe-expert-cache-mib"), "{msg}");

        // Invalid layer counts / non-MoE cfg.
        assert!(plan_moe_cache_bytes(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            0,
            12,
            None
        )
        .is_err());
        assert!(plan_moe_cache_bytes(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            cfg.n_layer + 1,
            12,
            None
        )
        .is_err());
        let mut dense = cfg.clone();
        dense.n_expert = 0;
        dense.n_expert_used = 0;
        dense.n_ff_expert = 0;
        assert!(plan_moe_cache_bytes(
            &gguf,
            &dense,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            1,
            12,
            None
        )
        .is_err());
    }

    #[test]
    fn plan_moe_cache_bytes_auto_remaining_and_no_room_error() {
        let (gguf, cfg) = tiny_moe_fixture("planner-moe-cache-auto");
        let budget_mib = 64u64;
        let bytes = plan_moe_cache_bytes(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            cfg.n_layer,
            budget_mib,
            None,
        )
        .unwrap();
        let slot = crate::moe_cache::ExpertSlotLayout::new(&cfg, GpuWeightFormat::F16)
            .unwrap()
            .slot_bytes;
        assert!(
            bytes >= slot,
            "remaining {bytes} bytes must fit a slot {slot}"
        );
        let usable = budget_mib * MIB * 100 / 110;
        assert!(bytes <= usable);
        // Default cache budget is capped at the full MoE key space.
        assert_eq!(bytes, (cfg.n_layer * cfg.n_expert) as u64 * slot);
        // Dense subtotal + headroom + cache budget fits the VRAM budget.
        let budget_bytes = budget_mib * MIB;
        let input = build_input(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            budget_bytes,
        )
        .unwrap();
        let totals = candidate_totals(&input, cfg.n_layer);
        assert!(
            dense_subtotal(&totals)
                .saturating_add(totals.headroom)
                .saturating_add(bytes)
                <= budget_bytes
        );
        // The cache plan derived from this budget is valid and fits all keys.
        let planned = crate::moe_cache::plan_expert_cache(
            &cfg,
            GpuWeightFormat::F16,
            cfg.n_layer,
            bytes,
            crate::moe_cache::MoePoolLimits {
                max_buffer_size: 1 << 34,
                max_storage_binding_size: 1 << 32,
            },
        )
        .unwrap();
        assert_eq!(planned.total_slots as usize, cfg.n_layer * cfg.n_expert);
        assert_eq!(planned.shards, 1);

        // Budget too small for dense weights/KV/scratch leaves no room for a
        // slot; the error names the relevant flags.
        let err = plan_moe_cache_bytes(
            &gguf,
            &cfg,
            1_000_000,
            4,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            cfg.n_layer,
            12,
            None,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("no room for one expert slot"), "{msg}");
        assert!(msg.contains("--vram-budget-mib"), "{msg}");
        assert!(msg.contains("--moe-expert-cache-mib"), "{msg}");
        assert!(msg.contains("--device cpu"), "{msg}");
    }

    #[test]
    fn default_moe_pool_slots_boundaries_and_keys_cap() {
        let slot = 100u64;
        let keys = 1000u64;
        // B = floor(remaining / slot). B=0,1 -> infeasible (pool 0); B=2 -> 1;
        // B=15 -> floor(15/2)=7; B=16 -> 16-8=8; below/at the B=16 boundary.
        assert_eq!(default_moe_pool_slots(0, slot, keys), 0);
        assert_eq!(default_moe_pool_slots(slot - 1, slot, keys), 0);
        assert_eq!(default_moe_pool_slots(slot, slot, keys), 0);
        assert_eq!(default_moe_pool_slots(2 * slot - 1, slot, keys), 0);
        assert_eq!(default_moe_pool_slots(2 * slot, slot, keys), 1);
        assert_eq!(default_moe_pool_slots(15 * slot, slot, keys), 7);
        assert_eq!(default_moe_pool_slots(15 * slot + slot - 1, slot, keys), 7);
        assert_eq!(default_moe_pool_slots(16 * slot, slot, keys), 8);
        // Pool + ring (`min(pool, 8)`) always fits within B slots.
        for (b, expected_pool) in [
            (0u64, 0u64),
            (1, 0),
            (2, 1),
            (15, 7),
            (16, 8),
            (17, 9),
            (24, 16),
        ] {
            let pool = default_moe_pool_slots(b * slot, slot, keys);
            assert_eq!(pool, expected_pool, "B={b}");
            assert!(pool + pool.min(8) <= b, "B={b} pool={pool}");
        }
        // Key-space cap applies after the B-based pool cap.
        assert_eq!(default_moe_pool_slots(100 * slot, slot, keys), 92);
        assert_eq!(default_moe_pool_slots(100 * slot, slot, 8), 8);
        assert_eq!(default_moe_pool_slots(15 * slot, slot, 3), 3);
        // Degenerate inputs do not divide by zero.
        assert_eq!(default_moe_pool_slots(100 * slot, 0, keys), 0);
        assert_eq!(default_moe_pool_slots(100 * slot, slot, 0), 0);
    }

    #[test]
    fn plan_moe_cache_bytes_fixed_ring_boundaries() {
        // Pure fixed-plan helper: explicit reserve total includes the pool
        // reserve plus ring bytes (`min(pool slots, 8) * slot`). With
        // dense=2000, headroom=200, reserve=1000, slot=500, keys=4:
        // pool=min(2,4)=2, ring=2 slots=1000, total = 4200.
        let dense = 2000u64;
        let headroom = 200u64;
        let slot = 500u64;
        let keys = 4u64;
        let reserve = 1000u64;
        let total = dense + headroom + reserve + 2 * slot;
        assert_eq!(total, 4200);
        assert_eq!(
            plan_fixed_moe_cache_bytes(
                64,
                total,
                dense,
                headroom,
                slot,
                keys,
                Some(1),
                Some(reserve)
            )
            .unwrap(),
            reserve
        );
        // total - 1 (bytes) fails naming both flags and the ring.
        let err = plan_fixed_moe_cache_bytes(
            64,
            total - 1,
            dense,
            headroom,
            slot,
            keys,
            Some(1),
            Some(reserve),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("MoE plan exceeds --vram-budget-mib"), "{err}");
        assert!(err.contains("--vram-budget-mib"), "{err}");
        assert!(err.contains("--moe-expert-cache-mib"), "{err}");
        assert!(err.contains("upload ring 2 slots"), "{err}");
        // Without counting the ring (dense+headroom+reserve = 3200) this
        // budget would fit, proving the ring is what rejects it.
        let err = plan_fixed_moe_cache_bytes(
            64,
            dense + headroom + reserve,
            dense,
            headroom,
            slot,
            keys,
            Some(1),
            Some(reserve),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("upload ring 2 slots"), "{err}");

        // Default fixed-layers path straddling B=15/16 (dense/headroom 0,
        // slot 100, usable = floor(budget*100/110)):
        // budget 1759 -> usable 1599 -> B=15 -> pool 7 slots (ring 7),
        // budget 1760 -> usable 1600 -> B=16 -> pool 8 slots (ring 8).
        let slot = 100u64;
        let keys = 1000u64;
        assert_eq!(
            plan_fixed_moe_cache_bytes(1, 1650, 0, 0, slot, keys, None, None).unwrap(),
            700
        );
        assert_eq!(
            plan_fixed_moe_cache_bytes(1, 1759, 0, 0, slot, keys, None, None).unwrap(),
            700
        );
        assert_eq!(
            plan_fixed_moe_cache_bytes(1, 1760, 0, 0, slot, keys, None, None).unwrap(),
            800
        );
        // Default fixed path key-space cap (keys=5 -> pool 5 + ring 5 fits
        // in B=90 slots and returns 5*slot).
        assert_eq!(
            plan_fixed_moe_cache_bytes(1, 100 * slot, 0, 0, slot, 5, None, None).unwrap(),
            500
        );

        // Public `plan_moe_cache_bytes_with_format` boundary on a real
        // synthetic MoE fixture: explicit 1 MiB pool reserve + ring bytes.
        let (gguf, cfg) = tiny_moe_fixture("planner-moe-cache-fixed-ring");
        let fmt = GpuWeightFormat::F16;
        let slot = crate::moe_cache::ExpertSlotLayout::new(&cfg, fmt)
            .unwrap()
            .slot_bytes;
        let reserve_mib = 1u64;
        let reserve = reserve_mib * MIB;
        let input = build_input(&gguf, &cfg, 64, 1, fmt, KvCacheType::F16, reserve).unwrap();
        let totals = candidate_totals(&input, cfg.n_layer);
        let dense = dense_subtotal(&totals);
        let keys = (cfg.n_layer * cfg.n_expert) as u64;
        let (_pool, _ring_slots, ring_bytes) = explicit_moe_pool_and_ring(reserve, slot, keys);
        assert!(ring_bytes > 0);
        let total = dense
            .saturating_add(totals.headroom)
            .saturating_add(reserve)
            .saturating_add(ring_bytes);
        let budget_hi = total.div_ceil(MIB).max(1);
        let budget_lo = budget_hi - 1;
        let ok = plan_moe_cache_bytes_with_format(
            &gguf,
            &cfg,
            64,
            1,
            fmt,
            KvCacheType::F16,
            cfg.n_layer,
            budget_hi,
            Some(reserve_mib),
            MoeExpertFormat::Auto,
        )
        .unwrap();
        assert_eq!(ok, reserve);
        let err = plan_moe_cache_bytes_with_format(
            &gguf,
            &cfg,
            64,
            1,
            fmt,
            KvCacheType::F16,
            cfg.n_layer,
            budget_lo,
            Some(reserve_mib),
            MoeExpertFormat::Auto,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("MoE plan exceeds --vram-budget-mib"), "{err}");
        assert!(err.contains("--vram-budget-mib"), "{err}");
        assert!(err.contains("--moe-expert-cache-mib"), "{err}");
    }

    #[test]
    fn plan_moe_from_components_cache_aware_auto_boundaries() {
        // Byte-scale synthetic input: dense subtotals n=1/2/3/4 are
        // 2200/3600/5000/7400 bytes with 10% headroom 220/360/500/740
        // (totals 2420/3960/5500/8140), keys(n) = 8*n experts, slot=500.
        // Pool + upload ring accounting: explicit pool slots W = min(budget /
        // slot, keys), ring = min(W,8), total = dense + headroom + pool + ring.
        let slot = 500u64;
        let n_expert = 8usize;
        let reserve_keys = |n: usize| n as u64 * n_expert as u64 * slot;

        // Default budget 5000: usable = floor(5000*100/110) = 4545.
        // n=2: remaining = 945 -> B=1 (<16) -> W=floor(1/2)=0 infeasible.
        // n=1: remaining = 2345 -> B=4 -> W=2, ring=2 slots: pool 1000 +
        // ring 1000; total 2200+220+1000+1000 = 4420 <= 5000.
        let plan = plan_moe_from_components(&synthetic_input(5000), slot, n_expert, None).unwrap();
        assert_eq!(plan.cache_bytes, 1000);
        assert_eq!(plan.upload_ring_slots, 2);
        assert_eq!(plan.upload_ring_bytes, 1000);
        assert_eq!(plan.plan.gpu_layers, 1);
        assert_eq!(plan.plan.moe_cache_bytes, Some(1000));
        assert_eq!(plan.plan.moe_upload_ring_slots, Some(2));
        assert_eq!(plan.plan.moe_upload_ring_bytes, Some(1000));
        assert_eq!(plan.plan.total_bytes, 2200 + 220 + 1000 + 1000);
        assert!(plan.plan.total_bytes <= 5000);
        assert_eq!(plan.plan.weights_bytes, 1500);
        let breakdown = plan.plan.breakdown();
        assert!(breakdown.contains("moe cache"), "{breakdown}");
        assert!(breakdown.contains("moe upload ring 2 slots"), "{breakdown}");
        // Next candidate n=2 cannot fit even the minimum 1 pool + 1 ring slot
        // inside its remaining 945 B: display total 3600+360+500+500=4960.
        assert_eq!(plan.plan.next_total_bytes, Some(4960));

        // Budget 4600: usable=4181; n=2 rem=581 -> B=1 -> W=0 infeasible;
        // n=1 rem=1981 -> B=3 -> W=1, ring=1: 2200+220+500+500=3420.
        let at = plan_moe_from_components(&synthetic_input(4600), slot, n_expert, None).unwrap();
        assert_eq!(at.plan.gpu_layers, 1);
        assert_eq!(at.cache_bytes, 500);
        assert_eq!(at.upload_ring_slots, 1);
        assert_eq!(at.upload_ring_bytes, 500);
        assert_eq!(at.plan.total_bytes, 3420);

        // Budget 5060: usable=4600; n=2 rem=1000 -> B=2 -> W=1, ring=1:
        // total 3600+360+500+500 = 4960 fits, so n=2 wins over n=1.
        let two = plan_moe_from_components(&synthetic_input(5060), slot, n_expert, None).unwrap();
        assert_eq!(two.plan.gpu_layers, 2);
        assert_eq!(two.cache_bytes, 500);
        assert_eq!(two.upload_ring_slots, 1);
        assert_eq!(two.plan.total_bytes, 4960);
        assert_eq!(two.plan.next_total_bytes, Some(5000 + 500 + 500 + 500));

        // Budget 4000: usable=3636; n=2 rem=36 -> infeasible; n=1 rem=1436
        // -> B=2 -> W=1: cache 500 + ring 500, total 3420.
        let below = plan_moe_from_components(&synthetic_input(4000), slot, n_expert, None).unwrap();
        assert_eq!(below.plan.gpu_layers, 1);
        assert_eq!(below.cache_bytes, 500);
        assert_eq!(below.upload_ring_slots, 1);
        assert_eq!(below.plan.total_bytes, 3420);
        assert_eq!(below.plan.next_total_bytes, Some(4960));

        // Budget large enough that the default pool hits the key-space cap
        // (32 slots * 500 = 16000) while the ring costs 8 * 500 = 4000.
        let huge =
            plan_moe_from_components(&synthetic_input(100_000), slot, n_expert, None).unwrap();
        assert_eq!(huge.plan.gpu_layers, 4);
        assert_eq!(huge.cache_bytes, reserve_keys(4));
        assert_eq!(huge.cache_bytes, 16_000);
        assert_eq!(huge.upload_ring_slots, 8);
        assert_eq!(huge.upload_ring_bytes, 4000);
        assert_eq!(huge.plan.total_bytes, 7400 + 740 + 16_000 + 4000);
        assert!(huge.plan.total_bytes <= 100_000);
        assert_eq!(huge.plan.moe_upload_ring_bytes, Some(4000));

        // No feasible n >= 1 when even one pool + ring slot cannot fit.
        let none = plan_moe_from_components(&synthetic_input(5000), 5000, n_expert, None).unwrap();
        assert_eq!(none.plan.gpu_layers, 0);
        assert_eq!(none.cache_bytes, 0);
        assert_eq!(none.plan.total_bytes, 0);
        assert_eq!(none.plan.moe_cache_bytes, None);
        assert_eq!(none.plan.moe_upload_ring_slots, None);
        assert_eq!(none.plan.moe_upload_ring_bytes, None);

        // Explicit cache reserve in MiB (pool-only): synthetic input scaled to
        // MiB. n=1 dense 2200 + headroom 220; explicit 1 MiB pool -> W=1
        // slot, ring=1 MiB; total 2422 MiB. Budget 2421 no longer fits n=1
        // (ring included), proving the ring is budgeted.
        let mib_input = |budget_mib: u64| {
            let mut input = synthetic_input(budget_mib * MIB);
            input.layer_weight_bytes = vec![1000 * MIB; 4];
            input.head_weight_bytes = 500 * MIB;
            input.embed_weight_bytes = 400 * MIB;
            input.aux_bytes = 100 * MIB;
            input.kv_bytes_per_layer_per_slot = 200 * MIB;
            input.decode_scratch_per_slot = 100 * MIB;
            input.batch_scratch_per_slot = 300 * MIB;
            input
        };
        let p = plan_moe_from_components(&mib_input(2422), MIB, 8, Some(1)).unwrap();
        assert_eq!(p.cache_bytes, MIB);
        assert_eq!(p.upload_ring_slots, 1);
        assert_eq!(p.upload_ring_bytes, MIB);
        assert_eq!(p.plan.gpu_layers, 1);
        assert_eq!(p.plan.moe_cache_bytes, Some(MIB));
        assert_eq!(p.plan.moe_upload_ring_bytes, Some(MIB));
        assert_eq!(p.plan.total_bytes, 2422 * MIB);
        assert_eq!(p.plan.next_total_bytes, Some(3962 * MIB));
        let p = plan_moe_from_components(&mib_input(2421), MIB, 8, Some(1)).unwrap();
        assert_eq!(p.plan.gpu_layers, 0);
        assert_eq!(p.cache_bytes, 0);
        // Larger explicit reserve: budget 7000 MiB, reserve 2 MiB pool -> W=2
        // slots, ring=2 MiB: n=3 total 5500+2+2=5504 fits; n=4 8140+4=8144 no.
        let p = plan_moe_from_components(&mib_input(7000), MIB, 8, Some(2)).unwrap();
        assert_eq!(p.plan.gpu_layers, 3);
        assert_eq!(p.cache_bytes, 2 * MIB);
        assert_eq!(p.upload_ring_slots, 2);
        assert_eq!(p.upload_ring_bytes, 2 * MIB);
        assert_eq!(p.plan.total_bytes, 5504 * MIB);

        // Errors: reserve exceeds budget even at n=0, reserve < one slot,
        // zero disables, zero budget.
        let err = plan_moe_from_components(&mib_input(4), MIB, 8, Some(8)).unwrap_err();
        assert!(err.to_string().contains("--vram-budget-mib"), "{err}");
        assert!(err.to_string().contains("--moe-expert-cache-mib"), "{err}");
        let err = plan_moe_from_components(&synthetic_input(10_000), slot, n_expert, Some(1))
            .unwrap_err();
        assert!(err.to_string().contains("--vram-budget-mib"), "{err}");
        let err = plan_moe_from_components(&mib_input(100), 2 * MIB, 8, Some(1)).unwrap_err();
        assert!(
            err.to_string().contains("smaller than one expert slot"),
            "{err}"
        );
        let err = plan_moe_from_components(&mib_input(100), MIB, 8, Some(0)).unwrap_err();
        assert!(
            err.to_string().contains("--moe-expert-cache-mib 0"),
            "{err}"
        );
        let err = plan_moe_from_components(&synthetic_input(0), slot, n_expert, None).unwrap_err();
        assert!(
            err.to_string().contains("VRAM budget must be positive"),
            "{err}"
        );
    }

    #[test]
    fn planner_scratch_bounds_cover_actual_buffers_and_params() {
        let (gguf, cfg) = tiny_moe_fixture("planner-moe-scratch-bounds");
        let capacity = 64usize;
        let slots = 2usize;
        let fmt = GpuWeightFormat::F16;
        let input = build_input(&gguf, &cfg, capacity, slots, fmt, KvCacheType::F16, MIB).unwrap();

        let e = cfg.n_embd as u64;
        let q_dim = cfg.q_dim() as u64;
        let kv_dim = cfg.kv_dim() as u64;
        let v_dim = (cfg.n_head_kv * cfg.value_len) as u64;
        let o_dim = cfg.o_dim() as u64;
        let ff = cfg.n_ff.max(cfg.n_ff_expert) as u64;
        let vocab = cfg.n_vocab as u64;
        let ne = cfg.n_expert as u64;
        let ffe = cfg.n_ff_expert as u64;
        let topk = cfg.n_expert_used.min(cfg.n_expert).max(1) as u64;
        let scores = cfg.n_head as u64 * capacity as u64;
        let pairs = GPU_BATCH_TOKENS as u64 * topk;

        // Actual decode ActLayout regions + staging + MoE per-runner buffers.
        let act_floats = 4 * e + q_dim + kv_dim + v_dim + o_dim + ff + vocab + scores + ne;
        let staging = vocab * 4 * GPU_VERIFY_ROWS as u64;
        let route = pairs * 4 * 4;
        let moe_act = pairs * ffe * 4;
        let moe_tmp = pairs * e * 4;
        let router_staging = GPU_BATCH_TOKENS as u64 * ne * 4;
        let params_upper = moe_params_arena_bytes_upper();
        assert_eq!(
            params_upper,
            MAX_UNIFORM_ALIGNMENT_BYTES as u64 * (2 * MOE_WAVE_GROUP_CAP as u64 + 1)
        );
        let fast_params_upper = moe_fast_params_bytes_upper(cfg.n_layer);
        assert_eq!(
            fast_params_upper,
            (1 + 5 * cfg.n_layer as u64) * MAX_UNIFORM_ALIGNMENT_BYTES as u64
        );
        // Phase 2C-1 partial pinned plans allocate the same fast-params buffer
        // sized by GPU layers and fill only 0..pinned_layers blocks, so the
        // existing n_layer upper bound covers them with no scratch delta.
        let partial_slot = crate::moe_cache::ExpertSlotLayout::new(&cfg, fmt)
            .unwrap()
            .slot_bytes;
        let partial_plan = crate::moe_cache::plan_expert_cache_storage_pinned(
            &cfg,
            crate::moe_cache::ExpertStorageMode::Packed(fmt),
            cfg.n_layer,
            (ne + 1) * partial_slot,
            crate::moe_cache::MoePoolLimits {
                max_buffer_size: 1 << 34,
                max_storage_binding_size: 1 << 32,
            },
            true,
        )
        .unwrap();
        assert!(partial_plan.is_partial_pinned());
        assert!(partial_plan.pinned_layers >= 1);
        let partial_fast_params_bytes = (1u64 + 5u64 * partial_plan.pinned_layers as u64)
            .saturating_mul(MAX_UNIFORM_ALIGNMENT_BYTES as u64);
        assert!(partial_fast_params_bytes <= fast_params_upper);
        assert_eq!(
            fast_params_upper,
            (1u64 + 5u64 * cfg.n_layer as u64) * MAX_UNIFORM_ALIGNMENT_BYTES as u64
        );
        // MoE aux includes the shared 33,920-byte IQ table buffer exactly
        // once per shared context (not per runner slot).
        let aux_without_tables = estimate_aux_bytes(&gguf, &cfg);
        assert_eq!(
            input.aux_bytes,
            aux_without_tables + crate::moe_cache::MOE_RAW_TABLES_BYTES
        );
        assert_eq!(input.aux_bytes, aux_without_tables + 33_920);
        let input_more_slots =
            build_input(&gguf, &cfg, capacity, slots + 2, fmt, KvCacheType::F16, MIB).unwrap();
        assert_eq!(
            input_more_slots.aux_bytes, input.aux_bytes,
            "shared raw IQ table aux must not scale with runner slots"
        );
        let decode_lower = act_floats * 4
            + staging
            + route
            + moe_act
            + moe_tmp
            + router_staging
            + params_upper
            + fast_params_upper;
        assert!(
            input.decode_scratch_per_slot >= decode_lower,
            "decode scratch {} < lower bound {decode_lower}",
            input.decode_scratch_per_slot
        );
        // Planner adds only the small state/params slack to the upper bound.
        let expected_decode = decode_lower + 512;
        assert_eq!(input.decode_scratch_per_slot, expected_decode);
        // Staging must include all VERIFY_MAX rows, not a single vocab row.
        let staging_old = vocab * 4;
        assert!(staging >= staging_old * GPU_VERIFY_ROWS as u64);
        assert!(input.decode_scratch_per_slot >= staging * slots as u64);

        // Actual batch layout regions (including VERIFY_MAX logits rows and
        // MoE router logits) plus batch uniform arena at supported alignments.
        let batch_floats = GPU_BATCH_TOKENS as u64 * (4 * e + q_dim + kv_dim + v_dim + o_dim + ff)
            + GPU_BATCH_TOKENS as u64 * ne
            + GPU_VERIFY_ROWS as u64 * vocab
            + scores;
        // Dense layer item count upper bound (with QK norm): 44 ops/layer;
        // MoE uses 43; assistant test asserts planner's 48/layer + 16 slack.
        let actual_layer_slots = 44u64 * cfg.n_layer as u64 + 4;
        let batch_lower = batch_floats * 4;
        assert!(
            input.batch_scratch_per_slot >= batch_lower + actual_layer_slots * 64 + 16,
            "batch scratch {} < lower {}",
            input.batch_scratch_per_slot,
            batch_lower + actual_layer_slots * 64 + 16
        );
        let max_batch_arena = ((16 + GPU_BATCH_TOKENS) as u64 * cfg.n_layer as u64 + 16)
            * MAX_UNIFORM_ALIGNMENT_BYTES as u64;
        assert!(
            input.batch_scratch_per_slot
                >= batch_lower + actual_layer_slots * MAX_UNIFORM_ALIGNMENT_BYTES as u64 + 16
        );
        assert!(
            input.batch_scratch_per_slot
                < batch_lower + max_batch_arena + MAX_UNIFORM_ALIGNMENT_BYTES as u64
        );

        // Params arena upper bound covers concrete device alignments, including
        // >256-byte alignment (1024/2048/4096) and the 64-group wave cap.
        for align in [64usize, 128, 256, 512, 1024, 2048, 4096] {
            let stride = align.max(64);
            let uniform_limit = 65536usize;
            let max_params = (uniform_limit - 64) / stride + 1;
            let wave_uniform = ((max_params - 1) / 2).max(1);
            let wave_cap = wave_uniform.min(16).min(64).max(1);
            let actual = stride as u64 * (2 * wave_cap as u64 + 1);
            assert!(
                actual <= params_upper,
                "align {align}: actual arena {actual} > upper {params_upper}"
            );
            let batch_actual = stride as u64 * actual_layer_slots;
            assert!(batch_actual <= max_batch_arena);
            if align == 4096 {
                assert_eq!(params_upper, 4096 * (2 * 64 + 1));
                assert!(batch_actual <= max_batch_arena);
            }
        }
        // Unsupported alignment bound is explicit and covered by runtime check.
        assert_eq!(MAX_UNIFORM_ALIGNMENT_BYTES, 4096);
    }

    #[test]
    fn planner_moe_scratch_counts_minimum_one_topk_when_configured_zero() {
        // Runtime `MoeRunnerState::new` sizes route/moe_act/moe_tmp with
        // `n_expert_used.min(n_expert).max(1)` pairs; planner scratch must not
        // shrink below one pair per batch token when a config sets top-k to 0.
        let (gguf, cfg) = tiny_moe_fixture("planner-moe-topk-zero");
        let fmt = GpuWeightFormat::F16;
        let base = build_input(&gguf, &cfg, 64, 1, fmt, KvCacheType::F16, MIB).unwrap();
        let mut cfg_zero = cfg.clone();
        cfg_zero.n_expert_used = 0;
        let zero = build_input(&gguf, &cfg_zero, 64, 1, fmt, KvCacheType::F16, MIB).unwrap();
        let mut cfg_one = cfg.clone();
        cfg_one.n_expert_used = 1;
        let one = build_input(&gguf, &cfg_one, 64, 1, fmt, KvCacheType::F16, MIB).unwrap();
        // top-k 0 clamps up to 1, matching top-k 1 exactly instead of omitting
        // the per-pair MoE scratch.
        assert_eq!(zero.decode_scratch_per_slot, one.decode_scratch_per_slot);
        assert_eq!(zero.batch_scratch_per_slot, one.batch_scratch_per_slot);
        let per_pair = 4 * 4 + (cfg.n_ff_expert as u64 + cfg.n_embd as u64) * 4;
        let per_topk = GPU_BATCH_TOKENS as u64 * per_pair;
        let topk_base = cfg.n_expert_used.min(cfg.n_expert).max(1) as u64;
        assert_eq!(
            base.decode_scratch_per_slot - zero.decode_scratch_per_slot,
            (topk_base - 1) * per_topk
        );
    }

    #[test]
    fn planner_moe_raw_expert_format_uses_raw_slot_bytes_and_breakdown() {
        use crate::moe_cache::{RawExpertKind, RawQuantType};
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
        let spec = TinyMoeSpec::raw_moe("qwen3moe", GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("planner-moe-raw", &spec);
        let budget_mib = 64u64;
        let raw_kind = RawExpertKind {
            gate_ty: RawQuantType::Q4_K,
            down_ty: RawQuantType::Q6_K,
        };
        let raw_storage = ExpertStorageMode::Raw(raw_kind);
        let raw_slot = ExpertSlotLayout::from_storage(&cfg, raw_storage)
            .unwrap()
            .slot_bytes;
        let packed_slot = ExpertSlotLayout::new(&cfg, GpuWeightFormat::F16)
            .unwrap()
            .slot_bytes;
        assert_eq!(raw_slot, 128_000);
        assert_eq!(packed_slot, 393_216);
        let keys = (cfg.n_layer * cfg.n_expert) as u64;

        // Auto selects raw for Q4_K gate/up + Q6_K down; the default cache is
        // capped at keys * raw_slot, and the breakdown names the raw types.
        let auto = plan_moe_gpu_layers_with_format(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            budget_mib,
            None,
            MoeExpertFormat::Auto,
        )
        .unwrap();
        assert_eq!(auto.plan.moe_storage, Some(raw_storage));
        assert_eq!(auto.plan.gpu_layers, cfg.n_layer);
        assert_eq!(auto.cache_bytes, keys * raw_slot);
        assert_eq!(auto.plan.moe_cache_bytes, Some(keys * raw_slot));
        assert!(auto.plan.total_bytes <= budget_mib * MIB);
        let breakdown = auto.plan.breakdown();
        assert!(breakdown.contains("moe cache"), "{breakdown}");
        assert!(
            breakdown.contains("moe experts raw Q4_K/Q6_K"),
            "{breakdown}"
        );
        let raw_total = auto.plan.total_bytes;

        // Explicit packed f16 forces the packed slot size and omits raw text.
        let packed = plan_moe_gpu_layers_with_format(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            budget_mib,
            None,
            MoeExpertFormat::F16,
        )
        .unwrap();
        assert_eq!(
            packed.plan.moe_storage,
            Some(ExpertStorageMode::Packed(GpuWeightFormat::F16))
        );
        assert_eq!(packed.cache_bytes, keys * packed_slot);
        assert!(packed.cache_bytes > auto.cache_bytes);
        assert!(packed.plan.total_bytes > raw_total);
        assert!(!packed.plan.breakdown().contains("moe experts raw"));

        // Explicit Q8_0 packed format forces packed q8_0 slots.
        let packed_q8 = plan_moe_gpu_layers_with_format(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            budget_mib,
            None,
            MoeExpertFormat::Q8_0,
        )
        .unwrap();
        assert_eq!(
            packed_q8.plan.moe_storage,
            Some(ExpertStorageMode::Packed(GpuWeightFormat::Q8_0))
        );
        assert!(packed_q8.cache_bytes > auto.cache_bytes);

        // Fixed-plan cache sizing also uses raw slot bytes.
        let auto_fixed = plan_moe_cache_bytes_with_format(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            cfg.n_layer,
            budget_mib,
            None,
            MoeExpertFormat::Auto,
        )
        .unwrap();
        assert_eq!(auto_fixed, keys * raw_slot);
        let packed_fixed = plan_moe_cache_bytes_with_format(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            cfg.n_layer,
            budget_mib,
            None,
            MoeExpertFormat::F16,
        )
        .unwrap();
        assert_eq!(packed_fixed, keys * packed_slot);

        // Raw storage needs only ~1.1 MiB here; a budget between raw and
        // packed key-space caps keeps all keys in raw but only some in packed.
        let budget_mib = 4u64;
        let raw_4 = plan_moe_gpu_layers_with_format(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            budget_mib,
            None,
            MoeExpertFormat::Auto,
        )
        .unwrap();
        let packed_4 = plan_moe_gpu_layers_with_format(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            budget_mib,
            None,
            MoeExpertFormat::F16,
        )
        .unwrap();
        assert!(raw_4.plan.gpu_layers >= packed_4.plan.gpu_layers);
        assert_eq!(raw_4.plan.moe_storage, Some(raw_storage));
        assert_eq!(
            packed_4.plan.moe_storage,
            Some(ExpertStorageMode::Packed(GpuWeightFormat::F16))
        );
        assert!(raw_4.cache_bytes > 0 && raw_4.cache_bytes <= keys * raw_slot);
        assert!(packed_4.cache_bytes > 0 && packed_4.cache_bytes <= keys * packed_slot);

        // Explicit Raw errors on an F32-source fixture; Auto falls back.
        let (f32_gguf, f32_cfg) = tiny_moe_fixture("planner-moe-raw-fallback");
        let err = plan_moe_gpu_layers_with_format(
            &f32_gguf,
            &f32_cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            budget_mib,
            None,
            MoeExpertFormat::Raw,
        )
        .unwrap_err();
        assert!(err.to_string().contains("--moe-expert-format raw"), "{err}");
        let packed_auto = plan_moe_gpu_layers_with_format(
            &f32_gguf,
            &f32_cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            budget_mib,
            None,
            MoeExpertFormat::Auto,
        )
        .unwrap();
        assert_eq!(
            packed_auto.plan.moe_storage,
            Some(ExpertStorageMode::Packed(GpuWeightFormat::F16))
        );

        // Low-bit, batch-2 and batch-3 raw types use their smaller slot bytes
        // for planning, key counts and breakdown labels (e=ffe=256, keys=8;
        // 1 block/row for 256-value types, 2 for Q1_0/PTQ1_0, 4 for Q2_0 and
        // NVFP4, and 8 for 32-value types).
        for (tag, gate_ty, down_ty, label) in [
            (
                "planner-moe-lowbit-q2k-q6k",
                GgmlType::Q2_K,
                GgmlType::Q6_K,
                "Q2_K/Q6_K",
            ),
            (
                "planner-moe-lowbit-iq2xxs-iq2s",
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_S,
                "IQ2_XXS/IQ2_S",
            ),
            (
                "planner-moe-lowbit-iq1s-iq1m",
                GgmlType::IQ1_S,
                GgmlType::IQ1_M,
                "IQ1_S/IQ1_M",
            ),
            (
                "planner-moe-batch2-q4_1-q5_1",
                GgmlType::Q4_1,
                GgmlType::Q5_1,
                "Q4_1/Q5_1",
            ),
            (
                "planner-moe-batch2-q8_k-iq4_nl",
                GgmlType::Q8_K,
                GgmlType::IQ4_NL,
                "Q8_K/IQ4_NL",
            ),
            (
                "planner-moe-batch2-q2_0-q1_0",
                GgmlType::Q2_0,
                GgmlType::Q1_0,
                "Q2_0/Q1_0",
            ),
            (
                "planner-moe-batch2-iq3_xxs-iq3_s",
                GgmlType::IQ3_XXS,
                GgmlType::IQ3_S,
                "IQ3_XXS/IQ3_S",
            ),
            (
                "planner-moe-batch2-iq3_s-iq3_s",
                GgmlType::IQ3_S,
                GgmlType::IQ3_S,
                "IQ3_S/IQ3_S",
            ),
            (
                "planner-moe-batch3-tq1_0-tq2_0",
                GgmlType::TQ1_0,
                GgmlType::TQ2_0,
                "TQ1_0/TQ2_0",
            ),
            (
                "planner-moe-batch3-tq1_0-ptq1_0",
                GgmlType::TQ1_0,
                GgmlType::PTQ1_0,
                "TQ1_0/PTQ1_0",
            ),
            (
                "planner-moe-batch3-nvfp4-tq2_0",
                GgmlType::NVFP4,
                GgmlType::TQ2_0,
                "NVFP4/TQ2_0",
            ),
            (
                "planner-moe-batch3-ptq1_0-nvfp4",
                GgmlType::PTQ1_0,
                GgmlType::NVFP4,
                "PTQ1_0/NVFP4",
            ),
        ] {
            let spec =
                TinyMoeSpec::raw_moe_with_dims("qwen3moe", gate_ty, gate_ty, down_ty, 256, 256);
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            let kind = RawExpertKind {
                gate_ty: RawQuantType::from_ggml(gate_ty).unwrap(),
                down_ty: RawQuantType::from_ggml(down_ty).unwrap(),
            };
            let storage = ExpertStorageMode::Raw(kind);
            let raw_slot = ExpertSlotLayout::from_storage(&cfg, storage)
                .unwrap()
                .slot_bytes;
            let f16_slot = ExpertSlotLayout::new(&cfg, GpuWeightFormat::F16)
                .unwrap()
                .slot_bytes;
            assert!(raw_slot < f16_slot, "{tag}: {raw_slot} vs {f16_slot}");
            let keys = (cfg.n_layer * cfg.n_expert) as u64;
            let plan = plan_moe_gpu_layers_with_format(
                &gguf,
                &cfg,
                64,
                1,
                GpuWeightFormat::F16,
                KvCacheType::F16,
                64,
                None,
                MoeExpertFormat::Auto,
            )
            .unwrap();
            assert_eq!(plan.plan.moe_storage, Some(storage), "{tag}");
            assert_eq!(plan.plan.gpu_layers, cfg.n_layer, "{tag}");
            assert_eq!(plan.cache_bytes, keys * raw_slot, "{tag}");
            assert_eq!(plan.plan.moe_cache_bytes, Some(keys * raw_slot), "{tag}");
            assert!(keys * raw_slot < keys * f16_slot, "{tag}");
            let breakdown = plan.plan.breakdown();
            let want = format!("moe experts raw {label}");
            assert!(breakdown.contains(&want), "{tag}: {breakdown}");
            // Same expert budget fits strictly more low-bit keys than f16.
            assert!(
                (keys * f16_slot) / raw_slot > keys,
                "{tag}: no key-count benefit"
            );
        }
    }

    #[test]
    fn planner_moe_raw_zero_gpu_layer_plan_does_not_carry_raw_storage() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
        let spec = TinyMoeSpec::raw_moe_with_dims(
            "qwen3moe",
            GgmlType::Q4_K,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            512,
            768,
        );
        let (gguf, cfg) = write_tiny_moe_model_in_memory("planner-moe-raw-zero", &spec);
        // 1 MiB cannot fit even one GPU layer of dense attention weights.
        let plan = plan_moe_gpu_layers_with_format(
            &gguf,
            &cfg,
            64,
            1,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            1,
            None,
            MoeExpertFormat::Auto,
        )
        .unwrap();
        assert_eq!(plan.plan.gpu_layers, 0);
        assert_eq!(plan.cache_bytes, 0);
        assert_eq!(plan.plan.moe_cache_bytes, None);
        assert_eq!(
            plan.plan.moe_storage, None,
            "0-layer Auto CPU plan must not claim raw expert storage"
        );
        let breakdown = plan.plan.breakdown();
        assert!(!breakdown.contains("moe experts raw"), "{breakdown}");
        assert!(!breakdown.contains("moe cache"), "{breakdown}");
        assert!(
            !plan.plan.summary().contains("raw"),
            "{}",
            plan.plan.summary()
        );
    }
}
