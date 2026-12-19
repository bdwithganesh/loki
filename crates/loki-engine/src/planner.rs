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
//!   sum as a conservative upper bound;
//! * per-slot KV caches for the GPU-resident layers in the selected KV format;
//! * per-slot activation/staging scratch (plus the batched-prefill scratch
//!   when all layers are on the GPU);
//! * a safety margin ([`VRAM_HEADROOM_PERCENT`]) for allocator/driver overhead.
//!
//! All math lives in [`plan_from_components`] so it can be tested with
//! synthetic sizes without a GPU or a GGUF file.

use loki_gguf::{GgufFile, TensorInfo};

use crate::config::{GpuWeightFormat, KvCacheType, ModelConfig};
use crate::weights::layer_flags;
use crate::EngineError;

/// Default VRAM budget for `--gpu-layers auto` when `--vram-budget-mib` is not
/// given (12 GiB, a safe fit for a 16 GB card after display/driver use).
pub const DEFAULT_VRAM_BUDGET_MIB: u64 = 12288;
/// Safety margin added on top of the estimated allocations.
pub const VRAM_HEADROOM_PERCENT: u64 = 10;
/// Tokens per batched GPU prefill chunk (matches `gpu.rs`).
pub const GPU_BATCH_TOKENS: usize = 32;
/// Per-buffer allocation alignment assumed by the estimate.
const BUFFER_ALIGNMENT: u64 = 256;
/// Bytes in one MiB.
pub const MIB: u64 = 1024 * 1024;

const LAYER_WEIGHT_SUFFIXES: [&str; 7] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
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
    let headroom = if input.headroom_percent == 0 {
        0
    } else {
        let raw = (subtotal as u128)
            .saturating_mul(input.headroom_percent as u128)
            .saturating_add(99)
            / 100;
        raw.min(u64::MAX as u128) as u64
    };
    CandidateTotals {
        weights,
        kv,
        scratch,
        aux,
        headroom,
        total: subtotal.saturating_add(headroom),
    }
}

/// Estimated total bytes for a candidate with `n` GPU layers.
pub fn plan_total_for(input: &GpuPlanInput, n: usize) -> u64 {
    candidate_totals(input, n.min(input.n_layer)).total
}

/// Choose the largest `n` in `0..=n_layer` whose estimated total fits the
/// budget. `n == 0` always fits a positive budget (pure CPU).
pub fn plan_from_components(input: &GpuPlanInput) -> Result<GpuPlan, EngineError> {
    if input.budget_bytes == 0 {
        return Err(EngineError::Inference(
            "VRAM budget must be positive (got 0 bytes)".into(),
        ));
    }
    if input.n_layer == 0 {
        return Err(EngineError::Inference(
            "GPU layer planner requires a model with at least one layer".into(),
        ));
    }
    if input.layer_weight_bytes.len() != input.n_layer {
        return Err(EngineError::Inference(format!(
            "GPU layer planner expected {} per-layer weight sizes, got {}",
            input.n_layer,
            input.layer_weight_bytes.len()
        )));
    }
    if input.slots == 0 {
        return Err(EngineError::Inference(
            "GPU layer planner requires at least one slot".into(),
        ));
    }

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
    let e = cfg.n_embd as u64;
    let q_dim = cfg.q_dim() as u64;
    let kv_dim = cfg.kv_dim() as u64;
    let v_dim = (cfg.n_head_kv * cfg.value_len) as u64;
    let o_dim = cfg.o_dim() as u64;
    let ff = cfg.n_ff.max(cfg.n_ff_expert) as u64;
    let vocab = cfg.n_vocab as u64;
    let n_head = cfg.n_head as u64;

    let mut layer_weight_bytes = Vec::with_capacity(cfg.n_layer);
    for l in 0..cfg.n_layer {
        let mut sum = 0u64;
        for suffix in LAYER_WEIGHT_SUFFIXES {
            let name = format!("blk.{l}.{suffix}");
            let info = gguf
                .tensor(&name)
                .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
            sum = sum.saturating_add(tensor_gpu_bytes(info, weight_format)?);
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
    let decode_floats = e
        .saturating_mul(3)
        .saturating_add(q_dim)
        .saturating_add(kv_dim)
        .saturating_add(v_dim)
        .saturating_add(o_dim)
        .saturating_add(ff)
        .saturating_add(vocab)
        .saturating_add(scores_floats);
    let staging_bytes = vocab.saturating_mul(4);
    // Decode act buffer + staging + state/uniform params.
    let decode_scratch_per_slot = decode_floats
        .saturating_mul(4)
        .saturating_add(staging_bytes)
        .saturating_add(512);

    // Batched prefill scratch (only allocated when first_layer == 0).
    let batch_floats = (GPU_BATCH_TOKENS as u64)
        .saturating_mul(
            e.saturating_mul(4)
                .saturating_add(q_dim)
                .saturating_add(kv_dim)
                .saturating_add(v_dim)
                .saturating_add(o_dim)
                .saturating_add(ff),
        )
        .saturating_add(scores_floats);
    let batch_params_bytes = (cfg.n_layer as u64)
        .saturating_mul((16 + GPU_BATCH_TOKENS) as u64)
        .saturating_mul(64)
        .saturating_add(1024);
    let batch_scratch_per_slot = batch_floats
        .saturating_mul(4)
        .saturating_add(batch_params_bytes)
        .saturating_add(16)
        .saturating_add((GPU_BATCH_TOKENS as u64) * 4);

    Ok(GpuPlanInput {
        n_layer: cfg.n_layer,
        layer_weight_bytes,
        head_weight_bytes,
        embed_weight_bytes,
        aux_bytes: estimate_aux_bytes(gguf, cfg),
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
}
