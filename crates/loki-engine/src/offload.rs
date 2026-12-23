//! Unified tiered-offload policy and roofline planner.
//!
//! This module is pure (no GPU or file I/O): it turns model geometry plus an
//! [`OffloadPolicy`] into a deterministic [`TierPlan`] describing which tiers
//! (`vram`, `ram`, NVMe `disk`) serve the active bytes of each decoded token,
//! how many layers live on the GPU, which budgets are consumed, and a bandwidth
//! roofline estimate.
//!
//! # Modes
//!
//! * [`OffloadMode::Cpu`] — AVX-512 CPU, mmap-backed weights, optional host
//!   RAM LRU cache for routed experts.
//! * [`OffloadMode::Gpu`] — all layers + output head resident in VRAM.
//! * [`OffloadMode::CpuGpu`] — layer split: last `N` layers + head in VRAM,
//!   CPU prefix in host RAM (existing hybrid backend).
//! * [`OffloadMode::GpuRam`] — GPU suffix in VRAM plus a host RAM LRU tier for
//!   the CPU prefix's routed experts (MoE) or host-RAM prefix (dense hybrid).
//! * [`OffloadMode::GpuDisk`] — GPU compute with a disk tier: dense paged KV on
//!   NVMe (`--kv-page-dir`), or MoE routed professionals streamed from the
//!   `--moe-expert-dir` pack through the prefetch ring.
//! * [`OffloadMode::CpuDisk`] — AVX-512 CPU with MoE routed experts streamed
//!   from an NVMe record pack (`--moe-expert-dir`) through the bounded
//!   double/triple-buffered prefetch ring; dense models use the mmap page
//!   cache as their demand-paged disk tier.
//! * [`OffloadMode::Auto`] — pick the best mode the budgets can support.
//!
//! # Roofline honesty
//!
//! The estimates in [`RooflineEstimate`] are **bandwidth rooflines**: bytes
//! moved per decoded token divided by the tier bandwidths below. They ignore
//! kernel efficiency, routing skew, latency, prefill work, and KV-cache
//! traffic beyond the route split, so they are upper bounds (except
//! `tokens_per_sec_disk_bound`, which is NVMe-bandwidth limited for streamed
//! bytes). The defaults are conservative workstation constants:
//!
//! * VRAM: 600 GB/s (RTX 4080 class);
//! * host RAM: 55 GB/s effective (dual-channel DDR5);
//! * NVMe: 14.7 GB/s (~13.7 GiB/s sequential Gen5);
//! * PCIe host↔device streaming: 32 GB/s effective.
//!
//! Reaching 150–300 tok/s for large dense models requires more than bandwidth:
//! see `docs/OFFLOADING.md` for the tiering/speculation/active-parameter
//! analysis.

use std::path::PathBuf;

use loki_gguf::GgufFile;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{GpuWeightFormat, KvCacheType, ModelConfig};
use crate::planner::{tensor_gpu_bytes, DEFAULT_VRAM_BUDGET_MIB, MIB};

/// RTX 4080-class VRAM bandwidth in GB/s (decimal).
pub const TIER_VRAM_BW_GBPS: f64 = 600.0;
/// Effective dual-channel DDR5 host bandwidth in GB/s.
pub const TIER_RAM_BW_GBPS: f64 = 55.0;
/// Practical host RAM ↔ GPU streaming bandwidth in GB/s.
pub const TIER_PCIE_BW_GBPS: f64 = 32.0;
/// NVMe sequential bandwidth in GB/s (13.7 GiB/s ≈ 14.7 GB/s).
pub const TIER_DISK_BW_GBPS: f64 = 14.7;
/// Planning scratch reserve for GPU kernels/staging per GPU plan.
pub const GPU_PLANNING_SCRATCH_BYTES: u64 = 32 * MIB;
/// Headroom applied to GPU residency checks, matching the dense planner's 10%.
pub const GPU_PLANNING_HEADROOM_PERCENT: u64 = 10;
/// Default prefetch-ring depth for disk streaming.
pub const DEFAULT_PREFETCH_SLOTS: u32 = 2;
pub const MIN_PREFETCH_SLOTS: u32 = 2;
pub const MAX_PREFETCH_SLOTS: u32 = 4;

/// Requested offload tiering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum OffloadMode {
    #[default]
    #[serde(rename = "auto")]
    Auto,
    #[serde(rename = "cpu")]
    Cpu,
    #[serde(rename = "gpu")]
    Gpu,
    #[serde(rename = "gpu+ram")]
    GpuRam,
    #[serde(rename = "cpu+gpu")]
    CpuGpu,
    #[serde(rename = "gpu+disk")]
    GpuDisk,
    #[serde(rename = "cpu+disk")]
    CpuDisk,
}

impl OffloadMode {
    pub fn as_str(self) -> &'static str {
        match self {
            OffloadMode::Auto => "auto",
            OffloadMode::Cpu => "cpu",
            OffloadMode::Gpu => "gpu",
            OffloadMode::GpuRam => "gpu+ram",
            OffloadMode::CpuGpu => "cpu+gpu",
            OffloadMode::GpuDisk => "gpu+disk",
            OffloadMode::CpuDisk => "cpu+disk",
        }
    }

    /// True for modes that place compute or weights on the GPU.
    pub fn uses_gpu(self) -> bool {
        matches!(
            self,
            OffloadMode::Gpu | OffloadMode::GpuRam | OffloadMode::CpuGpu | OffloadMode::GpuDisk
        )
    }

    /// True for modes that require a host-RAM tier budget.
    pub fn requires_ram(self) -> bool {
        matches!(self, OffloadMode::GpuRam)
    }
}

impl std::fmt::Display for OffloadMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for OffloadMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase().replace('-', "+");
        match norm.as_str() {
            "auto" => Ok(OffloadMode::Auto),
            "cpu" => Ok(OffloadMode::Cpu),
            "gpu" => Ok(OffloadMode::Gpu),
            "gpu+ram" | "gpu+host" | "vram+ram" => Ok(OffloadMode::GpuRam),
            "cpu+gpu" | "gpu+cpu" | "hybrid" => Ok(OffloadMode::CpuGpu),
            "gpu+disk" | "gpu+nvme" | "gpu+ssd" => Ok(OffloadMode::GpuDisk),
            "cpu+disk" | "cpu+nvme" | "cpu+ssd" => Ok(OffloadMode::CpuDisk),
            _ => Err(format!(
                "invalid offload mode '{s}' (expected auto, cpu, gpu, gpu+ram, cpu+gpu, gpu+disk, or cpu+disk)"
            )),
        }
    }
}

/// Tiering policy/budgets supplied by the engine options.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OffloadPolicy {
    pub mode: OffloadMode,
    /// VRAM budget in MiB (`None` uses [`DEFAULT_VRAM_BUDGET_MIB`]).
    pub vram_budget_mib: Option<u64>,
    /// General host-RAM budget in MiB.
    pub ram_budget_mib: Option<u64>,
    /// Routed-expert host RAM cache budget in MiB (overrides `ram_budget_mib`
    /// for the expert tier; `Some(0)` disables the expert cache).
    pub moe_host_cache_mib: Option<u64>,
    /// Directory for the on-disk expert record pack (`--moe-expert-dir`).
    pub disk_dir: Option<PathBuf>,
    /// Prefetch ring depth (0 = default 2).
    pub prefetch_slots: u32,
    /// True when a paged GPU KV disk tier (`--kv-page-dir`) is configured.
    pub paged_kv: bool,
}

impl OffloadPolicy {
    /// Effective host RAM cache budget in MiB for the expert/weight tier.
    pub fn effective_ram_budget_mib(&self) -> Option<u64> {
        self.moe_host_cache_mib.or(self.ram_budget_mib)
    }

    /// True when the policy requests any offload feature beyond defaults.
    pub fn is_explicit(&self) -> bool {
        self.mode != OffloadMode::Auto
            || self.ram_budget_mib.is_some()
            || self.moe_host_cache_mib.is_some()
            || self.disk_dir.is_some()
            || self.prefetch_slots != 0
    }

    pub fn resolved_prefetch_slots(&self) -> Result<u32, OffloadError> {
        let slots = if self.prefetch_slots == 0 {
            DEFAULT_PREFETCH_SLOTS
        } else {
            self.prefetch_slots
        };
        if !(MIN_PREFETCH_SLOTS..=MAX_PREFETCH_SLOTS).contains(&slots) {
            return Err(OffloadError::InvalidPolicy(format!(
                "prefetch slots must be in {MIN_PREFETCH_SLOTS}..={MAX_PREFETCH_SLOTS} (got {slots})"
            )));
        }
        Ok(slots)
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum OffloadError {
    #[error("invalid offload policy: {0}")]
    InvalidPolicy(String),
    #[error("impossible offload plan ({mode}): {message}")]
    Impossible { mode: OffloadMode, message: String },
}

/// Model geometry used by the pure tier planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierGeometry {
    pub architecture: String,
    pub n_layer: usize,
    /// Routed experts per layer (`0` for dense models).
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// Total on-disk (quantized) weight bytes per layer, including routed
    /// experts for MoE layers.
    pub layer_weight_bytes: Vec<u64>,
    /// Routed-expert weight bytes per layer (all experts; `0` for dense).
    pub layer_expert_bytes: Vec<u64>,
    /// Non-expert (attention/norm/router) weight bytes per layer.
    pub layer_non_expert_bytes: Vec<u64>,
    /// GPU-format (uploaded/precision) weight bytes per layer, including
    /// routed experts for MoE layers.
    pub layer_gpu_bytes: Vec<u64>,
    /// GPU-format routed-expert weight bytes per layer (`0` for dense).
    pub layer_expert_gpu_bytes: Vec<u64>,
    /// Largest single routed-expert record size (`0` for dense).
    pub expert_bytes: u64,
    /// GPU-format size of the largest single routed expert (`0` for dense).
    pub gpu_expert_bytes: u64,
    /// Output-head matrix bytes in the source quantized file.
    pub head_bytes: u64,
    /// GPU-format output-head matrix bytes.
    pub gpu_head_bytes: u64,
    /// Token-embedding table bytes (diagnostic).
    pub embed_bytes: u64,
    /// KV cache bytes for one layer, one slot, at `context_capacity`.
    pub kv_bytes_per_layer_per_slot: u64,
    pub slots: usize,
    pub context_capacity: usize,
}

impl TierGeometry {
    pub fn is_moe(&self) -> bool {
        self.n_expert > 0 && self.layer_expert_bytes.iter().any(|&b| b > 0)
    }

    pub fn total_layer_bytes(&self) -> u64 {
        self.layer_weight_bytes.iter().copied().sum()
    }

    pub fn total_expert_bytes(&self) -> u64 {
        self.layer_expert_bytes.iter().copied().sum()
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.total_layer_bytes().saturating_add(self.head_bytes)
    }

    pub fn total_gpu_weight_bytes(&self) -> u64 {
        self.layer_gpu_bytes
            .iter()
            .copied()
            .sum::<u64>()
            .saturating_add(self.gpu_head_bytes)
    }

    pub fn kv_bytes_total(&self) -> u64 {
        self.kv_bytes_per_layer_per_slot
            .saturating_mul(self.n_layer as u64)
            .saturating_mul(self.slots.max(1) as u64)
    }

    /// Active weight bytes read per decoded token (dense: every layer + head;
    /// MoE: non-expert + `n_expert_used` of `n_expert` routed experts per
    /// layer + head). KV-cache reads are not included.
    pub fn active_weight_bytes_per_token(&self) -> u64 {
        self.active_layer_weights().into_iter().sum::<u64>() + self.head_bytes
    }

    /// Per-layer active weight bytes for one decoded token.
    pub fn active_layer_weights(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.n_layer);
        for l in 0..self.n_layer {
            let non = *self.layer_non_expert_bytes.get(l).unwrap_or(&0);
            let exp = *self.layer_expert_bytes.get(l).unwrap_or(&0);
            let active = if self.is_moe() && self.n_expert > 0 {
                let used = self.n_expert_used.min(self.n_expert) as u64;
                let exp_active = exp
                    .saturating_mul(used)
                    .saturating_add(self.n_expert as u64 - 1)
                    / self.n_expert as u64;
                non.saturating_add(exp_active)
            } else {
                non.saturating_add(exp)
            };
            out.push(active);
        }
        out
    }

    /// GPU-format active weight bytes per decoded token (used for VRAM
    /// residency/roofline accounting; `f16` uploads are ~2 bytes/value even
    /// when the source GGUF is 4-bit).
    pub fn active_gpu_weight_bytes_per_token(&self) -> u64 {
        self.active_gpu_layer_weights()
            .into_iter()
            .sum::<u64>()
            .saturating_add(self.gpu_head_bytes)
    }

    pub fn active_gpu_layer_weights(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.n_layer);
        for l in 0..self.n_layer {
            let total = *self.layer_gpu_bytes.get(l).unwrap_or(&0);
            let exp = *self.layer_expert_gpu_bytes.get(l).unwrap_or(&0);
            let non = total.saturating_sub(exp);
            let active = if self.is_moe() && self.n_expert > 0 {
                let used = self.n_expert_used.min(self.n_expert) as u64;
                let exp_active = exp
                    .saturating_mul(used)
                    .saturating_add(self.n_expert as u64 - 1)
                    / self.n_expert as u64;
                non.saturating_add(exp_active)
            } else {
                total
            };
            out.push(active);
        }
        out
    }

    pub fn layer_non_expert_gpu_bytes(&self) -> Vec<u64> {
        (0..self.n_layer)
            .map(|l| {
                let total = *self.layer_gpu_bytes.get(l).unwrap_or(&0);
                let exp = *self.layer_expert_gpu_bytes.get(l).unwrap_or(&0);
                total.saturating_sub(exp)
            })
            .collect()
    }

    /// GPU-format weight bytes for one layer when placed on the GPU
    /// (`include_experts = false` excludes routed experts for MoE plans).
    pub fn gpu_layer_bytes(&self, layer: usize, include_experts: bool) -> u64 {
        let total = *self
            .layer_gpu_bytes
            .get(layer)
            .unwrap_or_else(|| self.layer_weight_bytes.get(layer).unwrap_or(&0));
        if include_experts {
            total
        } else if self.is_moe() {
            total.saturating_sub(*self.layer_expert_gpu_bytes.get(layer).unwrap_or(&0))
        } else {
            total
        }
    }

    /// Build geometry for a synthetic dense model (tests/benchmarks).
    pub fn synthetic_dense(
        n_layer: usize,
        layer_bytes: u64,
        head_bytes: u64,
        kv_bytes_per_layer_per_slot: u64,
    ) -> Self {
        Self {
            architecture: "synthetic-dense".to_string(),
            n_layer,
            n_expert: 0,
            n_expert_used: 0,
            layer_weight_bytes: vec![layer_bytes; n_layer],
            layer_expert_bytes: vec![0; n_layer],
            layer_non_expert_bytes: vec![layer_bytes; n_layer],
            layer_gpu_bytes: vec![layer_bytes; n_layer],
            layer_expert_gpu_bytes: vec![0; n_layer],
            expert_bytes: 0,
            gpu_expert_bytes: 0,
            head_bytes,
            gpu_head_bytes: head_bytes,
            embed_bytes: 0,
            kv_bytes_per_layer_per_slot,
            slots: 1,
            context_capacity: 1,
        }
    }

    /// Build geometry for a synthetic MoE model (tests/benchmarks).
    pub fn synthetic_moe(
        n_layer: usize,
        n_expert: usize,
        n_expert_used: usize,
        non_expert_bytes: u64,
        expert_bytes: u64,
        head_bytes: u64,
        kv_bytes_per_layer_per_slot: u64,
    ) -> Self {
        let total_expert = expert_bytes.saturating_mul(n_expert as u64);
        Self {
            architecture: "synthetic-moe".to_string(),
            n_layer,
            n_expert,
            n_expert_used,
            layer_weight_bytes: vec![non_expert_bytes.saturating_add(total_expert); n_layer],
            layer_expert_bytes: vec![total_expert; n_layer],
            layer_non_expert_bytes: vec![non_expert_bytes; n_layer],
            layer_gpu_bytes: vec![non_expert_bytes.saturating_add(total_expert); n_layer],
            layer_expert_gpu_bytes: vec![total_expert; n_layer],
            expert_bytes,
            gpu_expert_bytes: expert_bytes,
            head_bytes,
            gpu_head_bytes: head_bytes,
            embed_bytes: 0,
            kv_bytes_per_layer_per_slot,
            slots: 1,
            context_capacity: 1,
        }
    }
}

/// Build [`TierGeometry`] from a parsed GGUF model.
pub fn geometry_from_gguf(
    gguf: &GgufFile,
    config: &ModelConfig,
    capacity: usize,
    slots: usize,
    kv_type: KvCacheType,
    gpu_weights: GpuWeightFormat,
) -> Result<TierGeometry, OffloadError> {
    let mut layer_weight_bytes = vec![0u64; config.n_layer];
    let mut layer_expert_bytes = vec![0u64; config.n_layer];
    let mut layer_non_expert_bytes = vec![0u64; config.n_layer];
    let mut layer_gpu_bytes = vec![0u64; config.n_layer];
    let mut layer_expert_gpu_bytes = vec![0u64; config.n_layer];
    let mut expert_bytes = 0u64;
    for info in gguf.tensors() {
        let bytes = info.byte_len;
        let gpu_bytes = tensor_gpu_bytes(info, gpu_weights).map_err(|e| {
            OffloadError::InvalidPolicy(format!(
                "cannot size tensor '{}' for GPU weight format {}: {e}",
                info.name, gpu_weights
            ))
        })?;
        if let Some(rest) = info.name.strip_prefix("blk.") {
            if let Some((layer_str, suffix)) = rest.split_once('.') {
                if let Ok(layer) = layer_str.parse::<usize>() {
                    if layer < config.n_layer {
                        layer_weight_bytes[layer] = layer_weight_bytes[layer].saturating_add(bytes);
                        layer_gpu_bytes[layer] = layer_gpu_bytes[layer].saturating_add(gpu_bytes);
                        let is_expert = suffix.ends_with("_exps.weight");
                        if is_expert {
                            layer_expert_bytes[layer] =
                                layer_expert_bytes[layer].saturating_add(bytes);
                            layer_expert_gpu_bytes[layer] =
                                layer_expert_gpu_bytes[layer].saturating_add(gpu_bytes);
                        } else {
                            layer_non_expert_bytes[layer] =
                                layer_non_expert_bytes[layer].saturating_add(bytes);
                        }
                    }
                }
            }
        }
    }
    let head_tensor = gguf
        .tensor("output.weight")
        .or_else(|| gguf.tensor("token_embd.weight"));
    let head_bytes = head_tensor.map(|t| t.byte_len).unwrap_or(0);
    let gpu_head_bytes = match head_tensor {
        Some(t) => tensor_gpu_bytes(t, gpu_weights).map_err(|e| {
            OffloadError::InvalidPolicy(format!(
                "cannot size output head '{}' for GPU weight format {}: {e}",
                t.name, gpu_weights
            ))
        })?,
        None => 0,
    };
    let embed_bytes = gguf
        .tensor("token_embd.weight")
        .map(|t| t.byte_len)
        .unwrap_or(0);
    let total_expert_bytes: u64 = layer_expert_bytes.iter().copied().sum();
    let geom_is_moe = total_expert_bytes > 0;
    if config.is_moe() != geom_is_moe {
        return Err(OffloadError::InvalidPolicy(format!(
            "routed-expert tensor layout is inconsistent with the model config (config is_moe={}, {} routed-expert bytes across {} layers)",
            config.is_moe(),
            total_expert_bytes,
            config.n_layer
        )));
    }
    if config.is_moe() {
        for l in 0..config.n_layer {
            if layer_expert_bytes[l] == 0 || layer_expert_gpu_bytes[l] == 0 {
                return Err(OffloadError::InvalidPolicy(format!(
                    "MoE layer {l} has no routed-expert tensors (expected blk.{l}.ffn_{{gate,up,down}}_exps.weight)"
                )));
            }
        }
    }
    let mut gpu_expert_bytes = 0u64;
    if config.n_expert > 0 {
        for l in 0..config.n_layer {
            let per = layer_expert_bytes[l] / config.n_expert.max(1) as u64;
            expert_bytes = expert_bytes.max(per);
            let gpu_per = layer_expert_gpu_bytes[l] / config.n_expert.max(1) as u64;
            gpu_expert_bytes = gpu_expert_bytes.max(gpu_per);
        }
    }
    let kv_bytes_per_layer_per_slot =
        config.kv_cache_bytes(capacity, 1, kv_type).ok_or_else(|| {
            OffloadError::InvalidPolicy("KV cache size overflow while planning offload".into())
        })? as u64;
    Ok(TierGeometry {
        architecture: config.arch.clone(),
        n_layer: config.n_layer,
        n_expert: config.n_expert,
        n_expert_used: config.n_expert_used,
        layer_weight_bytes,
        layer_expert_bytes,
        layer_non_expert_bytes,
        layer_gpu_bytes,
        layer_expert_gpu_bytes,
        expert_bytes,
        gpu_expert_bytes,
        head_bytes,
        gpu_head_bytes,
        embed_bytes,
        kv_bytes_per_layer_per_slot,
        slots: slots.max(1),
        context_capacity: capacity,
    })
}

/// Bandwidth roofline estimate for a [`TierPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RooflineEstimate {
    /// VRAM bandwidth used (GB/s, decimal).
    pub vram_bw_gbps: f64,
    /// Host RAM bandwidth used (GB/s).
    pub ram_bw_gbps: f64,
    /// Host↔device streaming bandwidth used (GB/s).
    pub pcie_bw_gbps: f64,
    /// NVMe sequential bandwidth used (GB/s).
    pub disk_bw_gbps: f64,
    /// Ideal bandwidth roofline: streamed/disk bytes are assumed to be
    /// prefetched into host RAM, so only RAM/PCIe bandwidth applies.
    pub tokens_per_sec_upper: f64,
    /// NVMe-bandwidth-limited roofline for streamed bytes.
    pub tokens_per_sec_disk_bound: f64,
    /// Dominant bottleneck label for the configured plan.
    pub bound: String,
}

/// Result of [`plan_offload`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TierPlan {
    pub requested_mode: OffloadMode,
    pub resolved_mode: OffloadMode,
    pub architecture: String,
    pub is_moe: bool,
    pub n_layer: usize,
    /// Transformer layers (last `n_gpu_layers`) plus output head on the GPU.
    pub n_gpu_layers: usize,
    pub active_bytes_per_token: u64,
    pub total_weight_bytes: u64,
    pub vram_budget_bytes: u64,
    pub ram_budget_bytes: u64,
    /// Active bytes per token served from VRAM-resident weights.
    pub vram_active_bytes: u64,
    /// Active bytes per token pinned in the host RAM LRU cache.
    pub ram_active_bytes: u64,
    /// Active bytes per token streamed through mmap/OS page cache or the disk
    /// tier (bounded by RAM bandwidth warm and NVMe bandwidth cold).
    pub stream_active_bytes: u64,
    /// Subset of `ram_active_bytes + stream_active_bytes` uploaded host→GPU
    /// per token when GPU compute consumes host/disk-resident weights.
    pub pcie_transfer_bytes: u64,
    /// Total weights resident in VRAM (planning estimate).
    pub vram_resident_bytes: u64,
    /// Host RAM LRU budget actually usable by the tier (planning estimate).
    pub ram_resident_bytes: u64,
    /// On-disk expert pack footprint estimate (`0` unless a disk expert tier is
    /// planned).
    pub disk_pack_bytes: u64,
    /// Bounded staging bytes for the prefetch ring (`slots * record_bytes`).
    pub staging_bytes: u64,
    pub prefetch_slots: u32,
    /// GPU MoE expert-cache reserve (pool + upload ring) included in
    /// `vram_resident_bytes` for GPU MoE modes (`0` for dense/CPU plans).
    #[serde(default)]
    pub moe_expert_cache_bytes: u64,
    /// Upload-ring subset of `moe_expert_cache_bytes`.
    #[serde(default)]
    pub moe_upload_ring_bytes: u64,
    /// True once the plan has been reconciled with an actually loaded backend
    /// (layer count / MoE cache / CPU fallback). Pure planner output and
    /// dedicated-architecture diagnostic plans carry `executed = false`.
    #[serde(default)]
    pub executed: bool,
    pub estimate: RooflineEstimate,
    pub notes: Vec<String>,
}

fn budget_bytes_from_mib(mib: u64, what: &str) -> Result<u64, OffloadError> {
    if mib == 0 {
        return Err(OffloadError::InvalidPolicy(format!(
            "{what} budget must be positive (got 0 MiB)"
        )));
    }
    mib.checked_mul(MIB)
        .ok_or_else(|| OffloadError::InvalidPolicy(format!("{what} budget {mib} MiB is too large")))
}

fn align_up(n: u64, align: u64) -> u64 {
    if n == 0 || align <= 1 {
        return n;
    }
    n.saturating_add(align - 1) / align * align
}

/// Record bytes for one expert record in the disk pack (gate/up/down slices
/// padded to a 4096-byte block multiple).
pub fn expert_record_bytes(geom: &TierGeometry) -> u64 {
    align_up(geom.expert_bytes, 4096)
}

fn gpu_moe_min_cache_reserve(geom: &TierGeometry) -> u64 {
    // The existing cache-aware GPU MoE planner needs room for at least one
    // pool slot plus one upload-ring slot.
    if geom.is_moe() {
        geom.gpu_expert_bytes.saturating_mul(2)
    } else {
        0
    }
}

fn gpu_need_for_suffix_kv(
    geom: &TierGeometry,
    k: usize,
    include_experts: bool,
    include_kv: bool,
) -> u64 {
    if k == 0 {
        return 0;
    }
    let k = k.min(geom.n_layer);
    let start = geom.n_layer - k;
    let mut weights = geom.gpu_head_bytes;
    for l in start..geom.n_layer {
        weights = weights.saturating_add(geom.gpu_layer_bytes(l, include_experts));
    }
    if !include_experts {
        weights = weights.saturating_add(gpu_moe_min_cache_reserve(geom));
    }
    let kv = if include_kv {
        geom.kv_bytes_per_layer_per_slot
            .saturating_mul(k as u64)
            .saturating_mul(geom.slots.max(1) as u64)
    } else {
        0
    };
    let base = weights
        .saturating_add(kv)
        .saturating_add(GPU_PLANNING_SCRATCH_BYTES);
    base.saturating_add(base.saturating_mul(GPU_PLANNING_HEADROOM_PERCENT) / 100)
}

fn gpu_need_for_suffix(geom: &TierGeometry, k: usize, include_experts: bool) -> u64 {
    gpu_need_for_suffix_kv(geom, k, include_experts, true)
}

/// Pick the largest GPU suffix `k` in `0..=n_layer` whose planning need fits
/// `vram_budget_bytes`.
fn max_gpu_suffix(geom: &TierGeometry, vram_budget_bytes: u64, include_experts: bool) -> usize {
    max_gpu_suffix_kv(geom, vram_budget_bytes, include_experts, true)
}

fn max_gpu_suffix_kv(
    geom: &TierGeometry,
    vram_budget_bytes: u64,
    include_experts: bool,
    include_kv: bool,
) -> usize {
    let mut best = 0;
    for k in 1..=geom.n_layer {
        if gpu_need_for_suffix_kv(geom, k, include_experts, include_kv) <= vram_budget_bytes {
            best = k;
        } else {
            break;
        }
    }
    best
}

fn active_gpu_suffix_parts(geom: &TierGeometry, gpu_layers: usize) -> (u64, u64) {
    // Returns (non-expert GPU active bytes incl. head, active routed-expert
    // GPU bytes) for the last `gpu_layers` layers.
    let non_expert = geom.layer_non_expert_gpu_bytes();
    let active = geom.active_gpu_layer_weights();
    let exp_gpu = &geom.layer_expert_gpu_bytes;
    let start = geom.n_layer.saturating_sub(gpu_layers);
    let mut non_sum = geom.gpu_head_bytes;
    let mut exp_sum = 0u64;
    for l in start..geom.n_layer {
        let layer_total = active.get(l).copied().unwrap_or(0);
        let layer_non = non_expert.get(l).copied().unwrap_or(0);
        let layer_exp_total = exp_gpu.get(l).copied().unwrap_or(0);
        let layer_exp_active = layer_total.saturating_sub(layer_non);
        let _ = layer_exp_total;
        non_sum = non_sum.saturating_add(layer_non);
        exp_sum = exp_sum.saturating_add(layer_exp_active);
    }
    (non_sum, exp_sum)
}

fn mib(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / MIB as f64)
}

fn active_prefix_sum(geom: &TierGeometry, layers: usize) -> u64 {
    geom.active_layer_weights()
        .into_iter()
        .take(layers)
        .sum::<u64>()
}

fn active_gpu_suffix_and_head(geom: &TierGeometry, gpu_layers: usize) -> u64 {
    let active = geom.active_gpu_layer_weights();
    let start = geom.n_layer.saturating_sub(gpu_layers);
    let layer_sum: u64 = active.into_iter().skip(start).sum();
    layer_sum.saturating_add(geom.gpu_head_bytes)
}

fn expert_resident_fraction(total_bytes: u64, budget_bytes: u64) -> f64 {
    if total_bytes == 0 {
        return 0.0;
    }
    (budget_bytes.min(total_bytes) as f64) / (total_bytes as f64)
}

fn roofline(
    plan: &TierPlan,
    vram_active: u64,
    ram_active: u64,
    stream_active: u64,
    pcie_transfer: u64,
) -> RooflineEstimate {
    let gib = 1_000_000_000.0_f64;
    let t_upper = (vram_active as f64 / (TIER_VRAM_BW_GBPS * gib))
        + ((ram_active.saturating_add(stream_active)) as f64 / (TIER_RAM_BW_GBPS * gib))
        + (pcie_transfer as f64 / (TIER_PCIE_BW_GBPS * gib));
    let t_disk = (vram_active as f64 / (TIER_VRAM_BW_GBPS * gib))
        + (ram_active as f64 / (TIER_RAM_BW_GBPS * gib))
        + (stream_active as f64 / (TIER_DISK_BW_GBPS * gib))
        + (pcie_transfer as f64 / (TIER_PCIE_BW_GBPS * gib));
    let upper = if t_upper > 0.0 { 1.0 / t_upper } else { 0.0 };
    let disk_bound = if t_disk > 0.0 { 1.0 / t_disk } else { 0.0 };
    // Label the dominant per-tier time term (using the disk-bound formula).
    let terms = [
        ("vram", vram_active as f64 / (TIER_VRAM_BW_GBPS * gib)),
        ("ram", ram_active as f64 / (TIER_RAM_BW_GBPS * gib)),
        ("disk", stream_active as f64 / (TIER_DISK_BW_GBPS * gib)),
        ("pcie", pcie_transfer as f64 / (TIER_PCIE_BW_GBPS * gib)),
    ];
    let mut best = ("idle", 0.0f64);
    for (name, t) in terms {
        if t > best.1 {
            best = (name, t);
        }
    }
    let bound = best.0.to_string();
    let _ = plan;
    RooflineEstimate {
        vram_bw_gbps: TIER_VRAM_BW_GBPS,
        ram_bw_gbps: TIER_RAM_BW_GBPS,
        pcie_bw_gbps: TIER_PCIE_BW_GBPS,
        disk_bw_gbps: TIER_DISK_BW_GBPS,
        tokens_per_sec_upper: upper,
        tokens_per_sec_disk_bound: disk_bound,
        bound,
    }
}

/// Plan tier placement and roofline estimates from pure geometry.
pub fn plan_offload(geom: &TierGeometry, policy: &OffloadPolicy) -> Result<TierPlan, OffloadError> {
    if geom.n_layer == 0 {
        return Err(OffloadError::InvalidPolicy(
            "model has zero transformer layers".to_string(),
        ));
    }
    let prefetch_slots = policy.resolved_prefetch_slots()?;
    let vram_budget_bytes = budget_bytes_from_mib(
        policy.vram_budget_mib.unwrap_or(DEFAULT_VRAM_BUDGET_MIB),
        "VRAM",
    )?;
    // `ram_budget_mib = 0` is invalid; only the MoE host-cache budget accepts
    // an explicit 0 (disable the cache).
    let ram_budget_bytes = match (policy.moe_host_cache_mib, policy.ram_budget_mib) {
        (Some(0), _) => 0,
        (Some(mib), _) => budget_bytes_from_mib(mib, "MoE host expert cache")?,
        (None, Some(0)) => {
            return Err(OffloadError::InvalidPolicy(
                "RAM budget must be positive (got 0 MiB); omit --ram-budget-mib to disable it"
                    .to_string(),
            ));
        }
        (None, Some(mib)) => budget_bytes_from_mib(mib, "RAM")?,
        (None, None) => 0,
    };
    let disk_dir = policy.disk_dir.as_ref();
    let is_moe = geom.is_moe();
    let active = geom.active_weight_bytes_per_token();
    let active_gpu = geom.active_gpu_weight_bytes_per_token();
    let total_expert = geom.total_expert_bytes();
    let total_expert_gpu = geom.layer_expert_gpu_bytes.iter().copied().sum::<u64>();

    let resolved = match policy.mode {
        OffloadMode::Auto => {
            if policy.paged_kv
                && !is_moe
                && gpu_need_for_suffix_kv(geom, geom.n_layer, true, false) <= vram_budget_bytes
            {
                OffloadMode::GpuDisk
            } else if gpu_need_for_suffix(geom, geom.n_layer, true) <= vram_budget_bytes {
                OffloadMode::Gpu
            } else if is_moe && policy.disk_dir.is_some() {
                OffloadMode::CpuDisk
            } else if max_gpu_suffix(geom, vram_budget_bytes, false) > 0 {
                if ram_budget_bytes > 0 && is_moe {
                    OffloadMode::GpuRam
                } else {
                    OffloadMode::CpuGpu
                }
            } else {
                OffloadMode::Cpu
            }
        }
        other => other,
    };

    let mut notes = Vec::new();
    let mut n_gpu_layers = 0usize;
    let mut vram_active = 0u64;
    let mut ram_active = 0u64;
    let mut stream_active = 0u64;
    let mut pcie_transfer = 0u64;
    let mut vram_resident = 0u64;
    let mut ram_resident = 0u64;
    let mut disk_pack = 0u64;
    let mut staging = 0u64;
    let mut moe_cache_bytes = 0u64;
    let mut moe_ring_bytes = 0u64;
    let record_bytes = expert_record_bytes(geom);

    match resolved {
        OffloadMode::Gpu => {
            let need = gpu_need_for_suffix(geom, geom.n_layer, true);
            if need > vram_budget_bytes {
                return Err(OffloadError::Impossible {
                    mode: resolved,
                    message: format!(
                        "all {} layers + head need {} (weights {} + KV {} + scratch/headroom), exceeding the VRAM budget {}; reduce context_size, use a smaller quantization, or pick cpu+gpu / gpu+ram / cpu-disk",
                        geom.n_layer,
                        mib(need),
                        mib(geom.total_gpu_weight_bytes()),
                        mib(geom.kv_bytes_total()),
                        mib(vram_budget_bytes)
                    ),
                });
            }
            n_gpu_layers = geom.n_layer;
            vram_active = active_gpu;
            vram_resident = geom.total_gpu_weight_bytes();
            if is_moe {
                moe_cache_bytes = total_expert_gpu;
            }
            notes.push(format!(
                "all {} layers + output head resident in VRAM ({} GPU weights + {} KV + {}, {}% headroom)",
                geom.n_layer,
                mib(geom.total_gpu_weight_bytes()),
                mib(geom.kv_bytes_total()),
                mib(GPU_PLANNING_SCRATCH_BYTES),
                GPU_PLANNING_HEADROOM_PERCENT
            ));
            if is_moe && (ram_budget_bytes > 0 || disk_dir.is_some()) {
                // Full-GPU MoE may still attach a secondary host-RAM expert
                // cache and/or NVMe expert pack for cache-miss/eviction loads.
                ram_resident = ram_budget_bytes.min(total_expert);
                if disk_dir.is_some() {
                    disk_pack = align_up(
                        record_bytes.saturating_mul((geom.n_layer * geom.n_expert) as u64),
                        4096,
                    );
                    staging = record_bytes.saturating_mul(prefetch_slots as u64);
                }
                notes.push(format!(
                    "full-GPU MoE secondary expert tier: host RAM LRU {} and disk pack {}{}",
                    mib(ram_resident),
                    mib(disk_pack),
                    if staging > 0 {
                        format!(" (staging ring {})", mib(staging))
                    } else {
                        String::new()
                    }
                ));
            }
        }
        OffloadMode::Cpu => {
            if !is_moe {
                if ram_budget_bytes > 0 {
                    // Explicit bounded dense host-RAM LRU tier over the
                    // mmap-backed weights.
                    ram_resident = ram_budget_bytes.min(geom.total_weight_bytes());
                    let frac = if geom.total_weight_bytes() > 0 {
                        (ram_resident as f64 / geom.total_weight_bytes() as f64).min(1.0)
                    } else {
                        0.0
                    };
                    ram_active = (active as f64 * frac).floor() as u64;
                    stream_active = active.saturating_sub(ram_active);
                    notes.push(format!(
                        "explicit dense host-RAM LRU tier {} ({:.1}% of weight bytes); remaining weights stream through mmap/OS page cache",
                        mib(ram_resident),
                        frac * 100.0
                    ));
                } else {
                    // Dense CPU weights are mmap-backed (OS page cache manages RAM).
                    stream_active = active;
                    notes.push(
                        "dense CPU weights are mmap-backed; the OS page cache provides the RAM tier and demand-paged NVMe supplies misses".to_string(),
                    );
                }
            } else {
                let host_capable = total_expert.min(geom.total_weight_bytes());
                ram_resident = ram_budget_bytes.min(host_capable);
                if ram_budget_bytes > 0 && ram_resident == 0 && total_expert > 0 {
                    return Err(OffloadError::Impossible {
                        mode: resolved,
                        message: format!(
                            "host expert cache budget is smaller than one routed expert record ({})",
                            mib(record_bytes)
                        ),
                    });
                }
                let frac = expert_resident_fraction(total_expert, ram_resident);
                let active_expert = active.saturating_sub(
                    geom.layer_non_expert_bytes.iter().sum::<u64>() + geom.head_bytes,
                );
                ram_active = (active_expert as f64 * frac).floor() as u64;
                stream_active = active.saturating_sub(ram_active);
                if ram_resident > 0 {
                    notes.push(format!(
                        "host RAM LRU expert cache {} ({:.1}% of routed-expert bytes)",
                        mib(ram_resident),
                        frac * 100.0
                    ));
                }
                if disk_dir.is_some() {
                    disk_pack = align_up(
                        record_bytes.saturating_mul((geom.n_layer * geom.n_expert) as u64),
                        4096,
                    );
                    staging = record_bytes.saturating_mul(prefetch_slots as u64);
                    notes.push(format!(
                        "disk expert tier: {} record pack, {} staging ring ({} slots x {})",
                        mib(disk_pack),
                        mib(staging),
                        prefetch_slots,
                        mib(record_bytes)
                    ));
                } else {
                    notes.push(
                        "routed experts not in the host RAM cache are read through the mmap page cache (NVMe on a cold page cache)".to_string(),
                    );
                }
            }
        }
        OffloadMode::CpuGpu => {
            let k = max_gpu_suffix(geom, vram_budget_bytes, !is_moe);
            if k == 0 {
                let need1 = gpu_need_for_suffix(geom, 1, !is_moe);
                return Err(OffloadError::Impossible {
                    mode: resolved,
                    message: format!(
                        "VRAM budget {} is too small for a CPU+GPU split: even the last layer + head needs {} (weights + KV + scratch/headroom)",
                        mib(vram_budget_bytes),
                        mib(need1)
                    ),
                });
            }
            n_gpu_layers = k;
            let prefix_layers = geom.n_layer - k;
            let prefix_active = active_prefix_sum(geom, prefix_layers);
            let mut gpu_missed = 0u64;
            {
                let mut w = geom.gpu_head_bytes;
                for l in (geom.n_layer - k)..geom.n_layer {
                    w = w.saturating_add(geom.gpu_layer_bytes(l, !is_moe));
                }
                vram_resident = w;
                if is_moe {
                    let (non_expert_active_gpu, expert_active_gpu) =
                        active_gpu_suffix_parts(geom, k);
                    let base = gpu_need_for_suffix(geom, k, false);
                    let leftover = vram_budget_bytes.saturating_sub(base);
                    let pool_capacity = gpu_moe_min_cache_reserve(geom)
                        .saturating_add(leftover)
                        .min(total_expert_gpu);
                    let frac = expert_resident_fraction(total_expert_gpu, pool_capacity);
                    let hot = (expert_active_gpu as f64 * frac).floor() as u64;
                    gpu_missed = expert_active_gpu.saturating_sub(hot);
                    vram_active = non_expert_active_gpu.saturating_add(hot);
                    moe_cache_bytes = pool_capacity;
                    moe_ring_bytes = geom.gpu_expert_bytes.min(pool_capacity);
                    vram_resident = vram_resident.saturating_add(pool_capacity);
                    pcie_transfer = gpu_missed;
                } else {
                    vram_active = active_gpu_suffix_and_head(geom, k);
                }
            }
            if is_moe && ram_budget_bytes > 0 {
                let prefix_expert_total: u64 =
                    geom.layer_expert_bytes.iter().take(prefix_layers).sum();
                ram_resident = ram_budget_bytes.min(prefix_expert_total);
                let frac = expert_resident_fraction(prefix_expert_total, ram_resident);
                let prefix_non_expert: u64 =
                    geom.layer_non_expert_bytes.iter().take(prefix_layers).sum();
                let prefix_expert_active = prefix_active.saturating_sub(prefix_non_expert);
                ram_active = (prefix_expert_active as f64 * frac).floor() as u64;
                // The non-expert CPU-prefix weights come from mmap (stream).
                stream_active = prefix_active.saturating_sub(ram_active);
            } else {
                stream_active = prefix_active;
            }
            stream_active = stream_active.saturating_add(gpu_missed);
            notes.push(format!(
                "CPU+GPU layer split: last {} / {} layers + head on GPU, {} prefix layer(s) on CPU",
                k, geom.n_layer, prefix_layers
            ));
            if is_moe {
                notes.push(format!(
                    "GPU MoE layers reserve {} expert cache (incl. {} upload-ring estimate) in VRAM (active GPU expert residency {:.1}%); CPU prefix routed experts use the host tier when --moe-host-cache-mib/--ram-budget-mib is set",
                    mib(moe_cache_bytes),
                    mib(moe_ring_bytes),
                    if total_expert_gpu > 0 {
                        expert_resident_fraction(total_expert_gpu, moe_cache_bytes) * 100.0
                    } else {
                        0.0
                    }
                ));
            }
        }
        OffloadMode::GpuRam => {
            if policy.effective_ram_budget_mib().unwrap_or(0) == 0 {
                return Err(OffloadError::Impossible {
                    mode: resolved,
                    message: "gpu+ram requires a positive host RAM budget (--ram-budget-mib or --moe-host-cache-mib)".to_string(),
                });
            }
            let k = max_gpu_suffix(geom, vram_budget_bytes, !is_moe);
            if k == 0 {
                let need1 = gpu_need_for_suffix(geom, 1, !is_moe);
                return Err(OffloadError::Impossible {
                    mode: resolved,
                    message: format!(
                        "VRAM budget {} is too small for gpu+ram: even the last layer + head needs {}",
                        mib(vram_budget_bytes),
                        mib(need1)
                    ),
                });
            }
            n_gpu_layers = k;
            let prefix_layers = geom.n_layer - k;
            let prefix_active = active_prefix_sum(geom, prefix_layers);
            let mut vram_w = geom.gpu_head_bytes;
            for l in (geom.n_layer - k)..geom.n_layer {
                vram_w = vram_w.saturating_add(geom.gpu_layer_bytes(l, !is_moe));
            }
            vram_resident = vram_w;
            let mut gpu_missed = 0u64;
            if is_moe {
                let (non_expert_active_gpu, expert_active_gpu) = active_gpu_suffix_parts(geom, k);
                let base = gpu_need_for_suffix(geom, k, false);
                let leftover = vram_budget_bytes.saturating_sub(base);
                let pool_capacity = gpu_moe_min_cache_reserve(geom)
                    .saturating_add(leftover)
                    .min(total_expert_gpu);
                let gpu_frac = expert_resident_fraction(total_expert_gpu, pool_capacity);
                let hot = (expert_active_gpu as f64 * gpu_frac).floor() as u64;
                gpu_missed = expert_active_gpu.saturating_sub(hot);
                vram_active = non_expert_active_gpu.saturating_add(hot);
                moe_cache_bytes = pool_capacity;
                moe_ring_bytes = geom.gpu_expert_bytes.min(pool_capacity);
                vram_resident = vram_resident.saturating_add(pool_capacity);
                pcie_transfer = gpu_missed;
            } else {
                vram_active = active_gpu_suffix_and_head(geom, k);
            }
            if is_moe {
                let prefix_expert_total: u64 =
                    geom.layer_expert_bytes.iter().take(prefix_layers).sum();
                if prefix_layers == 0 {
                    // Full-GPU outcome of gpu+ram: every layer is on the GPU,
                    // but routed experts whose VRAM cache slots miss/evict can
                    // still use the shared host-RAM expert cache.
                    ram_resident = ram_budget_bytes.min(total_expert);
                    let frac = expert_resident_fraction(total_expert, ram_resident);
                    ram_active = (gpu_missed as f64 * frac).floor() as u64;
                    ram_active = ram_active.min(gpu_missed);
                    stream_active = gpu_missed.saturating_sub(ram_active);
                    pcie_transfer = gpu_missed;
                    if disk_dir.is_some() {
                        disk_pack = align_up(
                            record_bytes.saturating_mul((geom.n_layer * geom.n_expert) as u64),
                            4096,
                        );
                        staging = record_bytes.saturating_mul(prefetch_slots as u64);
                    }
                    notes.push(format!(
                        "GPU+RAM: all {} layers + head in VRAM; full-GPU MoE expert cache misses use the {} host RAM expert tier ({:.1}% of routed-expert bytes){}",
                        geom.n_layer,
                        mib(ram_resident),
                        frac * 100.0,
                        if disk_dir.is_some() {
                            format!(" plus a {} disk expert pack", mib(disk_pack))
                        } else {
                            String::new()
                        }
                    ));
                    if stream_active > 0 {
                        notes.push(format!(
                            "{} active GPU-expert bytes/token exceed the host RAM cache and are streamed from the mmap page cache{}",
                            stream_active,
                            if disk_dir.is_some() { "/disk expert tier" } else { "" }
                        ));
                    }
                } else {
                    ram_resident = ram_budget_bytes.min(prefix_expert_total);
                    if ram_resident == 0 && prefix_expert_total > 0 {
                        return Err(OffloadError::Impossible {
                            mode: resolved,
                            message: format!(
                                "host RAM budget is smaller than one routed expert record ({})",
                                mib(record_bytes)
                            ),
                        });
                    }
                    let frac = expert_resident_fraction(prefix_expert_total, ram_resident);
                    let prefix_non_expert: u64 =
                        geom.layer_non_expert_bytes.iter().take(prefix_layers).sum();
                    let prefix_expert_active = prefix_active.saturating_sub(prefix_non_expert);
                    ram_active = (prefix_expert_active as f64 * frac).floor() as u64;
                    stream_active = prefix_active
                        .saturating_sub(ram_active)
                        .saturating_add(gpu_missed);
                    if disk_dir.is_some() {
                        disk_pack = align_up(
                            record_bytes.saturating_mul((geom.n_layer * geom.n_expert) as u64),
                            4096,
                        );
                        staging = record_bytes.saturating_mul(prefetch_slots as u64);
                    }
                    notes.push(format!(
                        "GPU+RAM: last {} / {} layers + head in VRAM; {} CPU prefix layer(s) use a {} host RAM expert cache ({:.1}% of prefix expert bytes)",
                        k,
                        geom.n_layer,
                        prefix_layers,
                        mib(ram_resident),
                        frac * 100.0
                    ));
                    if stream_active > 0 {
                        notes.push(format!(
                            "{} active bytes/token of CPU-prefix experts exceed the RAM cache and are streamed through the mmap page cache{}",
                            stream_active,
                            if disk_dir.is_some() { "/disk expert tier" } else { "" }
                        ));
                    }
                }
            } else {
                // Dense prefix weights + CPU prefix KV must fit the host RAM budget.
                let prefix_weights: u64 = geom.layer_weight_bytes.iter().take(prefix_layers).sum();
                let prefix_kv = geom
                    .kv_bytes_per_layer_per_slot
                    .saturating_mul(prefix_layers as u64)
                    .saturating_mul(geom.slots.max(1) as u64);
                let need_ram = prefix_weights.saturating_add(prefix_kv);
                if need_ram > ram_budget_bytes {
                    return Err(OffloadError::Impossible {
                        mode: resolved,
                        message: format!(
                            "gpu+ram dense host tier needs {} for {} CPU-prefix layer(s) (weights {} + KV {}), exceeding the RAM budget {}; increase --ram-budget-mib or use gpu+disk/cpu+gpu",
                            mib(need_ram),
                            prefix_layers,
                            mib(prefix_weights),
                            mib(prefix_kv),
                            mib(ram_budget_bytes)
                        ),
                    });
                }
                ram_resident = need_ram;
                ram_active = prefix_active;
                stream_active = 0;
                notes.push(format!(
                    "GPU+RAM dense: last {} / {} layers + head in VRAM; {} CPU prefix layer(s) fit the {} host RAM budget with the explicit dense host-RAM LRU tier (weights cached in RAM; OS page cache remains the fallback)",
                    k, geom.n_layer, prefix_layers, mib(ram_budget_bytes)
                ));
            }
        }
        OffloadMode::GpuDisk => {
            if policy.paged_kv {
                if is_moe {
                    return Err(OffloadError::Impossible {
                        mode: resolved,
                        message: "paged KV is not supported for MoE models (Phase 1); use --moe-expert-dir for MoE expert streaming or an un-paged MoE plan".to_string(),
                    });
                }
                // Paged KV lives on disk / in the bounded GPU pool; it does
                // not reserve logical full-capacity KV in VRAM.
                let need = gpu_need_for_suffix_kv(geom, geom.n_layer, true, false);
                if need > vram_budget_bytes {
                    return Err(OffloadError::Impossible {
                        mode: resolved,
                        message: format!(
                            "GPU weights + head + scratch need {} (excluding paged KV, which lives on disk/pool), exceeding the VRAM budget {}",
                            mib(need),
                            mib(vram_budget_bytes)
                        ),
                    });
                }
                n_gpu_layers = geom.n_layer;
                vram_active = active_gpu;
                vram_resident = geom.total_gpu_weight_bytes();
                disk_pack = geom.kv_bytes_total();
                notes.push(format!(
                    "GPU+disk: all layers resident in VRAM with paged KV disk tier ({} logical KV bytes streamed via IOCP/NVMe and limited by --kv-pool-mib); paged KV is excluded from the VRAM residency check and KV latency is not modeled in the weight-bandwidth roofline",
                    mib(disk_pack)
                ));
            } else if is_moe {
                let Some(_dir) = disk_dir else {
                    return Err(OffloadError::Impossible {
                        mode: resolved,
                        message: "gpu+disk for MoE requires --moe-expert-dir (the on-disk expert record pack)".to_string(),
                    });
                };
                let base_need = gpu_need_for_suffix(geom, geom.n_layer, false);
                if base_need > vram_budget_bytes {
                    return Err(OffloadError::Impossible {
                        mode: resolved,
                        message: format!(
                            "GPU attention/router layers + head + KV + minimum expert cache need {} (excl. full experts), exceeding the VRAM budget {}; use a hybrid mode or raise --vram-budget-mib",
                            mib(base_need),
                            mib(vram_budget_bytes)
                        ),
                    });
                }
                n_gpu_layers = geom.n_layer;
                // Leftover VRAM after non-expert layers/KV/scratch is the hot
                // expert pool; remaining routed experts stream from the disk
                // pack through host RAM/PCIe.
                let non_expert_active_gpu = geom
                    .layer_non_expert_gpu_bytes()
                    .into_iter()
                    .sum::<u64>()
                    .saturating_add(geom.gpu_head_bytes);
                let active_expert_gpu = active_gpu.saturating_sub(non_expert_active_gpu);
                let budget_without_experts = {
                    let kv = geom
                        .kv_bytes_per_layer_per_slot
                        .saturating_mul(geom.n_layer as u64)
                        .saturating_mul(geom.slots.max(1) as u64);
                    let base = geom
                        .layer_non_expert_gpu_bytes()
                        .into_iter()
                        .sum::<u64>()
                        .saturating_add(geom.gpu_head_bytes)
                        .saturating_add(kv)
                        .saturating_add(GPU_PLANNING_SCRATCH_BYTES);
                    base.saturating_add(base.saturating_mul(GPU_PLANNING_HEADROOM_PERCENT) / 100)
                };
                let leftover = vram_budget_bytes.saturating_sub(budget_without_experts);
                let pool_capacity = gpu_moe_min_cache_reserve(geom)
                    .saturating_add(leftover)
                    .min(total_expert_gpu);
                moe_cache_bytes = pool_capacity;
                moe_ring_bytes = geom.gpu_expert_bytes.min(pool_capacity);
                let hot_expert = (active_expert_gpu as f64
                    * expert_resident_fraction(total_expert_gpu, pool_capacity))
                .floor() as u64;
                let hot_expert = hot_expert.min(active_expert_gpu);
                vram_resident = geom
                    .layer_non_expert_gpu_bytes()
                    .into_iter()
                    .sum::<u64>()
                    .saturating_add(geom.gpu_head_bytes)
                    .saturating_add(pool_capacity);
                vram_active = non_expert_active_gpu
                    .saturating_add(hot_expert)
                    .min(active_gpu);
                let remaining_active = active_gpu.saturating_sub(vram_active);
                ram_resident = ram_budget_bytes.min(total_expert);
                let ram_frac = expert_resident_fraction(total_expert, ram_resident);
                ram_active = (remaining_active as f64 * ram_frac).floor() as u64;
                ram_active = ram_active.min(remaining_active);
                stream_active = remaining_active.saturating_sub(ram_active);
                // Host-RAM and NVMe-resident experts both upload to VRAM.
                pcie_transfer = ram_active.saturating_add(stream_active);
                disk_pack = align_up(
                    record_bytes.saturating_mul((geom.n_layer * geom.n_expert) as u64),
                    4096,
                );
                staging = record_bytes.saturating_mul(prefetch_slots as u64);
                notes.push(format!(
                    "GPU+disk MoE: non-expert layers in VRAM, hot expert pool {} in leftover VRAM, {} host RAM LRU expert cache, remaining routed experts streamed from the {} NVMe pack through a {} staging ring ({} slots)",
                    mib(leftover.min(total_expert_gpu)),
                    mib(ram_resident),
                    mib(disk_pack),
                    mib(staging),
                    prefetch_slots
                ));
            } else if disk_dir.is_some() {
                return Err(OffloadError::Impossible {
                    mode: resolved,
                    message: "dense GPU+disk weight streaming is not implemented; pass --kv-page-dir for the GPU paged-KV disk tier or use --offload-mode cpu-disk".to_string(),
                });
            } else {
                return Err(OffloadError::Impossible {
                    mode: resolved,
                    message: "gpu+disk requires --kv-page-dir (dense paged KV disk tier) or --moe-expert-dir (MoE expert pack)".to_string(),
                });
            }
        }
        OffloadMode::CpuDisk => {
            if is_moe && disk_dir.is_none() {
                return Err(OffloadError::Impossible {
                    mode: resolved,
                    message: "cpu+disk for MoE requires --moe-expert-dir (the on-disk expert record pack)".to_string(),
                });
            }
            if is_moe {
                let host_capable = total_expert.min(geom.total_weight_bytes());
                ram_resident = ram_budget_bytes.min(host_capable);
                let frac = expert_resident_fraction(total_expert, ram_resident);
                let active_expert = active.saturating_sub(
                    geom.layer_non_expert_bytes.iter().sum::<u64>() + geom.head_bytes,
                );
                ram_active = (active_expert as f64 * frac).floor() as u64;
                stream_active = active.saturating_sub(ram_active);
                disk_pack = align_up(
                    record_bytes.saturating_mul((geom.n_layer * geom.n_expert) as u64),
                    4096,
                );
                staging = record_bytes.saturating_mul(prefetch_slots as u64);
                notes.push(format!(
                    "CPU+disk MoE: AVX-512 CPU + NVMe expert pack {} streamed through a {} staging ring ({} slots; {} record size); host RAM LRU {} caches {:.1}% of routed experts",
                    mib(disk_pack),
                    mib(staging),
                    prefetch_slots,
                    mib(record_bytes),
                    mib(ram_resident),
                    frac * 100.0
                ));
            } else {
                if ram_budget_bytes > 0 {
                    ram_resident = ram_budget_bytes.min(geom.total_weight_bytes());
                    let frac = if geom.total_weight_bytes() > 0 {
                        (ram_resident as f64 / geom.total_weight_bytes() as f64).min(1.0)
                    } else {
                        0.0
                    };
                    ram_active = (active as f64 * frac).floor() as u64;
                    stream_active = active.saturating_sub(ram_active);
                    notes.push(format!(
                        "CPU+disk dense: explicit dense host-RAM LRU tier {} ({:.1}% of weight bytes); remaining weights use the mmap/OS page cache (the prefetch ring applies to MoE expert records)",
                        mib(ram_resident),
                        frac * 100.0
                    ));
                } else {
                    stream_active = active;
                    notes.push(
                        "CPU+disk dense: weights are mmap-backed; the OS page cache is the RAM tier and NVMe supplies demand-paged misses (prefetch ring applies to MoE expert records)".to_string(),
                    );
                }
            }
        }
        OffloadMode::Auto => unreachable!("auto is resolved above"),
    }

    let mut plan = TierPlan {
        requested_mode: policy.mode,
        resolved_mode: resolved,
        architecture: geom.architecture.clone(),
        is_moe,
        n_layer: geom.n_layer,
        n_gpu_layers,
        active_bytes_per_token: vram_active
            .saturating_add(ram_active)
            .saturating_add(stream_active),
        total_weight_bytes: geom.total_weight_bytes(),
        vram_budget_bytes,
        ram_budget_bytes,
        vram_active_bytes: vram_active,
        ram_active_bytes: ram_active,
        stream_active_bytes: stream_active,
        pcie_transfer_bytes: pcie_transfer,
        vram_resident_bytes: vram_resident,
        ram_resident_bytes: ram_resident,
        disk_pack_bytes: disk_pack,
        staging_bytes: staging,
        prefetch_slots,
        moe_expert_cache_bytes: moe_cache_bytes,
        moe_upload_ring_bytes: moe_ring_bytes,
        executed: false,
        estimate: RooflineEstimate {
            vram_bw_gbps: TIER_VRAM_BW_GBPS,
            ram_bw_gbps: TIER_RAM_BW_GBPS,
            pcie_bw_gbps: TIER_PCIE_BW_GBPS,
            disk_bw_gbps: TIER_DISK_BW_GBPS,
            tokens_per_sec_upper: 0.0,
            tokens_per_sec_disk_bound: 0.0,
            bound: String::new(),
        },
        notes,
    };
    plan.estimate = roofline(&plan, vram_active, ram_active, stream_active, pcie_transfer);
    Ok(plan)
}

/// Actual GPU MoE cache residency reported by the loaded backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeGpuResidency {
    /// Sharded expert pool bytes (`slots * slot_bytes`).
    pub pool_bytes: u64,
    /// Mapped upload-ring bytes (additional to the pool).
    pub upload_ring_bytes: u64,
}

/// Reconcile a pre-load advisory/analytic plan with the backend that actually
/// loaded: actual GPU layer count, actual MoE pool/upload-ring residency, and
/// CPU fallback. Returns a plan with `executed = true`, updated active-byte
/// split/residency and recomputed roofline.
pub fn reconcile_plan_with_backend(
    geom: &TierGeometry,
    plan: &TierPlan,
    actual_gpu_layers: usize,
    moe_residency: Option<MoeGpuResidency>,
    disk_dir_present: bool,
    paged_kv: bool,
) -> TierPlan {
    let is_moe = geom.is_moe();
    let k = actual_gpu_layers.min(geom.n_layer);
    let active_disk = geom.active_weight_bytes_per_token();
    let total_expert_disk = geom.total_expert_bytes();
    let total_expert_gpu: u64 = geom.layer_expert_gpu_bytes.iter().copied().sum();
    let mut notes = plan.notes.clone();
    let mut resolved = plan.resolved_mode;
    let n_gpu_layers: usize;
    let mut vram_active = 0u64;
    let mut ram_active = 0u64;
    let mut stream_active = 0u64;
    let mut pcie_transfer = 0u64;
    let mut vram_resident = 0u64;
    let mut ram_resident = plan.ram_resident_bytes;
    let mut moe_cache_bytes = plan.moe_expert_cache_bytes;
    let mut moe_ring_bytes = plan.moe_upload_ring_bytes;

    let cpu_split = || -> (u64, u64, u64) {
        if !is_moe {
            return (0, active_disk, 0);
        }
        let ram_res = plan.ram_resident_bytes.min(total_expert_disk);
        let frac = expert_resident_fraction(total_expert_disk, ram_res);
        let active_expert = active_disk
            .saturating_sub(geom.layer_non_expert_bytes.iter().sum::<u64>() + geom.head_bytes);
        let ram = (active_expert as f64 * frac).floor() as u64;
        (ram, active_disk.saturating_sub(ram), ram_res)
    };

    if resolved == OffloadMode::GpuDisk && paged_kv {
        // Dense paged-KV full-GPU path (weights in VRAM; KV on disk/pool).
        n_gpu_layers = k.max(plan.n_gpu_layers);
        vram_active = active_gpu_for_layers(geom, n_gpu_layers);
        vram_resident = gpu_weight_bytes_for_layers(geom, n_gpu_layers, true);
        notes.push(format!(
            "reconciled with loaded backend: {n_gpu_layers} GPU layer(s), paged KV disk tier (logical KV excluded from VRAM residency)"
        ));
    } else if resolved == OffloadMode::CpuDisk && k == 0 {
        let (ram, stream, ram_res) = cpu_split();
        ram_active = ram;
        stream_active = stream;
        ram_resident = ram_res;
        n_gpu_layers = 0;
    } else if k == 0 {
        resolved = if is_moe && (disk_dir_present || plan.disk_pack_bytes > 0) {
            OffloadMode::CpuDisk
        } else {
            OffloadMode::Cpu
        };
        let (ram, stream, ram_res) = cpu_split();
        ram_active = ram;
        stream_active = stream;
        ram_resident = ram_res;
        n_gpu_layers = 0;
        notes.push("reconciled with loaded backend: 0 GPU layers (CPU execution)".to_string());
    } else if k == geom.n_layer {
        resolved = if plan.resolved_mode == OffloadMode::GpuDisk {
            OffloadMode::GpuDisk
        } else {
            OffloadMode::Gpu
        };
        n_gpu_layers = k;
        if is_moe {
            let default_pool = plan
                .moe_expert_cache_bytes
                .saturating_sub(plan.moe_upload_ring_bytes);
            let pool_bytes = moe_residency.map(|m| m.pool_bytes).unwrap_or(default_pool);
            let ring_bytes = moe_residency
                .map(|m| m.upload_ring_bytes)
                .unwrap_or(plan.moe_upload_ring_bytes);
            let eff_pool = if plan.resolved_mode == OffloadMode::Gpu && moe_residency.is_none() {
                total_expert_gpu
            } else {
                pool_bytes.min(total_expert_gpu)
            };
            let weights_non_expert = geom
                .total_gpu_weight_bytes()
                .saturating_sub(total_expert_gpu);
            vram_resident = weights_non_expert
                .saturating_add(eff_pool)
                .saturating_add(ring_bytes);
            moe_cache_bytes = eff_pool;
            moe_ring_bytes = ring_bytes;
            let (non_expert_active, expert_active) = active_gpu_suffix_parts(geom, k);
            let frac = expert_resident_fraction(total_expert_gpu, eff_pool);
            let hot = (expert_active as f64 * frac).floor() as u64;
            vram_active = non_expert_active.saturating_add(hot);
            let remaining = expert_active.saturating_sub(hot);
            let ram_res = ram_resident.min(total_expert_disk);
            let ram_frac = expert_resident_fraction(total_expert_disk, ram_res);
            ram_active = (remaining as f64 * ram_frac).floor() as u64;
            ram_active = ram_active.min(remaining);
            stream_active = remaining.saturating_sub(ram_active);
            pcie_transfer = remaining;
        } else {
            vram_active = active_gpu_for_layers(geom, k);
            vram_resident = gpu_weight_bytes_for_layers(geom, k, true);
        }
        notes.push(format!(
            "reconciled with loaded backend: {k}/{} GPU layers (full GPU offload), MoE cache {}{}",
            geom.n_layer,
            mib(moe_cache_bytes),
            if moe_ring_bytes > 0 {
                format!(" + {} upload ring", mib(moe_ring_bytes))
            } else {
                String::new()
            }
        ));
    } else {
        resolved = if plan.resolved_mode == OffloadMode::GpuRam {
            OffloadMode::GpuRam
        } else {
            OffloadMode::CpuGpu
        };
        n_gpu_layers = k;
        let prefix_layers = geom.n_layer - k;
        let prefix_active = active_prefix_sum(geom, prefix_layers);
        let vram_w = gpu_weight_bytes_for_layers(geom, k, !is_moe);
        let mut gpu_missed = 0u64;
        if is_moe {
            let default_pool = plan
                .moe_expert_cache_bytes
                .saturating_sub(plan.moe_upload_ring_bytes);
            let pool_bytes = moe_residency.map(|m| m.pool_bytes).unwrap_or(default_pool);
            let ring_bytes = moe_residency
                .map(|m| m.upload_ring_bytes)
                .unwrap_or(plan.moe_upload_ring_bytes);
            let pool_cap = pool_bytes.min(total_expert_gpu);
            let (non_expert_active, expert_active) = active_gpu_suffix_parts(geom, k);
            let frac = expert_resident_fraction(total_expert_gpu, pool_cap);
            let hot = (expert_active as f64 * frac).floor() as u64;
            gpu_missed = expert_active.saturating_sub(hot);
            vram_active = non_expert_active.saturating_add(hot);
            moe_cache_bytes = pool_bytes;
            moe_ring_bytes = ring_bytes;
            vram_resident = vram_w.saturating_add(pool_bytes).saturating_add(ring_bytes);
            let prefix_expert_total: u64 = geom.layer_expert_bytes.iter().take(prefix_layers).sum();
            ram_resident = plan.ram_resident_bytes.min(prefix_expert_total);
            let pfrac = expert_resident_fraction(prefix_expert_total, ram_resident);
            let prefix_non_expert: u64 =
                geom.layer_non_expert_bytes.iter().take(prefix_layers).sum();
            let prefix_expert_active = prefix_active.saturating_sub(prefix_non_expert);
            ram_active = (prefix_expert_active as f64 * pfrac).floor() as u64;
            stream_active = prefix_active
                .saturating_sub(ram_active)
                .saturating_add(gpu_missed);
            pcie_transfer = gpu_missed;
        } else {
            vram_active = active_gpu_suffix_and_head(geom, k);
            vram_resident = vram_w;
            stream_active = prefix_active;
            pcie_transfer = 0;
        }
        notes.push(format!(
            "reconciled with loaded backend: {k} GPU layer(s) + {prefix_layers} CPU layer(s), MoE VRAM cache {} (pool+ring){}",
            mib(moe_cache_bytes.saturating_add(moe_ring_bytes)),
            if is_moe && gpu_missed > 0 {
                format!(", {}/token GPU expert misses streamed via PCIe", mib(gpu_missed))
            } else {
                String::new()
            }
        ));
    }

    let mut out = plan.clone();
    out.resolved_mode = resolved;
    out.n_gpu_layers = n_gpu_layers;
    out.vram_active_bytes = vram_active;
    out.ram_active_bytes = ram_active;
    out.stream_active_bytes = stream_active;
    out.pcie_transfer_bytes = pcie_transfer;
    out.active_bytes_per_token = vram_active
        .saturating_add(ram_active)
        .saturating_add(stream_active);
    out.vram_resident_bytes = vram_resident;
    out.ram_resident_bytes = ram_resident;
    out.moe_expert_cache_bytes = moe_cache_bytes;
    out.moe_upload_ring_bytes = moe_ring_bytes;
    out.executed = true;
    out.estimate = roofline(&out, vram_active, ram_active, stream_active, pcie_transfer);
    out.notes = notes;
    out
}

fn active_gpu_for_layers(geom: &TierGeometry, gpu_layers: usize) -> u64 {
    active_gpu_suffix_and_head(geom, gpu_layers)
}

fn gpu_weight_bytes_for_layers(
    geom: &TierGeometry,
    gpu_layers: usize,
    include_experts: bool,
) -> u64 {
    if gpu_layers == 0 {
        return 0;
    }
    let k = gpu_layers.min(geom.n_layer);
    let mut w = geom.gpu_head_bytes;
    for l in (geom.n_layer - k)..geom.n_layer {
        w = w.saturating_add(geom.gpu_layer_bytes(l, include_experts));
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_geom() -> TierGeometry {
        // 32 layers x 64 MiB + 256 MiB head; kv 1 MiB/layer/slot; active ~2.25 GiB.
        TierGeometry::synthetic_dense(32, 64 * MIB, 256 * MIB, MIB)
    }

    fn moe_geom() -> TierGeometry {
        // 8 layers, 32 experts, top-4; 4 MiB non-expert/layer, 16 MiB/expert,
        // total experts 8*32*16 = 4096 MiB, active experts 8*4*16 = 512 MiB.
        TierGeometry::synthetic_moe(8, 32, 4, 4 * MIB, 16 * MIB, 64 * MIB, MIB)
    }

    fn policy(mode: OffloadMode) -> OffloadPolicy {
        OffloadPolicy {
            mode,
            ..OffloadPolicy::default()
        }
    }

    #[test]
    fn mode_round_trip_accepts_plus_and_dash_spellings() {
        for (s, mode) in [
            ("auto", OffloadMode::Auto),
            ("cpu", OffloadMode::Cpu),
            ("gpu", OffloadMode::Gpu),
            ("gpu+ram", OffloadMode::GpuRam),
            ("gpu-ram", OffloadMode::GpuRam),
            ("cpu+gpu", OffloadMode::CpuGpu),
            ("gpu+cpu", OffloadMode::CpuGpu),
            ("gpu+disk", OffloadMode::GpuDisk),
            ("gpu-disk", OffloadMode::GpuDisk),
            ("cpu+disk", OffloadMode::CpuDisk),
            ("CPU_DISK", OffloadMode::CpuDisk),
        ] {
            // CPU_DISK is intentionally not accepted: underscores only turn
            // into '+' for the dash spelling, so check the error path too.
            if s == "CPU_DISK" {
                assert!(s.parse::<OffloadMode>().is_err());
                continue;
            }
            assert_eq!(s.parse::<OffloadMode>().unwrap(), mode, "{s}");
            assert_eq!(mode.as_str().parse::<OffloadMode>().unwrap(), mode);
        }
        assert!("bogus".parse::<OffloadMode>().is_err());
        assert_eq!(
            serde_json::to_string(&OffloadMode::CpuDisk).unwrap(),
            "\"cpu+disk\""
        );
        assert_eq!(
            serde_json::from_str::<OffloadMode>("\"gpu+ram\"").unwrap(),
            OffloadMode::GpuRam
        );
    }

    #[test]
    fn gpu_full_fits_or_errors_with_honest_budget() {
        let geom = TierGeometry::synthetic_dense(4, 64 * MIB, 64 * MIB, MIB);
        let mut p = policy(OffloadMode::Gpu);
        p.vram_budget_mib = Some(1024);
        let plan = plan_offload(&geom, &p).unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::Gpu);
        assert_eq!(plan.n_gpu_layers, 4);
        assert_eq!(plan.vram_active_bytes, plan.active_bytes_per_token);
        assert_eq!(plan.stream_active_bytes, 0);
        assert_eq!(plan.estimate.bound, "vram");
        assert!(plan.estimate.tokens_per_sec_upper > 400.0);

        let mut tiny = p.clone();
        tiny.vram_budget_mib = Some(1);
        let err = plan_offload(&geom, &tiny).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("impossible offload plan (gpu)"), "{msg}");
        assert!(msg.contains("exceeding the VRAM budget"), "{msg}");
    }

    #[test]
    fn cpu_gpu_picks_largest_gpu_suffix_and_rejects_tiny_vram() {
        let geom = dense_geom();
        let mut p = policy(OffloadMode::CpuGpu);
        p.vram_budget_mib = Some(2048);
        let plan = plan_offload(&geom, &p).unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::CpuGpu);
        assert!(plan.n_gpu_layers > 0 && plan.n_gpu_layers < 32);
        assert!(plan.vram_active_bytes > 0);
        assert!(plan.stream_active_bytes > 0);
        let sum = plan.vram_active_bytes + plan.ram_active_bytes + plan.stream_active_bytes;
        assert_eq!(sum, plan.active_bytes_per_token);

        let mut tiny = p.clone();
        tiny.vram_budget_mib = Some(1);
        let err = plan_offload(&geom, &tiny).unwrap_err();
        assert!(err.to_string().contains("too small for a CPU+GPU split"));
    }

    #[test]
    fn gpu_ram_moe_splits_vram_and_host_ram_and_requires_ram_budget() {
        let geom = moe_geom();
        let mut p = policy(OffloadMode::GpuRam);
        p.vram_budget_mib = Some(160);
        let err = plan_offload(&geom, &p).unwrap_err();
        assert!(err
            .to_string()
            .contains("requires a positive host RAM budget"));

        p.ram_budget_mib = Some(2048);
        p.moe_host_cache_mib = Some(1024);
        let plan = plan_offload(&geom, &p).unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::GpuRam);
        assert!(plan.n_gpu_layers >= 1 && plan.n_gpu_layers < 8);
        assert_eq!(plan.ram_resident_bytes, 1024 * MIB);
        assert!(plan.ram_active_bytes > 0);
        assert!(plan.stream_active_bytes > 0);
        let sum = plan.vram_active_bytes + plan.ram_active_bytes + plan.stream_active_bytes;
        assert_eq!(sum, plan.active_bytes_per_token);
    }

    #[test]
    fn gpu_ram_dense_errors_when_prefix_exceeds_ram_budget() {
        let geom = dense_geom();
        let mut p = policy(OffloadMode::GpuRam);
        p.vram_budget_mib = Some(2048);
        p.ram_budget_mib = Some(512);
        let err = plan_offload(&geom, &p).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("dense host tier needs"), "{msg}");
        p.ram_budget_mib = Some(8192);
        let plan = plan_offload(&geom, &p).unwrap();
        assert!(plan.ram_resident_bytes > 0);
        assert!(plan.ram_resident_bytes <= 8192 * MIB);
        assert!(plan.ram_active_bytes > 0);
        assert_eq!(plan.stream_active_bytes, 0);
        let sum = plan.vram_active_bytes + plan.ram_active_bytes + plan.stream_active_bytes;
        assert_eq!(sum, plan.active_bytes_per_token);

        // Dense cpu+disk/cpu with an explicit RAM budget attributes the
        // bounded dense host-RAM LRU fraction instead of pure mmap streaming.
        for mode in [OffloadMode::Cpu, OffloadMode::CpuDisk] {
            let mut dp = policy(mode);
            dp.ram_budget_mib = Some(1024);
            let dplan = plan_offload(&geom, &dp).unwrap();
            assert_eq!(dplan.ram_resident_bytes, 1024 * MIB);
            assert!(dplan.ram_active_bytes > 0);
            assert!(dplan.stream_active_bytes > 0);
            let sum = dplan.vram_active_bytes + dplan.ram_active_bytes + dplan.stream_active_bytes;
            assert_eq!(sum, dplan.active_bytes_per_token);
            assert!(dplan.notes.iter().any(|n| n.contains("dense host-RAM LRU")));
        }
    }

    #[test]
    fn cpu_disk_requires_disk_dir_for_moe_and_models_prefetch_staging() {
        let geom = moe_geom();
        let mut p = policy(OffloadMode::CpuDisk);
        let err = plan_offload(&geom, &p).unwrap_err();
        assert!(err.to_string().contains("requires --moe-expert-dir"));
        p.disk_dir = Some(PathBuf::from("experts"));
        p.prefetch_slots = 3;
        p.ram_budget_mib = Some(512);
        let plan = plan_offload(&geom, &p).unwrap();
        assert_eq!(plan.n_gpu_layers, 0);
        assert_eq!(plan.resolved_mode, OffloadMode::CpuDisk);
        let record = expert_record_bytes(&geom);
        assert_eq!(record, 16 * MIB);
        assert_eq!(plan.staging_bytes, 3 * record);
        assert_eq!(plan.disk_pack_bytes, 8 * 32 * record);
        assert_eq!(plan.prefetch_slots, 3);
        assert!(plan.ram_active_bytes > 0 && plan.stream_active_bytes > 0);
        // With 512 MiB of 4096 MiB experts cached: 1/8 of active experts are RAM-resident.
        assert!(plan.ram_active_bytes > 0);
        assert!(plan.estimate.tokens_per_sec_disk_bound < plan.estimate.tokens_per_sec_upper);
        assert!(plan.notes.iter().any(|n| n.contains("CPU+disk MoE")));

        p.prefetch_slots = 9;
        assert!(plan_offload(&geom, &p).is_err());
    }

    #[test]
    fn cpu_dense_uses_mmap_page_cache_and_roofline_is_honest() {
        // 0.5B-ish: 1 GiB active weights. RAM 55 GB/s -> ~55 tok/s upper;
        // NVMe 14.7 GB/s -> ~14.7 tok/s cold dense.
        let geom = TierGeometry::synthetic_dense(24, 40 * MIB, 100 * MIB, 0);
        let plan = plan_offload(&geom, &policy(OffloadMode::Cpu)).unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::Cpu);
        assert_eq!(plan.vram_active_bytes, 0);
        assert_eq!(plan.ram_active_bytes, 0);
        assert_eq!(plan.stream_active_bytes, plan.active_bytes_per_token);
        let active_gb = plan.active_bytes_per_token as f64 / 1e9;
        assert!((plan.estimate.tokens_per_sec_upper - 55.0 / active_gb).abs() < 0.01);
        assert!((plan.estimate.tokens_per_sec_disk_bound - 14.7 / active_gb).abs() < 0.01);

        // A 70B-class dense Q4 model (~35 GiB active) cannot hit 150 tok/s on
        // this workstation at any tier; the roofline makes that explicit.
        let big = TierGeometry::synthetic_dense(80, 420 * MIB, 512 * MIB, 0);
        let big_plan = plan_offload(&big, &policy(OffloadMode::Cpu)).unwrap();
        assert!(big_plan.estimate.tokens_per_sec_upper < 5.0);
        let mut gpu_big = policy(OffloadMode::Gpu);
        gpu_big.vram_budget_mib = Some(16384);
        assert!(plan_offload(&big, &gpu_big).is_err());
    }

    #[test]
    fn moe_sparsity_roofline_demonstrates_active_parameter_lever() {
        // 70B-ish Q4 MoE geometry: 64 layers, 128 experts top-8, 5 MiB per
        // routed expert (~41 GiB total weights) and ~4 GiB active weights/token.
        let geom = TierGeometry::synthetic_moe(64, 128, 8, 16 * MIB, 5 * MIB, 512 * MIB, MIB);
        let active = geom.active_weight_bytes_per_token();
        assert!(active > 2048 * MIB && active < 8192 * MIB);
        assert!(geom.total_weight_bytes() > 40_000 * MIB);
        let total = geom.total_weight_bytes();
        let active_expert = geom
            .layer_expert_bytes
            .iter()
            .map(|&e| e * 8 / 128)
            .sum::<u64>();
        assert!(active - active_expert < 2048 * MIB);
        let mut p = policy(OffloadMode::Cpu);
        p.moe_host_cache_mib = Some(16384);
        let plan = plan_offload(&geom, &p).unwrap();
        // 16 GiB host cache vs ~40 GiB experts: only ~40% of active routed
        // experts are RAM-resident, and the rest are NVMe-limited. The honest
        // roofline is far below the 150–300 tok/s target at this geometry;
        // reaching that requires a much smaller active set (higher sparsity /
        // lower-bit experts / aggressive cache-pinned hot experts) or more
        // bandwidth than this workstation has.
        assert_eq!(plan.ram_resident_bytes, 16384 * MIB);
        assert!(plan.ram_active_bytes > 0 && plan.stream_active_bytes > 0);
        assert!(plan.estimate.tokens_per_sec_upper > plan.estimate.tokens_per_sec_disk_bound);
        assert!(plan.estimate.tokens_per_sec_upper < 50.0);
        assert!(plan.estimate.tokens_per_sec_disk_bound < 10.0);
        let _ = total;
    }

    #[test]
    fn gpu_disk_requires_a_disk_resource_and_models_modes() {
        let dense = dense_geom();
        let mut p = policy(OffloadMode::GpuDisk);
        let err = plan_offload(&dense, &p).unwrap_err();
        assert!(err.to_string().contains("requires --kv-page-dir"));
        p.paged_kv = true;
        p.vram_budget_mib = Some(4096);
        let plan = plan_offload(&dense, &p).unwrap();
        assert_eq!(plan.n_gpu_layers, dense.n_layer);
        assert_eq!(plan.vram_active_bytes, plan.active_bytes_per_token);
        assert!(plan.disk_pack_bytes > 0);

        let moe = moe_geom();
        let mut mp = policy(OffloadMode::GpuDisk);
        mp.vram_budget_mib = Some(512); // non-expert 8*4=32 + head 64 + kv + scratch fits
        let err = plan_offload(&moe, &mp).unwrap_err();
        assert!(err.to_string().contains("--moe-expert-dir"));
        mp.disk_dir = Some(PathBuf::from("experts"));
        mp.prefetch_slots = 4;
        let plan = plan_offload(&moe, &mp).unwrap();
        assert_eq!(plan.n_gpu_layers, moe.n_layer);
        assert_eq!(plan.ram_active_bytes, 0);
        assert!(plan.stream_active_bytes > 0);
        assert_eq!(plan.pcie_transfer_bytes, plan.stream_active_bytes);
        assert!(plan.staging_bytes > 0);
        assert!(
            plan.estimate.bound == "vram"
                || plan.estimate.bound == "pcie"
                || plan.estimate.bound == "disk"
        );
        // With a host RAM cache, part of the non-VRAM expert active bytes are
        // attributed to the RAM LRU tier; the PCIe transfer includes both RAM
        // and disk-served experts.
        mp.moe_host_cache_mib = Some(1024);
        let cached_plan = plan_offload(&moe, &mp).unwrap();
        assert_eq!(cached_plan.ram_resident_bytes, 1024 * MIB);
        assert!(cached_plan.ram_active_bytes > 0);
        assert!(cached_plan.stream_active_bytes > 0);
        assert_eq!(
            cached_plan.pcie_transfer_bytes,
            cached_plan.ram_active_bytes + cached_plan.stream_active_bytes
        );
        let sum = cached_plan.vram_active_bytes
            + cached_plan.ram_active_bytes
            + cached_plan.stream_active_bytes;
        assert_eq!(sum, cached_plan.active_bytes_per_token);
        assert!(cached_plan.notes.iter().any(|n| n.contains("host RAM LRU")));
    }

    #[test]
    fn gpu_full_moe_secondary_host_disk_tier_is_planned_and_reconciled() {
        let geom = moe_geom();
        let mut p = policy(OffloadMode::Gpu);
        p.vram_budget_mib = Some(8192);
        p.moe_host_cache_mib = Some(1024);
        p.disk_dir = Some(PathBuf::from("experts"));
        p.prefetch_slots = 3;
        let plan = plan_offload(&geom, &p).unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::Gpu);
        assert_eq!(plan.n_gpu_layers, geom.n_layer);
        assert_eq!(plan.ram_resident_bytes, 1024 * MIB);
        assert!(plan.disk_pack_bytes > 0 && plan.staging_bytes > 0);
        assert!(plan
            .notes
            .iter()
            .any(|n| n.contains("full-GPU MoE secondary expert tier")));
        // Reconcile preserves the configured host/disk secondary tier and
        // accounts non-resident active experts against the RAM/stream split.
        let reconciled = reconcile_plan_with_backend(
            &geom,
            &plan,
            geom.n_layer,
            Some(MoeGpuResidency {
                pool_bytes: geom.gpu_expert_bytes * 8,
                upload_ring_bytes: geom.gpu_expert_bytes,
            }),
            true,
            false,
        );
        assert!(reconciled.executed);
        assert_eq!(reconciled.resolved_mode, OffloadMode::Gpu);
        assert_eq!(reconciled.ram_resident_bytes, 1024 * MIB);
        assert!(reconciled.ram_active_bytes > 0);
        assert!(reconciled.stream_active_bytes > 0);
        assert_eq!(
            reconciled.pcie_transfer_bytes,
            reconciled.ram_active_bytes + reconciled.stream_active_bytes
        );
        let sum = reconciled.vram_active_bytes
            + reconciled.ram_active_bytes
            + reconciled.stream_active_bytes;
        assert_eq!(sum, reconciled.active_bytes_per_token);
    }

    #[test]
    fn gpu_ram_full_gpu_moe_outcome_uses_host_tier_for_expert_misses() {
        let geom = moe_geom();
        let mut p = policy(OffloadMode::GpuRam);
        p.vram_budget_mib = Some(2048);
        p.ram_budget_mib = Some(1024);
        let plan = plan_offload(&geom, &p).unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::GpuRam);
        assert_eq!(plan.n_gpu_layers, geom.n_layer, "full-GPU outcome");
        assert_eq!(plan.ram_resident_bytes, 1024 * MIB);
        assert!(plan.ram_active_bytes > 0);
        assert!(plan.stream_active_bytes > 0);
        let sum = plan.vram_active_bytes + plan.ram_active_bytes + plan.stream_active_bytes;
        assert_eq!(sum, plan.active_bytes_per_token);
        assert!(plan
            .notes
            .iter()
            .any(|n| n.contains("full-GPU MoE expert cache misses")));
    }

    #[test]
    fn auto_mode_prefers_vram_then_hybrid_then_cpu() {
        let small = TierGeometry::synthetic_dense(4, 32 * MIB, 32 * MIB, MIB);
        let mut p = policy(OffloadMode::Auto);
        p.vram_budget_mib = Some(1024);
        let plan = plan_offload(&small, &p).unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::Gpu);
        assert_eq!(plan.requested_mode, OffloadMode::Auto);

        let bigger = dense_geom();
        p.vram_budget_mib = Some(2048);
        let plan = plan_offload(&bigger, &p).unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::CpuGpu);
        assert!(plan.n_gpu_layers > 0 && plan.n_gpu_layers < bigger.n_layer);

        p.vram_budget_mib = Some(1);
        let plan = plan_offload(&bigger, &p).unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::Cpu);
        assert_eq!(plan.n_gpu_layers, 0);
    }

    #[test]
    fn invalid_budgets_and_prefetch_slots_are_rejected() {
        let geom = dense_geom();
        let mut p = policy(OffloadMode::Gpu);
        p.vram_budget_mib = Some(0);
        assert!(plan_offload(&geom, &p).is_err());
        let mut p = policy(OffloadMode::Cpu);
        p.prefetch_slots = 1;
        assert!(plan_offload(&geom, &p).is_err());
        p.prefetch_slots = 5;
        assert!(plan_offload(&geom, &p).is_err());
        p.prefetch_slots = 0;
        assert_eq!(plan_offload(&geom, &p).unwrap().prefetch_slots, 2);
        // Host cache disabled with disk dir is still a valid streaming plan.
        let moe = moe_geom();
        let mut md = policy(OffloadMode::CpuDisk);
        md.disk_dir = Some(PathBuf::from("experts"));
        md.moe_host_cache_mib = Some(0);
        let plan = plan_offload(&moe, &md).unwrap();
        assert_eq!(plan.ram_resident_bytes, 0);
        assert_eq!(plan.ram_active_bytes, 0);
        assert_eq!(plan.stream_active_bytes, plan.active_bytes_per_token);

        // `ram_budget_mib = 0` is always invalid; only the MoE host cache
        // budget accepts 0 (disable cache).
        let mut bad_ram = policy(OffloadMode::Cpu);
        bad_ram.ram_budget_mib = Some(0);
        assert!(plan_offload(&moe, &bad_ram).is_err());
        bad_ram.ram_budget_mib = None;
        bad_ram.moe_host_cache_mib = Some(0);
        assert!(plan_offload(&moe, &bad_ram).is_ok());
    }

    #[test]
    fn paged_kv_gpu_disk_excludes_logical_kv_from_vram_need() {
        // 3 GiB dense weights/head + 2.1 GiB logical f16 KV; 4 GiB VRAM budget.
        // In-memory full GPU needs ~5.6 GiB (fails), while paged KV only needs
        // weights + scratch/headroom (~3.3 GiB) and must succeed.
        let geom = TierGeometry::synthetic_dense(30, 100 * MIB, 0, 70 * MIB);
        let mut p = policy(OffloadMode::GpuDisk);
        p.paged_kv = true;
        p.vram_budget_mib = Some(4096);
        let plan = plan_offload(&geom, &p).unwrap();
        assert_eq!(plan.resolved_mode, OffloadMode::GpuDisk);
        assert_eq!(plan.n_gpu_layers, geom.n_layer);
        assert_eq!(plan.vram_active_bytes, plan.active_bytes_per_token);
        assert!(plan.notes.iter().any(|n| n.contains("paged KV")));
        assert!(!plan.executed);

        // Without paging, full GPU does not fit the heavy logical KV.
        let mut full = policy(OffloadMode::Gpu);
        full.vram_budget_mib = Some(4096);
        let err = plan_offload(&geom, &full).unwrap_err();
        assert!(err.to_string().contains("exceeding the VRAM budget"));

        // Auto with paged KV resolves to GpuDisk (not an error/CPU plan).
        let mut auto = policy(OffloadMode::Auto);
        auto.paged_kv = true;
        auto.vram_budget_mib = Some(4096);
        let auto_plan = plan_offload(&geom, &auto).unwrap();
        assert_eq!(auto_plan.resolved_mode, OffloadMode::GpuDisk);
        assert_eq!(auto_plan.requested_mode, OffloadMode::Auto);
        assert_eq!(auto_plan.n_gpu_layers, geom.n_layer);

        // Weights themselves exceeding VRAM still fail clearly (excluding KV).
        p.vram_budget_mib = Some(2048);
        let err = plan_offload(&geom, &p).unwrap_err();
        assert!(err.to_string().contains("excluding paged KV"));
    }

    #[test]
    fn moe_gpu_plans_reserve_expert_pool_and_ring_and_track_active_experts() {
        let geom = moe_geom();
        let reserve = 2 * geom.gpu_expert_bytes;
        let mut p = policy(OffloadMode::CpuGpu);
        p.vram_budget_mib = Some(160);
        let plan = plan_offload(&geom, &p).unwrap();
        assert!(plan.n_gpu_layers >= 1 && plan.n_gpu_layers < geom.n_layer);
        assert!(
            plan.moe_expert_cache_bytes >= reserve,
            "pool+ring reserve {} < minimum {}",
            plan.moe_expert_cache_bytes,
            reserve
        );
        assert!(plan.moe_upload_ring_bytes > 0);
        assert!(plan.moe_expert_cache_bytes <= plan.vram_resident_bytes);
        // Active bytes sum stays consistent and GPU-missed active experts are
        // attributed to the PCIe/stream tier rather than free VRAM.
        let sum = plan.vram_active_bytes + plan.ram_active_bytes + plan.stream_active_bytes;
        assert_eq!(sum, plan.active_bytes_per_token);
        assert!(plan.pcie_transfer_bytes > 0);
        assert!(plan.pcie_transfer_bytes <= plan.stream_active_bytes);
    }

    #[test]
    fn reconcile_plan_uses_actual_backend_layers_and_moe_residency() {
        let geom = moe_geom();
        let mut p = policy(OffloadMode::GpuRam);
        p.vram_budget_mib = Some(160);
        p.ram_budget_mib = Some(2048);
        let advisory = plan_offload(&geom, &p).unwrap();
        assert!(!advisory.executed);

        // Actual hybrid backend put 5 GPU layers and allocated pool + ring.
        let pool = 3 * geom.gpu_expert_bytes;
        let ring = geom.gpu_expert_bytes;
        let reconciled = reconcile_plan_with_backend(
            &geom,
            &advisory,
            5,
            Some(MoeGpuResidency {
                pool_bytes: pool,
                upload_ring_bytes: ring,
            }),
            false,
            false,
        );
        assert!(reconciled.executed);
        assert_eq!(reconciled.resolved_mode, OffloadMode::GpuRam);
        assert_eq!(reconciled.n_gpu_layers, 5);
        assert_eq!(reconciled.moe_expert_cache_bytes, pool);
        assert_eq!(reconciled.moe_upload_ring_bytes, ring);
        assert!(
            reconciled.vram_resident_bytes >= pool + ring,
            "vram residency must include pool+ring: {}",
            reconciled.vram_resident_bytes
        );
        let sum = reconciled.vram_active_bytes
            + reconciled.ram_active_bytes
            + reconciled.stream_active_bytes;
        assert_eq!(sum, reconciled.active_bytes_per_token);
        assert!(reconciled.estimate.tokens_per_sec_upper > 0.0);

        // Actual backend fell back to CPU (0 GPU layers): plan must say CPU,
        // not keep the pre-load GPU/hybrid prediction.
        let cpu = reconcile_plan_with_backend(&geom, &advisory, 0, None, false, false);
        assert!(cpu.executed);
        assert_eq!(cpu.resolved_mode, OffloadMode::Cpu);
        assert_eq!(cpu.n_gpu_layers, 0);
        assert_eq!(cpu.vram_active_bytes, 0);
        assert_eq!(cpu.vram_resident_bytes, 0);
        assert_eq!(
            cpu.active_bytes_per_token,
            cpu.ram_active_bytes + cpu.stream_active_bytes
        );

        // Actual full-GPU MoE includes expert pool + ring in residency and
        // counts non-resident active experts as PCIe streamed.
        let full = reconcile_plan_with_backend(
            &geom,
            &advisory,
            geom.n_layer,
            Some(MoeGpuResidency {
                pool_bytes: geom.gpu_expert_bytes * 4,
                upload_ring_bytes: ring,
            }),
            false,
            false,
        );
        assert_eq!(full.resolved_mode, OffloadMode::Gpu);
        assert_eq!(full.n_gpu_layers, geom.n_layer);
        assert!(full.pcie_transfer_bytes > 0);
        assert!(
            full.vram_resident_bytes >= 4 * geom.gpu_expert_bytes + ring,
            "full-GPU residency must include actual pool + ring: {}",
            full.vram_resident_bytes
        );
    }

    #[test]
    fn geometry_from_gguf_rejects_mismatched_moe_layout_and_propagates_errors() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
        use loki_gguf::GgmlType;
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, mut cfg) = write_tiny_moe_model_in_memory("offload-geom", &spec);
        let geom =
            geometry_from_gguf(&gguf, &cfg, 64, 1, KvCacheType::F16, GpuWeightFormat::F16).unwrap();
        assert!(geom.is_moe());
        assert!(geom.total_gpu_weight_bytes() > 0);
        assert!(geom.head_bytes > 0 && geom.gpu_head_bytes > 0);
        // Config claims dense while the GGUF has routed-expert tensors.
        cfg.n_expert = 0;
        cfg.n_expert_used = 0;
        let err = geometry_from_gguf(&gguf, &cfg, 64, 1, KvCacheType::F16, GpuWeightFormat::F16)
            .unwrap_err();
        assert!(
            err.to_string().contains("routed-expert tensor layout"),
            "{err}"
        );
    }
}
