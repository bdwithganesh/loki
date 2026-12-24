//! Host-authoritative GPU MoE expert cache: slot layout, pool planning, LRU
//! cache with per-wave pinning, and mmap-to-GPU-format expert packing.
//!
//! Pure Rust (no wgpu types) so the eviction/pinning/planning logic and the
//! packing math are unit-testable without a GPU.

use half::f16;
use loki_gguf::quant::{dequantize_row, dequantize_row_simd, QuantError};
use loki_gguf::{GgmlType, GgufFile, TensorInfo};
use serde::{Deserialize, Serialize};

use crate::config::{GpuWeightFormat, ModelConfig, MoeExpertFormat};
use crate::EngineError;

/// Sentinel for "no slot / no link" in the cache's u32 indices.
pub(crate) const NONE: u32 = u32::MAX;
/// Maximum number of sharded GPU buffers backing the expert cache. A single
/// buffer is bounded by `max_storage_buffer_binding_size` / `max_buffer_size`.
pub(crate) const MAX_MOE_SHARDS: u32 = 16;

/// Maximum number of persistent slots in the mapped MoE upload ring.
pub(crate) const MOE_UPLOAD_RING_MAX_SLOTS: u32 = 8;

/// Size in bytes of the read-only IQ2/IQ1/IQ3 grid/sign lookup-table buffer
/// bound at binding 6 for raw MoE shaders (8,480 little-endian u32 words).
/// Allocated once per shared `GpuMoe` context and accounted once in MoE
/// planner aux sizing (`planner::build_input`).
pub(crate) const MOE_RAW_TABLES_BYTES: u64 = 33_920;

/// Upload-ring slot count for an expert cache with `pool_slots` resident pool
/// slots: `min(pool_slots, 8)` (0 when the pool has no slots).
pub(crate) fn upload_ring_slots_for(pool_slots: u32) -> u32 {
    pool_slots.min(MOE_UPLOAD_RING_MAX_SLOTS)
}

/// Supported raw GGML block types that can be stored and decoded on the GPU.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RawQuantType {
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_0,
    Q4_0,
    Q5_0,
    Q2_K,
    Q3_K,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    MXFP4,
    IQ4_XS,
    IQ1_S,
    IQ1_M,
    Q4_1,
    Q5_1,
    Q8_1,
    Q8_K,
    Q2_0,
    Q1_0,
    IQ4_NL,
    IQ3_XXS,
    IQ3_S,
    TQ1_0,
    TQ2_0,
    NVFP4,
    PTQ1_0,
}

impl RawQuantType {
    pub const ALL: [RawQuantType; 28] = [
        RawQuantType::Q4_K,
        RawQuantType::Q5_K,
        RawQuantType::Q6_K,
        RawQuantType::Q8_0,
        RawQuantType::Q4_0,
        RawQuantType::Q5_0,
        RawQuantType::Q2_K,
        RawQuantType::Q3_K,
        RawQuantType::IQ2_XXS,
        RawQuantType::IQ2_XS,
        RawQuantType::MXFP4,
        RawQuantType::IQ2_S,
        RawQuantType::IQ4_XS,
        RawQuantType::IQ1_S,
        RawQuantType::IQ1_M,
        RawQuantType::Q4_1,
        RawQuantType::Q5_1,
        RawQuantType::Q8_1,
        RawQuantType::Q8_K,
        RawQuantType::Q2_0,
        RawQuantType::Q1_0,
        RawQuantType::IQ4_NL,
        RawQuantType::IQ3_XXS,
        RawQuantType::IQ3_S,
        RawQuantType::TQ1_0,
        RawQuantType::TQ2_0,
        RawQuantType::NVFP4,
        RawQuantType::PTQ1_0,
    ];

    pub fn from_ggml(ty: GgmlType) -> Option<Self> {
        Some(match ty {
            GgmlType::Q4_K => RawQuantType::Q4_K,
            GgmlType::Q5_K => RawQuantType::Q5_K,
            GgmlType::Q6_K => RawQuantType::Q6_K,
            GgmlType::Q8_0 => RawQuantType::Q8_0,
            GgmlType::Q4_0 => RawQuantType::Q4_0,
            GgmlType::Q5_0 => RawQuantType::Q5_0,
            GgmlType::Q2_K => RawQuantType::Q2_K,
            GgmlType::Q3_K => RawQuantType::Q3_K,
            GgmlType::IQ2_XXS => RawQuantType::IQ2_XXS,
            GgmlType::IQ2_XS => RawQuantType::IQ2_XS,
            GgmlType::MXFP4 => RawQuantType::MXFP4,
            GgmlType::IQ2_S => RawQuantType::IQ2_S,
            GgmlType::IQ4_XS => RawQuantType::IQ4_XS,
            GgmlType::IQ1_S => RawQuantType::IQ1_S,
            GgmlType::IQ1_M => RawQuantType::IQ1_M,
            GgmlType::Q4_1 => RawQuantType::Q4_1,
            GgmlType::Q5_1 => RawQuantType::Q5_1,
            GgmlType::Q8_1 => RawQuantType::Q8_1,
            GgmlType::Q8_K => RawQuantType::Q8_K,
            GgmlType::Q2_0 => RawQuantType::Q2_0,
            GgmlType::Q1_0 => RawQuantType::Q1_0,
            GgmlType::IQ4_NL => RawQuantType::IQ4_NL,
            GgmlType::IQ3_XXS => RawQuantType::IQ3_XXS,
            GgmlType::IQ3_S => RawQuantType::IQ3_S,
            GgmlType::TQ1_0 => RawQuantType::TQ1_0,
            GgmlType::TQ2_0 => RawQuantType::TQ2_0,
            GgmlType::NVFP4 => RawQuantType::NVFP4,
            GgmlType::PTQ1_0 => RawQuantType::PTQ1_0,
            _ => return None,
        })
    }

    pub fn ggml(self) -> GgmlType {
        match self {
            RawQuantType::Q4_K => GgmlType::Q4_K,
            RawQuantType::Q5_K => GgmlType::Q5_K,
            RawQuantType::Q6_K => GgmlType::Q6_K,
            RawQuantType::Q8_0 => GgmlType::Q8_0,
            RawQuantType::Q4_0 => GgmlType::Q4_0,
            RawQuantType::Q5_0 => GgmlType::Q5_0,
            RawQuantType::Q2_K => GgmlType::Q2_K,
            RawQuantType::Q3_K => GgmlType::Q3_K,
            RawQuantType::IQ2_XXS => GgmlType::IQ2_XXS,
            RawQuantType::IQ2_XS => GgmlType::IQ2_XS,
            RawQuantType::MXFP4 => GgmlType::MXFP4,
            RawQuantType::IQ2_S => GgmlType::IQ2_S,
            RawQuantType::IQ4_XS => GgmlType::IQ4_XS,
            RawQuantType::IQ1_S => GgmlType::IQ1_S,
            RawQuantType::IQ1_M => GgmlType::IQ1_M,
            RawQuantType::Q4_1 => GgmlType::Q4_1,
            RawQuantType::Q5_1 => GgmlType::Q5_1,
            RawQuantType::Q8_1 => GgmlType::Q8_1,
            RawQuantType::Q8_K => GgmlType::Q8_K,
            RawQuantType::Q2_0 => GgmlType::Q2_0,
            RawQuantType::Q1_0 => GgmlType::Q1_0,
            RawQuantType::IQ4_NL => GgmlType::IQ4_NL,
            RawQuantType::IQ3_XXS => GgmlType::IQ3_XXS,
            RawQuantType::IQ3_S => GgmlType::IQ3_S,
            RawQuantType::TQ1_0 => GgmlType::TQ1_0,
            RawQuantType::TQ2_0 => GgmlType::TQ2_0,
            RawQuantType::NVFP4 => GgmlType::NVFP4,
            RawQuantType::PTQ1_0 => GgmlType::PTQ1_0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            RawQuantType::Q4_K => "Q4_K",
            RawQuantType::Q5_K => "Q5_K",
            RawQuantType::Q6_K => "Q6_K",
            RawQuantType::Q8_0 => "Q8_0",
            RawQuantType::Q4_0 => "Q4_0",
            RawQuantType::Q5_0 => "Q5_0",
            RawQuantType::Q2_K => "Q2_K",
            RawQuantType::Q3_K => "Q3_K",
            RawQuantType::IQ2_XXS => "IQ2_XXS",
            RawQuantType::IQ2_XS => "IQ2_XS",
            RawQuantType::MXFP4 => "MXFP4",
            RawQuantType::IQ2_S => "IQ2_S",
            RawQuantType::IQ4_XS => "IQ4_XS",
            RawQuantType::IQ1_S => "IQ1_S",
            RawQuantType::IQ1_M => "IQ1_M",
            RawQuantType::Q4_1 => "Q4_1",
            RawQuantType::Q5_1 => "Q5_1",
            RawQuantType::Q8_1 => "Q8_1",
            RawQuantType::Q8_K => "Q8_K",
            RawQuantType::Q2_0 => "Q2_0",
            RawQuantType::Q1_0 => "Q1_0",
            RawQuantType::IQ4_NL => "IQ4_NL",
            RawQuantType::IQ3_XXS => "IQ3_XXS",
            RawQuantType::IQ3_S => "IQ3_S",
            RawQuantType::TQ1_0 => "TQ1_0",
            RawQuantType::TQ2_0 => "TQ2_0",
            RawQuantType::NVFP4 => "NVFP4",
            RawQuantType::PTQ1_0 => "PTQ1_0",
        }
    }

    pub fn block_size(self) -> usize {
        self.ggml().block_size()
    }

    pub fn block_bytes(self) -> usize {
        self.ggml().type_size()
    }
}

impl std::fmt::Display for RawQuantType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Raw GGML types stored in one expert slot: gate/up share one type, down uses
/// its own (e.g. Q4_K_M: gate/up `Q4_K` + down `Q6_K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RawExpertKind {
    pub gate_ty: RawQuantType,
    pub down_ty: RawQuantType,
}

impl RawExpertKind {
    pub fn label(&self) -> String {
        format!("{}/{}", self.gate_ty.name(), self.down_ty.name())
    }
}

/// Storage mode for resident GPU MoE experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpertStorageMode {
    /// Phase-1 packed dense GPU format (`f16`/`f32`/`q8_0` words).
    Packed(GpuWeightFormat),
    /// Raw GGML quantized blocks copied directly from the GGUF mmap.
    Raw(RawExpertKind),
}

impl ExpertStorageMode {
    pub fn label(&self) -> String {
        match self {
            ExpertStorageMode::Packed(fmt) => format!("packed {fmt}"),
            ExpertStorageMode::Raw(kind) => format!("raw {}", kind.label()),
        }
    }
}

impl std::fmt::Display for ExpertStorageMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label())
    }
}

/// Word layout of one resident expert slot, shared by the packer/raw copier and
/// WGSL kernels.
///
/// A slot stores the expert's three matrices contiguously: gate rows
/// `[n_ff_expert, n_embd]`, up rows `[n_ff_expert, n_embd]`, then down rows
/// `[n_embd, n_ff_expert]`. All offsets are in u32 words. Packed slots hold
/// dense-format words; raw slots hold little-endian raw GGML row bytes, with
/// each row padded up to a 4-byte word boundary so WGSL can address rows with
/// `u32` word bases (`row_words_embd`/`row_words_ff` words per row).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExpertSlotLayout {
    /// Packed dense format or raw GGML storage mode.
    pub storage: ExpertStorageMode,
    /// Raw gate/up type (`None` for packed slots; gate and up share one type).
    pub gate_ty: Option<RawQuantType>,
    /// Raw down type (`None` for packed slots).
    pub down_ty: Option<RawQuantType>,
    /// u32 words per row of a matrix with `n_embd` columns (gate/up).
    pub row_words_embd: u32,
    /// u32 words per row of a matrix with `n_ff_expert` columns (down).
    pub row_words_ff: u32,
    pub gate_words: u32,
    pub up_words: u32,
    pub down_words: u32,
    pub slot_words: u32,
    pub slot_bytes: u64,
}

impl ExpertSlotLayout {
    /// Validate the GPU weight-format width constraints for a packed layout.
    #[cfg(test)]
    pub(crate) fn new(cfg: &ModelConfig, fmt: GpuWeightFormat) -> Result<Self, String> {
        Self::from_storage(cfg, ExpertStorageMode::Packed(fmt))
    }

    /// Validate widths for `storage` and compute the slot word layout.
    pub(crate) fn from_storage(
        cfg: &ModelConfig,
        storage: ExpertStorageMode,
    ) -> Result<Self, String> {
        let e = cfg.n_embd;
        let ffe = cfg.n_ff_expert;
        if cfg.n_expert == 0 {
            return Err("MoE expert slot layout requires n_expert > 0".to_string());
        }
        if e == 0 || ffe == 0 {
            return Err(format!(
                "MoE expert slot layout requires positive n_embd/n_ff_expert, got {e}/{ffe}"
            ));
        }
        let words_from_bytes = |bytes: u64, what: &str| -> Result<u32, String> {
            let words = bytes.div_ceil(4);
            u32::try_from(words)
                .map_err(|_| format!("MoE expert {what} row width exceeds 32-bit word indexing"))
        };
        let (row_words_embd, row_words_ff, gate_ty, down_ty) = match storage {
            ExpertStorageMode::Packed(fmt) => {
                let row_words = |cols: usize, what: &str| -> Result<u32, String> {
                    let words = match fmt {
                        GpuWeightFormat::F32 => cols,
                        GpuWeightFormat::Auto | GpuWeightFormat::F16 => {
                            if cols % 2 != 0 {
                                return Err(format!(
                                    "GPU f16 weights require even matrix widths, but MoE expert {what} has {cols} columns; use --gpu-weights f32 or q8_0"
                                ));
                            }
                            cols / 2
                        }
                        GpuWeightFormat::Q8_0 => {
                            if cols % 32 != 0 {
                                return Err(format!(
                                    "GPU q8_0 weights require matrix widths divisible by 32, but MoE expert {what} has {cols} columns; use --gpu-weights f16 or f32"
                                ));
                            }
                            (cols / 32) * 9
                        }
                    };
                    u32::try_from(words).map_err(|_| {
                        format!("MoE expert {what} row width {cols} exceeds 32-bit word indexing")
                    })
                };
                (
                    row_words(e, "gate/up input (n_embd)")?,
                    row_words(ffe, "down input (n_ff_expert)")?,
                    None,
                    None,
                )
            }
            ExpertStorageMode::Raw(kind) => {
                let gate_bs = kind.gate_ty.block_size() as u64;
                let gate_bb = kind.gate_ty.block_bytes() as u64;
                let down_bs = kind.down_ty.block_size() as u64;
                let down_bb = kind.down_ty.block_bytes() as u64;
                if (e as u64) % gate_bs != 0 {
                    return Err(format!(
                        "raw GPU MoE experts with {} gate/up rows require n_embd {e} divisible by block size {gate_bs}; use --moe-expert-format auto/f16/f32/q8_0 for packed storage",
                        kind.gate_ty.name()
                    ));
                }
                if (ffe as u64) % down_bs != 0 {
                    return Err(format!(
                        "raw GPU MoE experts with {} down rows require n_ff_expert {ffe} divisible by block size {down_bs}; use --moe-expert-format auto/f16/f32/q8_0 for packed storage",
                        kind.down_ty.name()
                    ));
                }
                let row_bytes_embd = (e as u64 / gate_bs)
                    .checked_mul(gate_bb)
                    .ok_or_else(|| "MoE expert gate/up raw row size overflow".to_string())?;
                let row_bytes_ff = (ffe as u64 / down_bs)
                    .checked_mul(down_bb)
                    .ok_or_else(|| "MoE expert down raw row size overflow".to_string())?;
                (
                    words_from_bytes(row_bytes_embd, "gate/up input (n_embd)")?,
                    words_from_bytes(row_bytes_ff, "down input (n_ff_expert)")?,
                    Some(kind.gate_ty),
                    Some(kind.down_ty),
                )
            }
        };
        let words_u32 = |n: usize, per_row: u32, what: &str| -> Result<u32, String> {
            let n = u32::try_from(n)
                .map_err(|_| format!("MoE expert {what} row count exceeds 32-bit indexing"))?;
            n.checked_mul(per_row)
                .ok_or_else(|| format!("MoE expert {what} size overflow"))
        };
        let gate_words = words_u32(ffe, row_words_embd, "gate")?;
        let up_words = words_u32(ffe, row_words_embd, "up")?;
        let down_words = words_u32(e, row_words_ff, "down")?;
        let slot_words = gate_words
            .checked_add(up_words)
            .and_then(|x| x.checked_add(down_words))
            .ok_or_else(|| "MoE expert slot word size overflow".to_string())?;
        let slot_bytes = u64::from(slot_words) * 4;
        Ok(Self {
            storage,
            gate_ty,
            down_ty,
            row_words_embd,
            row_words_ff,
            gate_words,
            up_words,
            down_words,
            slot_words,
            slot_bytes,
        })
    }
}

/// Device buffer limits relevant to sizing the expert pool shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MoePoolLimits {
    pub max_buffer_size: u64,
    pub max_storage_binding_size: u64,
}

/// One GPU layer's contiguous expert block.
///
/// Complete layer-aligned plans (`layer_aligned`) have one block per GPU layer
/// and global slot index == key; layer-pinned partial plans have one block per
/// pinned prefix layer (`0..pinned_layers`) whose global slots are dedicated
/// static slots (not necessarily equal to the key).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MoeLayerBlock {
    pub shard: u32,
    /// First local slot in `shard` for this layer's `n_expert` keys.
    pub local_base: u32,
}

/// Planned expert-cache pool: sharded GPU buffers and their slot counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MoeCachePlan {
    pub layout: ExpertSlotLayout,
    pub shards: u32,
    /// Slots in each shard (length `shards`, sum `total_slots`); equal split
    /// puts `wanted % shards` extra slots on the first shards, a complete
    /// layer-aligned plan groups whole layers per shard, and a layer-pinned
    /// partial plan packs pinned whole layers first and fills the remaining
    /// capacity with dynamic slots. Every entry is at most
    /// `min(max_buffer_size, max_storage_buffer_binding_size) / slot_bytes`.
    pub shard_slots: Vec<u32>,
    pub total_slots: u32,
    /// Largest per-shard buffer size in bytes (max over `shard_slots`).
    pub shard_bytes: u64,
    /// Exact sum of all shard buffer sizes (`total_slots * slot_bytes`), which
    /// never exceeds the requested pool cache budget.
    pub total_bytes: u64,
    /// Persistent mapped upload-ring depth (`min(total_slots, 8)`); the ring is
    /// budgeted separately from the pool bytes in `total_bytes`.
    pub upload_ring_slots: u32,
    /// Byte size of the mapped upload ring (`upload_ring_slots * slot_bytes`).
    pub upload_ring_bytes: u64,
    /// Key space size: `gpu_layers * n_expert`.
    pub keys: u32,
    pub gpu_layers: u32,
    pub n_expert: u32,
    /// True when the full key space fits (`wanted == keys`) and layers are
    /// assigned contiguous expert blocks inside single shards so global slot
    /// index == key (`layer * n_expert + expert`). Device-routing fast path
    /// requires this layout (or a layer-pinned partial prefix); ineligible
    /// plans keep the equal-split layout with `layer_blocks` empty
    /// (bit-identical legacy behavior).
    pub layer_aligned: bool,
    /// Per-layer block mapping: length `gpu_layers` when `layer_aligned` or
    /// length `pinned_layers` for a layer-pinned partial plan; empty otherwise.
    pub layer_blocks: Vec<MoeLayerBlock>,
    /// Leading GPU layers (`0..pinned_layers`) with static dedicated expert
    /// blocks in the pool. Equal to `gpu_layers` for complete layer-aligned
    /// plans, `0 < pinned_layers < gpu_layers` for partial pinned plans, and
    /// `0` for legacy equal-split plans.
    pub pinned_layers: u32,
    /// Number of static pinned slots (`pinned_layers * n_expert`).
    pub pinned_slots: u32,
}

impl MoeCachePlan {
    /// Byte size of one shard buffer.
    pub(crate) fn shard_byte_size(&self, shard: u32) -> u64 {
        u64::from(self.shard_slots[shard as usize]) * self.layout.slot_bytes
    }

    /// Total MoE allocation: pool bytes plus the mapped upload ring.
    #[allow(dead_code)] // exercised by unit tests; accounting helper for callers
    pub(crate) fn reserved_bytes(&self) -> u64 {
        self.total_bytes.saturating_add(self.upload_ring_bytes)
    }

    /// Number of dynamic (evictable/LRU) slots: `total_slots - pinned_slots`.
    pub(crate) fn dynamic_slots(&self) -> u32 {
        self.total_slots.saturating_sub(self.pinned_slots)
    }

    /// True for a layer-pinned partial plan (`0 < pinned_layers < gpu_layers`).
    pub(crate) fn is_partial_pinned(&self) -> bool {
        self.pinned_layers > 0 && self.pinned_layers < self.gpu_layers
    }

    /// Global slot index of the first slot in `shard` (sum of preceding shard
    /// slot counts).
    pub(crate) fn shard_slot_base(&self, shard: u32) -> u32 {
        self.shard_slots
            .iter()
            .take(shard as usize)
            .fold(0u32, |acc, &n| acc.saturating_add(n))
    }

    /// `(shard, local)` location of the static slot for a pinned layer/expert.
    #[allow(dead_code)] // exercised by unit tests and kept as the block-mapping API
    pub(crate) fn pinned_slot(&self, layer: u32, expert: u32) -> MoeSlot {
        let block = self.layer_blocks[layer as usize];
        MoeSlot {
            shard: block.shard,
            local: block.local_base + expert,
        }
    }

    /// Global cache slot index of the static slot for a pinned layer/expert.
    /// Unlike a complete layer-aligned plan, this is not necessarily
    /// `layer * n_expert + expert`; always map through the layer block.
    pub(crate) fn pinned_global_slot(&self, layer: u32, expert: u32) -> u32 {
        let block = self.layer_blocks[layer as usize];
        self.shard_slot_base(block.shard) + block.local_base + expert
    }

    /// Wave cap for host-routed legacy layers: complete layer-aligned plans
    /// may use every slot, while any other plan must stay within the dynamic
    /// slot count so a legacy wave can never pin the whole dynamic region
    /// (which would leave no evictable slot for a later key in the wave).
    pub(crate) fn legacy_wave_cap(&self, wave_cap: usize) -> usize {
        let cap = if self.layer_aligned {
            self.total_slots
        } else {
            self.dynamic_slots()
        };
        wave_cap.min((cap as usize).max(1)).max(1)
    }

    /// Map a global cache slot index to `(shard, local)` using the exact
    /// per-shard slot counts.
    pub(crate) fn slot_location(&self, slot: u32) -> MoeSlot {
        let mut start = 0u32;
        for (shard, &count) in self.shard_slots.iter().enumerate() {
            let end = start + count;
            if slot < end {
                return MoeSlot {
                    shard: shard as u32,
                    local: slot - start,
                };
            }
            start = end;
        }
        debug_assert!(false, "slot {slot} outside planned cache pool");
        MoeSlot { shard: 0, local: 0 }
    }
}

/// Plan the sharded expert pool for a cache byte budget.
///
/// `wanted = min(cache_budget / slot_bytes, keys)` slots, capped so at most
/// [`MAX_MOE_SHARDS`] shards of `min(limits) / slot_bytes` slots are needed.
/// Shards are split exactly (`shard_slots[s] = floor(wanted / shards)` plus one
/// for the first `wanted % shards` shards), so `total_slots == wanted` and
/// `total_bytes == wanted * slot_bytes <= cache_budget_bytes`; there is no
/// rounding over-budget.
#[cfg(test)]
pub(crate) fn plan_expert_cache(
    cfg: &ModelConfig,
    fmt: GpuWeightFormat,
    gpu_layers: usize,
    cache_budget_bytes: u64,
    limits: MoePoolLimits,
) -> Result<MoeCachePlan, String> {
    plan_expert_cache_storage(
        cfg,
        ExpertStorageMode::Packed(fmt),
        gpu_layers,
        cache_budget_bytes,
        limits,
    )
}

/// Plan the sharded expert pool for an explicit packed/raw storage mode
/// (legacy equal-split/layer-aligned behavior; no partial layer pinning).
#[allow(dead_code)] // legacy planner entry point; exercised by unit tests
pub(crate) fn plan_expert_cache_storage(
    cfg: &ModelConfig,
    storage: ExpertStorageMode,
    gpu_layers: usize,
    cache_budget_bytes: u64,
    limits: MoePoolLimits,
) -> Result<MoeCachePlan, String> {
    plan_expert_cache_storage_pinned(cfg, storage, gpu_layers, cache_budget_bytes, limits, false)
}

/// Plan the sharded expert pool, optionally pinning a deterministic prefix of
/// GPU layers into static dedicated blocks (`allow_partial_pin`).
///
/// `wanted == keys` first tries the complete layer-aligned path (on success
/// `pinned_layers == gpu_layers`, `pinned_slots == keys`). When layer alignment
/// is not possible (e.g. more than `MAX_MOE_SHARDS` aligned shards would be
/// needed) and `allow_partial_pin` is set with `cap_per_shard >= n_expert`, the
/// complete pool falls through to prefix pinning: layers `0..P-1` get
/// whole-layer blocks spread evenly across the first `pinned_shards` shards and
/// the remaining `D = wanted - P*n_expert >= 1` slots are filled sequentially
/// into the remaining per-shard capacity. Pinning recomputes the shard count
/// and layout (`shards`/`shard_slots`/`shard_bytes` can change as whole layers
/// move into contiguous blocks); `total_bytes` and upload-ring fields stay
/// unchanged because the total number of pool slots (`wanted`) is unchanged.
pub(crate) fn plan_expert_cache_storage_pinned(
    cfg: &ModelConfig,
    storage: ExpertStorageMode,
    gpu_layers: usize,
    cache_budget_bytes: u64,
    limits: MoePoolLimits,
    allow_partial_pin: bool,
) -> Result<MoeCachePlan, String> {
    let layout = ExpertSlotLayout::from_storage(cfg, storage)?;
    if cfg.n_expert == 0 {
        return Err("MoE expert cache requires n_expert > 0".to_string());
    }
    if gpu_layers == 0 || gpu_layers > cfg.n_layer {
        return Err(format!(
            "invalid MoE GPU layer count {gpu_layers}: model has {} layers",
            cfg.n_layer
        ));
    }
    let keys_u64 = (gpu_layers as u64)
        .checked_mul(cfg.n_expert as u64)
        .ok_or_else(|| "MoE expert key space overflow".to_string())?;
    if keys_u64 == 0 || keys_u64 >= u64::from(NONE) {
        return Err(format!(
            "MoE expert key space {keys_u64} exceeds 32-bit cache indexing"
        ));
    }
    let slot_bytes = layout.slot_bytes;
    let max_pool = limits.max_buffer_size.min(limits.max_storage_binding_size);
    let cap_per_shard = max_pool / slot_bytes;
    if cap_per_shard == 0 {
        return Err(format!(
            "MoE expert slot needs {} bytes ({} words), above the GPU storage-buffer limit ({} bytes); use --moe-expert-format auto/f16/f32/q8_0, --gpu-weights f16/f32, or a smaller expert model",
            slot_bytes, layout.slot_words, max_pool
        ));
    }
    if cache_budget_bytes < slot_bytes {
        return Err(format!(
            "MoE expert cache budget {} bytes is smaller than one expert slot ({} bytes); raise --moe-expert-cache-mib / --vram-budget-mib or use --device cpu",
            cache_budget_bytes, slot_bytes
        ));
    }
    let wanted = (cache_budget_bytes / slot_bytes)
        .min(keys_u64)
        .min(cap_per_shard.saturating_mul(u64::from(MAX_MOE_SHARDS)));
    if wanted == 0 {
        return Err(format!(
            "MoE expert cache budget {cache_budget_bytes} bytes fits no expert slot ({slot_bytes} bytes per slot)"
        ));
    }
    let shards = wanted.div_ceil(cap_per_shard).max(1);
    if shards > u64::from(MAX_MOE_SHARDS) {
        return Err(format!(
            "MoE expert cache needs {shards} shards, above the {MAX_MOE_SHARDS}-shard limit"
        ));
    }
    let base = wanted / shards;
    let remainder = wanted % shards;
    if base == 0 {
        return Err(format!(
            "MoE expert cache wanted {wanted} slots across {shards} shards leaves an empty shard"
        ));
    }
    let mut shard_slots: Vec<u32> = Vec::with_capacity(shards as usize);
    for shard in 0..shards {
        let slots = base + u64::from(shard < remainder);
        if slots > cap_per_shard {
            return Err(format!(
                "MoE expert cache shard of {slots} slots exceeds GPU buffer capacity {cap_per_shard}"
            ));
        }
        shard_slots.push(
            u32::try_from(slots)
                .map_err(|_| "MoE expert cache shard slot count overflow".to_string())?,
        );
    }
    // Layer-aligned complete cache: when the entire key space fits, try
    // grouping whole layers into shards so every layer's n_expert keys occupy a
    // contiguous block in one shard and global slot index == key
    // (layer * n_expert + expert). Ineligible layouts keep the equal split
    // above with layer_aligned=false (legacy behavior bit-identical).
    let mut layer_aligned = false;
    let mut layer_blocks: Vec<MoeLayerBlock> = Vec::new();
    let mut pinned_layers = 0u32;
    let mut pinned_slots = 0u32;
    if wanted == keys_u64 {
        let e = cfg.n_expert as u64;
        let l = gpu_layers as u64;
        if e > 0 && cap_per_shard >= e {
            let max_layers_per_shard = cap_per_shard / e;
            let aligned_shards = l.div_ceil(max_layers_per_shard.max(1));
            if aligned_shards >= 1
                && aligned_shards <= u64::from(MAX_MOE_SHARDS)
                && aligned_shards <= l
            {
                let base_layers = l / aligned_shards;
                let rem_layers = l % aligned_shards;
                if base_layers >= 1
                    && base_layers + u64::from(rem_layers > 0) <= max_layers_per_shard
                {
                    let mut candidate_slots: Vec<u32> = Vec::with_capacity(aligned_shards as usize);
                    let mut blocks: Vec<MoeLayerBlock> = Vec::with_capacity(gpu_layers);
                    let mut ok = true;
                    for s in 0..aligned_shards {
                        let layers_in_shard = base_layers + u64::from(s < rem_layers);
                        let slots = layers_in_shard.saturating_mul(e);
                        if slots > cap_per_shard {
                            ok = false;
                            break;
                        }
                        let Ok(slots_u32) = u32::try_from(slots) else {
                            ok = false;
                            break;
                        };
                        for local_layer in 0..layers_in_shard {
                            let Ok(local_base) = u32::try_from(local_layer.saturating_mul(e))
                            else {
                                ok = false;
                                break;
                            };
                            let Ok(shard_u32) = u32::try_from(s) else {
                                ok = false;
                                break;
                            };
                            blocks.push(MoeLayerBlock {
                                shard: shard_u32,
                                local_base,
                            });
                        }
                        if !ok {
                            break;
                        }
                        candidate_slots.push(slots_u32);
                    }
                    if ok && blocks.len() == gpu_layers {
                        shard_slots = candidate_slots;
                        layer_blocks = blocks;
                        layer_aligned = true;
                    }
                }
            }
        }
    }
    if layer_aligned {
        pinned_layers = u32::try_from(gpu_layers)
            .map_err(|_| "MoE pinned layer count exceeds 32-bit indexing".to_string())?;
        pinned_slots = u32::try_from(keys_u64)
            .map_err(|_| "MoE pinned slot count exceeds 32-bit indexing".to_string())?;
    } else if allow_partial_pin {
        // Layer-pinned partial fast path: pin the deterministic prefix of GPU
        // layers 0..P-1 as whole-layer static blocks. `P = min((wanted - 1) /
        // e, gpu_layers - 1, MAX_MOE_SHARDS * floor(cap_per_shard / e))` keeps
        // at least one dynamic slot (`D = wanted - P*e >= 1`), never pins all
        // GPU layers, and never exceeds the shard limit. A complete keyspace
        // that failed layer alignment (for example > MAX_MOE_SHARDS aligned
        // shards) also reaches this branch when the cap allows whole layers;
        // `wanted == keys` then gives `(wanted - 1) / e == gpu_layers - 1`, so
        // `D >= e >= 1` and the same invariants hold.
        let e = cfg.n_expert as u64;
        if e > 0 && cap_per_shard >= e {
            let max_layers_per_shard = cap_per_shard / e;
            let max_pinned_layers = u64::from(MAX_MOE_SHARDS).saturating_mul(max_layers_per_shard);
            let p_layers = ((wanted - 1) / e)
                .min((gpu_layers - 1) as u64)
                .min(max_pinned_layers);
            if p_layers >= 1 {
                let pinned_shards = p_layers.div_ceil(max_layers_per_shard);
                let target_shards = shards.max(pinned_shards);
                let base_layers = p_layers / pinned_shards;
                let rem_layers = p_layers % pinned_shards;
                let pinned_slots_u64 = p_layers
                    .checked_mul(e)
                    .ok_or_else(|| "MoE pinned slot count overflow".to_string())?;
                if target_shards <= u64::from(MAX_MOE_SHARDS)
                    && base_layers >= 1
                    && base_layers + u64::from(rem_layers > 0) <= max_layers_per_shard
                {
                    let mut candidate_slots: Vec<u32> = vec![
                        0u32;
                        usize::try_from(target_shards)
                            .map_err(|_| {
                                "MoE expert cache shard count overflow".to_string()
                            })?
                    ];
                    let mut blocks: Vec<MoeLayerBlock> =
                        Vec::with_capacity(usize::try_from(p_layers).map_err(|_| {
                            "MoE pinned layer count exceeds 32-bit indexing".to_string()
                        })?);
                    let mut ok = true;
                    for s in 0..pinned_shards {
                        let layers_in_shard = base_layers + u64::from(s < rem_layers);
                        let slots = layers_in_shard.saturating_mul(e);
                        if slots > cap_per_shard {
                            ok = false;
                            break;
                        }
                        let Ok(shard_u32) = u32::try_from(s) else {
                            ok = false;
                            break;
                        };
                        for local_layer in 0..layers_in_shard {
                            let Ok(local_base) = u32::try_from(local_layer.saturating_mul(e))
                            else {
                                ok = false;
                                break;
                            };
                            blocks.push(MoeLayerBlock {
                                shard: shard_u32,
                                local_base,
                            });
                        }
                        if !ok {
                            break;
                        }
                        let Ok(slots_u32) = u32::try_from(slots) else {
                            ok = false;
                            break;
                        };
                        candidate_slots[s as usize] = slots_u32;
                    }
                    if ok {
                        // Fill the dynamic remainder sequentially into each
                        // shard's leftover capacity.
                        let mut dynamic_rem = wanted - pinned_slots_u64;
                        for slots in candidate_slots.iter_mut() {
                            let used = u64::from(*slots);
                            let take = dynamic_rem.min(cap_per_shard - used);
                            match u32::try_from(used + take) {
                                Ok(v) => *slots = v,
                                Err(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                            dynamic_rem -= take;
                        }
                        if ok
                            && dynamic_rem == 0
                            && candidate_slots.iter().all(|&s| s >= 1)
                            && blocks.len() as u64 == p_layers
                        {
                            shard_slots = candidate_slots;
                            layer_blocks = blocks;
                            pinned_layers = u32::try_from(p_layers).map_err(|_| {
                                "MoE pinned layer count exceeds 32-bit indexing".to_string()
                            })?;
                            pinned_slots = u32::try_from(pinned_slots_u64).map_err(|_| {
                                "MoE pinned slot count exceeds 32-bit indexing".to_string()
                            })?;
                            layer_aligned = false;
                        }
                    }
                }
            }
        }
    }
    let total_slots_u64: u64 = shard_slots.iter().map(|&s| u64::from(s)).sum();
    debug_assert_eq!(total_slots_u64, wanted);
    let final_shards = shard_slots.len() as u64;
    let max_shard_slots = shard_slots.iter().map(|&s| u64::from(s)).max().unwrap_or(0);
    if max_shard_slots == 0 || max_shard_slots > cap_per_shard {
        return Err(format!(
            "MoE expert cache shard exceeds GPU buffer capacity {cap_per_shard}"
        ));
    }
    let total_slots = u32::try_from(total_slots_u64)
        .map_err(|_| "MoE expert cache total slot count exceeds 32-bit indexing".to_string())?;
    let shard_bytes = max_shard_slots
        .checked_mul(slot_bytes)
        .ok_or_else(|| "MoE expert cache shard byte size overflow".to_string())?;
    if shard_bytes > max_pool {
        return Err(format!(
            "MoE expert cache shard needs {shard_bytes} bytes, above the GPU storage-buffer limit {max_pool}"
        ));
    }
    let total_bytes = total_slots_u64
        .checked_mul(slot_bytes)
        .ok_or_else(|| "MoE expert cache total byte size overflow".to_string())?;
    let upload_ring_slots = upload_ring_slots_for(total_slots);
    let upload_ring_bytes = u64::from(upload_ring_slots)
        .checked_mul(slot_bytes)
        .ok_or_else(|| "MoE upload ring byte size overflow".to_string())?;
    let shards_u32 = u32::try_from(final_shards)
        .map_err(|_| "MoE expert cache shard count overflow".to_string())?;
    Ok(MoeCachePlan {
        layout,
        shards: shards_u32,
        shard_slots,
        total_slots,
        shard_bytes,
        total_bytes,
        upload_ring_slots,
        upload_ring_bytes,
        keys: keys_u64 as u32,
        gpu_layers: gpu_layers as u32,
        n_expert: cfg.n_expert as u32,
        layer_aligned,
        layer_blocks,
        pinned_layers,
        pinned_slots,
    })
}

/// Cache statistics exposed to the engine and `/props`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeCacheStats {
    pub slots: u32,
    pub shards: u32,
    pub keys: u32,
    pub resident: u32,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub uploads: u64,
    pub uploaded_bytes: u64,
    pub waves: u64,
    /// Resident expert storage summary: `"packed"` or `"raw"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage: Option<String>,
    /// Storage format details: packed GPU format (`f16`/`f32`/`q8_0`) or raw
    /// gate/down type pair (`Q4_K/Q6_K`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_format: Option<String>,
    /// Raw gate/up GGML type (raw storage only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_type: Option<String>,
    /// Raw down GGML type (raw storage only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub down_type: Option<String>,
    /// Bytes per resident expert slot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_bytes: Option<u64>,
    /// Leading GPU layers with static dedicated expert blocks (complete
    /// layer-aligned plans: all GPU layers; partial pinned plans: pinned
    /// prefix length; legacy equal-split plans: 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_layers: Option<u32>,
    /// Number of static pinned expert slots (`pinned_layers * n_expert`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_slots: Option<u32>,
    /// Actually allocated mapped upload-ring depth at runtime (`min(total_slots, 8)` when
    /// created; `Some(0)` when `LOKI_MOE_UPLOAD_RING` disabled it or allocation failed). The
    /// planned/budgeted reserve is carried separately by `MoeCachePlan::upload_ring_slots`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upload_ring_slots: Option<u32>,
    /// Actually allocated mapped upload-ring bytes (`upload_ring_slots * slot_bytes`; `Some(0)`
    /// when no ring exists). Budgeted reserve lives on `MoeCachePlan::upload_ring_bytes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upload_ring_bytes: Option<u64>,
    /// Set when a pack/upload failure poisoned the cache (fail-stop).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poisoned: Option<String>,
}

/// Slot location inside the sharded expert pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MoeSlot {
    pub shard: u32,
    pub local: u32,
}

/// An expert key that missed the cache and must be packed + uploaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MoeMiss {
    pub key: u32,
    pub shard: u32,
    pub local: u32,
}

/// LRU expert cache with per-wave pinning and optional static pinned layers.
///
/// Slots are numbered `0..total_slots` and mapped to a shard/local address by
/// [`MoeCachePlan::slot_location`] (shards hold exact, possibly unequal slot
/// counts). Static pinned slots (from `plan.layer_blocks`) are dedicated to
/// pinned keys via the block mapping and are never in the free list or LRU
/// list; only the remaining dynamic slots participate in LRU eviction. Within
/// one [`Self::acquire_wave`] call, every acquired slot (hit or miss) is
/// pinned so later misses in the same wave cannot evict experts already
/// reserved for that wave. A new wave starts with a fresh generation, so pins
/// never leak across waves.
pub(crate) struct ExpertCache {
    plan: MoeCachePlan,
    /// `key -> slot` or [`NONE`].
    key_slot: Vec<u32>,
    /// `slot -> key` or [`NONE`].
    slot_key: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    tail: u32,
    /// Dynamic (non-static) free slots in pop order.
    free_slots: Vec<u32>,
    slot_pin: Vec<u32>,
    /// Per-global-slot static (pinned layer) flag; static slots are never in
    /// `free_slots` or the LRU list and are never evicted.
    slot_static: Vec<bool>,
    /// Resident key count per pinned layer (`len == pinned_layers`).
    pinned_layer_resident: Vec<u32>,
    wave_gen: u32,
    resident: u32,
    hits: u64,
    misses: u64,
    evictions: u64,
    uploads: u64,
    uploaded_bytes: u64,
    waves: u64,
}

impl ExpertCache {
    pub(crate) fn new(plan: MoeCachePlan) -> Self {
        let keys = plan.keys as usize;
        let slots = plan.total_slots as usize;
        let total_slots = plan.total_slots;
        debug_assert!(keys > 0 && slots > 0);
        let mut slot_static = vec![false; slots];
        for layer in 0..plan.pinned_layers {
            for expert in 0..plan.n_expert {
                let slot = plan.pinned_global_slot(layer, expert) as usize;
                if slot < slots {
                    slot_static[slot] = true;
                }
            }
        }
        let free_slots: Vec<u32> = (0..total_slots)
            .rev()
            .filter(|&s| !slot_static[s as usize])
            .collect();
        let pinned_layers = plan.pinned_layers as usize;
        Self {
            plan,
            key_slot: vec![NONE; keys],
            slot_key: vec![NONE; slots],
            prev: vec![NONE; slots],
            next: vec![NONE; slots],
            head: NONE,
            tail: NONE,
            free_slots,
            slot_pin: vec![0; slots],
            slot_static,
            pinned_layer_resident: vec![0; pinned_layers],
            wave_gen: 0,
            resident: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            uploads: 0,
            uploaded_bytes: 0,
            waves: 0,
        }
    }

    fn detach(&mut self, slot: usize) {
        let s = slot as u32;
        let p = self.prev[slot];
        let n = self.next[slot];
        if p != NONE {
            self.next[p as usize] = n;
        } else if self.head == s {
            self.head = n;
        }
        if n != NONE {
            self.prev[n as usize] = p;
        } else if self.tail == s {
            self.tail = p;
        }
        self.prev[slot] = NONE;
        self.next[slot] = NONE;
    }

    fn push_front(&mut self, slot: usize) {
        let s = slot as u32;
        let h = self.head;
        self.prev[slot] = NONE;
        self.next[slot] = h;
        if h != NONE {
            self.prev[h as usize] = s;
        } else {
            self.tail = s;
        }
        self.head = s;
    }

    fn touch(&mut self, slot: usize) {
        if self.head == slot as u32 {
            return;
        }
        self.detach(slot);
        self.push_front(slot);
    }

    /// Pick the least-recently-used slot that is not pinned for `gen`.
    fn pick_victim(&self, gen: u32) -> Result<usize, String> {
        let mut cur = self.tail;
        while cur != NONE {
            let s = cur as usize;
            if self.slot_pin[s] != gen {
                return Ok(s);
            }
            cur = self.prev[s];
        }
        Err(format!(
            "MoE expert cache has no evictable slot: all {} slots are pinned in this wave",
            self.plan.total_slots
        ))
    }

    fn insert_new(&mut self, key: u32, gen: u32) -> Result<usize, String> {
        let layer = key / self.plan.n_expert;
        if layer < self.plan.pinned_layers {
            // Dedicated static slot from the pinned layer's block mapping.
            // Static slots are never linked into the LRU list and never
            // evicted; mapping goes through the block (slot need not == key).
            let expert = key % self.plan.n_expert;
            let slot = self.plan.pinned_global_slot(layer, expert) as usize;
            if slot >= self.slot_key.len() || !self.slot_static[slot] || self.slot_key[slot] != NONE
            {
                return Err(format!(
                    "pinned MoE cache slot {slot} for key {key} (layer {layer} expert {expert}) is invalid or already occupied"
                ));
            }
            self.key_slot[key as usize] = slot as u32;
            self.slot_key[slot] = key;
            self.resident += 1;
            self.pinned_layer_resident[layer as usize] += 1;
            self.slot_pin[slot] = gen;
            return Ok(slot);
        }
        let slot = if self.plan.layer_aligned {
            // Dedicated slot: global slot index == key. Complete-cache fast
            // path never evicts; all keys have distinct slots 0..keys.
            let slot = key as usize;
            if slot >= self.slot_key.len() || self.slot_key[slot] != NONE {
                return Err(format!(
                    "layer-aligned MoE cache slot {slot} for key {key} is invalid or already occupied"
                ));
            }
            self.resident += 1;
            slot
        } else if let Some(free) = self.free_slots.pop() {
            self.resident += 1;
            free as usize
        } else {
            let victim = self.pick_victim(gen)?;
            let old_key = self.slot_key[victim];
            if old_key != NONE {
                self.key_slot[old_key as usize] = NONE;
            }
            self.slot_key[victim] = NONE;
            self.detach(victim);
            self.evictions += 1;
            victim
        };
        self.key_slot[key as usize] = slot as u32;
        self.slot_key[slot] = key;
        self.push_front(slot);
        self.slot_pin[slot] = gen;
        Ok(slot)
    }

    /// True when every key in the key space is resident (complete cache ready
    /// for the device-routed fast path once the plan is layer-aligned).
    pub(crate) fn is_complete(&self) -> bool {
        self.resident == self.plan.keys
    }

    /// Acquire all `keys` for one wave, returning their slots (aligned with
    /// `keys`) and the misses that must be packed and uploaded before the
    /// wave's compute is encoded.
    ///
    /// `keys` must be distinct and no longer than the available capacity
    /// (`total_slots` for a complete layer-aligned plan, otherwise the dynamic
    /// slot count; partial pinned plans keep static slots out of legacy
    /// waves). Hits are touched as MRU unless the slot is static; every
    /// acquired slot is pinned for this wave.
    pub(crate) fn acquire_wave(
        &mut self,
        keys: &[u32],
    ) -> Result<(Vec<MoeSlot>, Vec<MoeMiss>), String> {
        let capacity = if self.plan.layer_aligned {
            self.plan.total_slots
        } else {
            self.plan.dynamic_slots()
        } as usize;
        if keys.len() > capacity {
            let err = if self.plan.pinned_layers == 0 {
                format!(
                    "MoE expert wave of {} keys exceeds cache capacity {capacity} slots",
                    keys.len()
                )
            } else {
                format!(
                    "MoE expert wave of {} keys exceeds dynamic cache capacity {capacity} slots ({} total, {} pinned)",
                    keys.len(),
                    self.plan.total_slots,
                    self.plan.pinned_slots
                )
            };
            return Err(err);
        }
        for (i, &key) in keys.iter().enumerate() {
            if key as usize >= self.key_slot.len() {
                return Err(format!(
                    "MoE expert key {key} out of range (key space {})",
                    self.key_slot.len()
                ));
            }
            if keys[..i].contains(&key) {
                return Err(format!("duplicate MoE expert key {key} in one wave"));
            }
        }
        if self.wave_gen == u32::MAX {
            self.slot_pin.fill(0);
            self.wave_gen = 0;
        }
        self.wave_gen += 1;
        let gen = self.wave_gen;
        self.waves += 1;
        let mut slots = Vec::with_capacity(keys.len());
        let mut misses = Vec::new();
        for &key in keys {
            let slot = if self.key_slot[key as usize] != NONE {
                let s = self.key_slot[key as usize] as usize;
                self.hits += 1;
                if !self.slot_static[s] {
                    self.touch(s);
                }
                self.slot_pin[s] = gen;
                s
            } else {
                let s = self.insert_new(key, gen)?;
                self.misses += 1;
                let location = self.plan.slot_location(s as u32);
                misses.push(MoeMiss {
                    key,
                    shard: location.shard,
                    local: location.local,
                });
                s
            };
            slots.push(self.plan.slot_location(slot as u32));
        }
        Ok((slots, misses))
    }

    /// Eagerly insert every expert of the pinned prefix layers into its
    /// dedicated static slot, returning the misses in layer/expert order for
    /// the caller to pack and upload. No-op for non-partial plans. Does not
    /// count a wave (`waves` stays 0); calling it twice errors on the already
    /// occupied static slots.
    pub(crate) fn preload_pinned(&mut self) -> Result<Vec<MoeMiss>, String> {
        if !self.plan.is_partial_pinned() {
            return Ok(Vec::new());
        }
        let n_expert = self.plan.n_expert;
        let mut misses = Vec::with_capacity(self.plan.pinned_slots as usize);
        for layer in 0..self.plan.pinned_layers {
            for expert in 0..n_expert {
                let key = layer * n_expert + expert;
                let slot = self.insert_new(key, 0)?;
                self.misses += 1;
                let location = self.plan.slot_location(slot as u32);
                misses.push(MoeMiss {
                    key,
                    shard: location.shard,
                    local: location.local,
                });
            }
        }
        Ok(misses)
    }

    /// Record one successful `write_buffer` upload of an expert slot.
    pub(crate) fn note_upload(&mut self, bytes: u64) {
        self.uploads += 1;
        self.uploaded_bytes = self.uploaded_bytes.saturating_add(bytes);
    }

    pub(crate) fn stats(&self) -> MoeCacheStats {
        let (storage, expert_format, gate_type, down_type) = match self.plan.layout.storage {
            ExpertStorageMode::Packed(fmt) => (
                Some("packed".to_string()),
                Some(fmt.to_string()),
                None,
                None,
            ),
            ExpertStorageMode::Raw(kind) => (
                Some("raw".to_string()),
                Some(kind.label()),
                Some(kind.gate_ty.name().to_string()),
                Some(kind.down_ty.name().to_string()),
            ),
        };
        MoeCacheStats {
            slots: self.plan.total_slots,
            shards: self.plan.shards,
            keys: self.plan.keys,
            resident: self.resident,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            uploads: self.uploads,
            uploaded_bytes: self.uploaded_bytes,
            waves: self.waves,
            storage,
            expert_format,
            gate_type,
            down_type,
            slot_bytes: Some(self.plan.layout.slot_bytes),
            pinned_layers: Some(self.plan.pinned_layers),
            pinned_slots: Some(self.plan.pinned_slots),
            // The cache itself owns no upload ring; `GpuMoe::stats` fills actual
            // allocated ring slots/bytes from `MoeCacheState.upload_ring`.
            upload_ring_slots: None,
            upload_ring_bytes: None,
            poisoned: None,
        }
    }

    /// True when `key` is currently resident in the GPU expert cache
    /// (read-only probe used to prefetch only genuine GPU misses from the
    /// host/disk tier).
    pub(crate) fn contains_resident_key(&self, key: u32) -> bool {
        self.key_slot.get(key as usize).is_some_and(|&s| s != NONE)
    }

    #[cfg(test)]
    pub(crate) fn is_resident(&self, key: u32) -> bool {
        self.contains_resident_key(key)
    }

    #[cfg(test)]
    pub(crate) fn slot_of_key(&self, key: u32) -> Option<u32> {
        self.key_slot
            .get(key as usize)
            .copied()
            .filter(|&s| s != NONE)
    }
}

/// Pack one f32 row into dense-layout f16 words (two f16 per u32, low half first).
pub(crate) fn pack_f16_row(row: &[f32], out: &mut [u32]) {
    debug_assert_eq!(row.len(), out.len() * 2);
    for (pair, word) in row.chunks_exact(2).zip(out.iter_mut()) {
        let lo = f16::from_f32(pair[0]).to_bits() as u32;
        let hi = f16::from_f32(pair[1]).to_bits() as u32;
        *word = lo | (hi << 16);
    }
}

/// Pack one f32 row into dense-layout f32 words (bit patterns).
pub(crate) fn pack_f32_row(row: &[f32], out: &mut [u32]) {
    debug_assert_eq!(row.len(), out.len());
    for (v, word) in row.iter().zip(out.iter_mut()) {
        *word = v.to_bits();
    }
}

/// Pack one f32 row into the dense Q8_0 GPU layout.
///
/// Each 32-value block becomes 9 u32 words (36 bytes = 9 bits/value): words
/// `0..8` hold the 32 signed bytes (`q_i8 = round(x / scale).clamp(-127, 127)`)
/// little-endian, and word 8 holds `bitcast<f32>(scale * 127.0)` where
/// `scale = amax / 127.0`. Zero/NaN blocks are encoded as all-zero words.
/// This is the single row-packing implementation shared by the dense weight
/// uploader (`gpu.rs::quantize_q8_0`) and the expert cache packer.
pub(crate) fn pack_q8_0_row(row: &[f32], out: &mut [u32]) -> Result<(), String> {
    if row.is_empty() || row.len() % 32 != 0 {
        return Err(format!(
            "GPU q8_0 weights require matrix widths divisible by 32, got {} columns",
            row.len()
        ));
    }
    let blocks = row.len() / 32;
    if out.len() != blocks * 9 {
        return Err(format!(
            "GPU q8_0 row of {} values needs {} words, got {}",
            row.len(),
            blocks * 9,
            out.len()
        ));
    }
    for (block, out_block) in row.chunks_exact(32).zip(out.chunks_exact_mut(9)) {
        let mut amax = 0f32;
        for &v in block {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            out_block.fill(0);
            continue;
        }
        let scale = amax / 127.0;
        let inv_scale = 1.0 / scale;
        let stored_scale = scale * 127.0;
        for w in 0..8 {
            let mut word = 0u32;
            for j in 0..4 {
                let q = (block[w * 4 + j] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                word |= (q as u8 as u32) << (j * 8);
            }
            out_block[w] = word;
        }
        out_block[8] = stored_scale.to_bits();
    }
    Ok(())
}

/// Pack a row of `row.len()` f32 values into `fmt` GPU weight words.
pub(crate) fn pack_row(row: &[f32], fmt: GpuWeightFormat, out: &mut [u32]) -> Result<(), String> {
    match fmt {
        GpuWeightFormat::Auto | GpuWeightFormat::F16 => {
            if row.len() % 2 != 0 || out.len() != row.len() / 2 {
                return Err(format!(
                    "GPU f16 row pack mismatch: {} values into {} words",
                    row.len(),
                    out.len()
                ));
            }
            pack_f16_row(row, out);
            Ok(())
        }
        GpuWeightFormat::F32 => {
            if out.len() != row.len() {
                return Err(format!(
                    "GPU f32 row pack mismatch: {} values into {} words",
                    row.len(),
                    out.len()
                ));
            }
            pack_f32_row(row, out);
            Ok(())
        }
        GpuWeightFormat::Q8_0 => pack_q8_0_row(row, out),
    }
}

/// Raw source bytes for one layer's three expert tensors in the GGUF mmap.
#[derive(Clone, Copy)]
pub(crate) struct ExpertTensors<'a> {
    pub gate: (&'a TensorInfo, &'a [u8]),
    pub up: (&'a TensorInfo, &'a [u8]),
    pub down: (&'a TensorInfo, &'a [u8]),
}

/// Resolve one model layer's expert tensors (`ffn_{gate,up,down}_exps.weight`).
pub(crate) fn expert_tensors<'a>(
    gguf: &'a GgufFile,
    layer: usize,
) -> Result<ExpertTensors<'a>, EngineError> {
    let fetch = |suffix: &str| -> Result<(&'a TensorInfo, &'a [u8]), EngineError> {
        let name = format!("blk.{layer}.{suffix}.weight");
        let info = gguf
            .tensor(&name)
            .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
        let bytes = gguf.tensor_bytes_of(info)?;
        Ok((info, bytes))
    };
    Ok(ExpertTensors {
        gate: fetch("ffn_gate_exps")?,
        up: fetch("ffn_up_exps")?,
        down: fetch("ffn_down_exps")?,
    })
}

/// Validates one raw GGML expert tensor's shape, type, row alignment and byte
/// length, and copies whole raw rows with optional per-row word padding.
struct RawTensorReader<'a> {
    name: String,
    bytes: &'a [u8],
    row_bytes: usize,
    rows_per_expert: usize,
}

impl<'a> RawTensorReader<'a> {
    fn new(
        name: &str,
        info: &TensorInfo,
        bytes: &'a [u8],
        expected_ty: RawQuantType,
        cols: usize,
        rows_per_expert: usize,
        n_expert: usize,
    ) -> Result<Self, EngineError> {
        let dims_string = |dims: &[u64]| {
            dims.iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("x")
        };
        let expected_dims = [cols as u64, rows_per_expert as u64, n_expert as u64];
        if info.dims.as_slice() != expected_dims {
            return Err(EngineError::Inference(format!(
                "raw MoE tensor '{name}' has shape [{}], expected [{}]",
                dims_string(&info.dims),
                dims_string(&expected_dims)
            )));
        }
        if info.ty != expected_ty.ggml() {
            return Err(EngineError::Inference(format!(
                "raw MoE tensor '{name}' has GGML type {:?}, expected {} ({})",
                info.ty,
                expected_ty.name(),
                expected_ty.ggml().name()
            )));
        }
        let bs = expected_ty.block_size();
        let bb = expected_ty.block_bytes();
        if cols % bs != 0 {
            return Err(EngineError::Inference(format!(
                "raw MoE tensor '{name}' row width {cols} is not a multiple of {} block size {bs}",
                expected_ty.name()
            )));
        }
        let row_bytes = (cols / bs).checked_mul(bb).ok_or_else(|| {
            EngineError::Inference(format!("raw MoE tensor '{name}' row size overflow"))
        })?;
        let rows = rows_per_expert.checked_mul(n_expert).ok_or_else(|| {
            EngineError::Inference(format!("raw MoE tensor '{name}' row count overflow"))
        })?;
        let expected = row_bytes.checked_mul(rows).ok_or_else(|| {
            EngineError::Inference(format!("raw MoE tensor '{name}' byte size overflow"))
        })?;
        if bytes.len() != expected || info.byte_len != expected as u64 {
            return Err(EngineError::Inference(format!(
                "raw MoE tensor '{name}' has {} bytes (info byte_len {}), expected {expected} ({rows} rows x {row_bytes} bytes)",
                bytes.len(),
                info.byte_len
            )));
        }
        Ok(Self {
            name: name.to_string(),
            bytes,
            row_bytes,
            rows_per_expert,
        })
    }

    fn copy_expert_rows(
        &self,
        expert: usize,
        row_stride_bytes: usize,
        dst: &mut [u8],
        dst_base: usize,
    ) -> Result<(), EngineError> {
        let rows = self.rows_per_expert;
        if row_stride_bytes < self.row_bytes {
            return Err(EngineError::Inference(format!(
                "raw MoE tensor '{}' row stride {row_stride_bytes} is smaller than raw row bytes {}",
                self.name, self.row_bytes
            )));
        }
        if row_stride_bytes == self.row_bytes {
            let src_start = expert
                .checked_mul(rows)
                .and_then(|r| r.checked_mul(self.row_bytes))
                .ok_or_else(|| {
                    EngineError::Inference(format!(
                        "raw MoE tensor '{}' expert offset overflow",
                        self.name
                    ))
                })?;
            let bytes = rows.checked_mul(self.row_bytes).ok_or_else(|| {
                EngineError::Inference(format!("raw MoE tensor '{}' size overflow", self.name))
            })?;
            let src_end = src_start.checked_add(bytes).ok_or_else(|| {
                EngineError::Inference(format!(
                    "raw MoE tensor '{}' expert range overflow",
                    self.name
                ))
            })?;
            let dst_end = dst_base.checked_add(bytes).ok_or_else(|| {
                EngineError::Inference(format!(
                    "raw MoE expert slot range overflow for '{}'",
                    self.name
                ))
            })?;
            if src_end > self.bytes.len() || dst_end > dst.len() {
                return Err(EngineError::Inference(format!(
                    "raw MoE tensor '{}' expert {expert} out of range",
                    self.name
                )));
            }
            dst[dst_base..dst_end].copy_from_slice(&self.bytes[src_start..src_end]);
            return Ok(());
        }
        for r in 0..rows {
            let src_row = expert
                .checked_mul(rows)
                .and_then(|base| base.checked_add(r))
                .ok_or_else(|| {
                    EngineError::Inference(format!(
                        "raw MoE tensor '{}' row index overflow",
                        self.name
                    ))
                })?;
            let src_start = src_row.checked_mul(self.row_bytes).ok_or_else(|| {
                EngineError::Inference(format!(
                    "raw MoE tensor '{}' row offset overflow",
                    self.name
                ))
            })?;
            let src_end = src_start.checked_add(self.row_bytes).ok_or_else(|| {
                EngineError::Inference(format!("raw MoE tensor '{}' row end overflow", self.name))
            })?;
            let dst_start = dst_base
                .checked_add(r.checked_mul(row_stride_bytes).ok_or_else(|| {
                    EngineError::Inference(format!(
                        "raw MoE expert slot offset overflow for '{}'",
                        self.name
                    ))
                })?)
                .ok_or_else(|| {
                    EngineError::Inference(format!(
                        "raw MoE expert slot offset overflow for '{}'",
                        self.name
                    ))
                })?;
            let dst_end = dst_start.checked_add(self.row_bytes).ok_or_else(|| {
                EngineError::Inference(format!(
                    "raw MoE expert slot row end overflow for '{}'",
                    self.name
                ))
            })?;
            if src_end > self.bytes.len() || dst_end > dst.len() {
                return Err(EngineError::Inference(format!(
                    "raw MoE tensor '{}' row {src_row} out of range",
                    self.name
                )));
            }
            dst[dst_start..dst_end].copy_from_slice(&self.bytes[src_start..src_end]);
        }
        Ok(())
    }
}

/// Validate raw GGML expert tensors for every layer and return the uniform raw
/// storage kind, or a clear reason why raw storage is unavailable.
fn scan_raw_experts(gguf: &GgufFile, cfg: &ModelConfig) -> Result<RawExpertKind, String> {
    if cfg.n_layer == 0 {
        return Err("model has no layers".to_string());
    }
    let mut found: Option<RawExpertKind> = None;
    for layer in 0..cfg.n_layer {
        let tensors = expert_tensors(gguf, layer).map_err(|e| e.to_string())?;
        let gate_name = format!("blk.{layer}.ffn_gate_exps.weight");
        let up_name = format!("blk.{layer}.ffn_up_exps.weight");
        let down_name = format!("blk.{layer}.ffn_down_exps.weight");
        let gate_ty = RawQuantType::from_ggml(tensors.gate.0.ty).ok_or_else(|| {
            format!(
                "{gate_name} has unsupported raw GGML type {:?}",
                tensors.gate.0.ty
            )
        })?;
        let up_ty = RawQuantType::from_ggml(tensors.up.0.ty).ok_or_else(|| {
            format!(
                "{up_name} has unsupported raw GGML type {:?}",
                tensors.up.0.ty
            )
        })?;
        if gate_ty != up_ty {
            return Err(format!(
                "gate/up raw types differ on layer {layer} ({gate_name} is {}, {up_name} is {}); raw storage requires the same gate and up type",
                gate_ty.name(),
                up_ty.name()
            ));
        }
        let down_ty = RawQuantType::from_ggml(tensors.down.0.ty).ok_or_else(|| {
            format!(
                "{down_name} has unsupported raw GGML type {:?}",
                tensors.down.0.ty
            )
        })?;
        let kind = RawExpertKind { gate_ty, down_ty };
        ExpertSlotLayout::from_storage(cfg, ExpertStorageMode::Raw(kind))
            .map_err(|e| format!("layer {layer}: {e}"))?;
        RawTensorReader::new(
            &gate_name,
            tensors.gate.0,
            tensors.gate.1,
            gate_ty,
            cfg.n_embd,
            cfg.n_ff_expert,
            cfg.n_expert,
        )
        .map_err(|e| e.to_string())?;
        RawTensorReader::new(
            &up_name,
            tensors.up.0,
            tensors.up.1,
            gate_ty,
            cfg.n_embd,
            cfg.n_ff_expert,
            cfg.n_expert,
        )
        .map_err(|e| e.to_string())?;
        RawTensorReader::new(
            &down_name,
            tensors.down.0,
            tensors.down.1,
            down_ty,
            cfg.n_ff_expert,
            cfg.n_embd,
            cfg.n_expert,
        )
        .map_err(|e| e.to_string())?;
        match found {
            Some(first) if first != kind => {
                return Err(format!(
                    "layer {layer} raw expert types {} differ from layer 0 types {}; raw storage requires uniform types across all layers",
                    kind.label(),
                    first.label()
                ));
            }
            Some(_) => {}
            None => found = Some(kind),
        }
    }
    found.ok_or_else(|| "model has no MoE layers".to_string())
}

/// Resolve the requested `--moe-expert-format` into a concrete storage mode.
///
/// Explicit packed formats always force packed storage. `Auto` selects raw
/// storage when every layer's gate/up type matches and is supported, down is
/// supported, and widths are block-aligned; otherwise it falls back to packed
/// `--gpu-weights` storage. `Raw` errors clearly instead of falling back.
pub(crate) fn resolve_expert_storage(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    requested: MoeExpertFormat,
    packed_format: GpuWeightFormat,
) -> Result<ExpertStorageMode, EngineError> {
    if let Some(fmt) = requested.packed_format() {
        return Ok(ExpertStorageMode::Packed(fmt));
    }
    if !cfg.is_moe() {
        return Ok(ExpertStorageMode::Packed(packed_format));
    }
    match scan_raw_experts(gguf, cfg) {
        Ok(kind) => Ok(ExpertStorageMode::Raw(kind)),
        Err(reason) => match requested {
            MoeExpertFormat::Raw => {
                let supported = RawQuantType::ALL
                    .iter()
                    .map(|ty| ty.name())
                    .collect::<Vec<_>>()
                    .join(", ");
                Err(EngineError::Inference(format!(
                    "raw GPU MoE expert storage (--moe-expert-format raw) is not supported for this model: {reason}; supported raw types: {supported} (gate/up same type, down any supported type, widths block-aligned); use --moe-expert-format auto/f16/f32/q8_0 for packed storage"
                )))
            }
            _ => Ok(ExpertStorageMode::Packed(packed_format)),
        },
    }
}

/// Copy one expert's raw gate/up/down GGML rows from the source mmap slices
/// into `dst` (exactly `layout.slot_bytes`), without dequantizing or repacking.
/// Each row is copied verbatim; row-end padding up to the 4-byte word stride is
/// zeroed.
pub(crate) fn copy_expert_raw(
    cfg: &ModelConfig,
    layout: &ExpertSlotLayout,
    expert: usize,
    tensors: &ExpertTensors<'_>,
    dst: &mut [u8],
) -> Result<(), EngineError> {
    let kind = match layout.storage {
        ExpertStorageMode::Raw(kind) => kind,
        ExpertStorageMode::Packed(_) => {
            return Err(EngineError::Inference(
                "raw expert copy requires a raw ExpertSlotLayout".to_string(),
            ));
        }
    };
    let e = cfg.n_embd;
    let ffe = cfg.n_ff_expert;
    let ne = cfg.n_expert;
    if expert >= ne {
        return Err(EngineError::Inference(format!(
            "MoE expert index {expert} out of range for {ne} experts"
        )));
    }
    if dst.len() != layout.slot_bytes as usize {
        return Err(EngineError::Inference(format!(
            "MoE expert slot buffer has {} bytes, expected {}",
            dst.len(),
            layout.slot_bytes
        )));
    }
    let gate = RawTensorReader::new(
        "gate",
        tensors.gate.0,
        tensors.gate.1,
        kind.gate_ty,
        e,
        ffe,
        ne,
    )?;
    let up = RawTensorReader::new("up", tensors.up.0, tensors.up.1, kind.gate_ty, e, ffe, ne)?;
    let down = RawTensorReader::new(
        "down",
        tensors.down.0,
        tensors.down.1,
        kind.down_ty,
        ffe,
        e,
        ne,
    )?;
    let gate_stride = layout.row_words_embd as usize * 4;
    let down_stride = layout.row_words_ff as usize * 4;
    if gate.row_bytes > gate_stride || down.row_bytes > down_stride {
        return Err(EngineError::Inference(format!(
            "raw MoE row bytes (gate {}, down {}) exceed slot row strides ({} / {})",
            gate.row_bytes, down.row_bytes, gate_stride, down_stride
        )));
    }
    dst.fill(0);
    let gate_base = 0usize;
    let up_base = layout.gate_words as usize * 4;
    let down_base = (layout.gate_words as usize + layout.up_words as usize) * 4;
    gate.copy_expert_rows(expert, gate_stride, dst, gate_base)?;
    up.copy_expert_rows(expert, gate_stride, dst, up_base)?;
    down.copy_expert_rows(expert, down_stride, dst, down_base)?;
    Ok(())
}

/// Per-expert raw source slices (gate/up/down for one expert) independent of
/// the full-tensor mmap view. Used by the host/disk expert tier so GPU expert
/// loads consume exact `ExpertTier` record bytes instead of re-slicing the
/// full source tensor.
#[derive(Clone, Copy)]
pub(crate) struct ExpertSliceTensors<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
}

fn expert_row_bytes(name: &str, ty: GgmlType, cols: usize) -> Result<usize, EngineError> {
    if !ty.is_supported() {
        return Err(EngineError::UnsupportedTensorType {
            name: name.to_string(),
            ty: format!("{ty:?}"),
        });
    }
    if cols == 0 || cols % ty.block_size() != 0 {
        return Err(EngineError::Inference(format!(
            "MoE source slice '{name}' row width {cols} is not a positive multiple of {} block size {}",
            ty as u8,
            ty.block_size()
        )));
    }
    (cols / ty.block_size())
        .checked_mul(ty.type_size())
        .ok_or_else(|| {
            EngineError::Inference(format!("MoE source slice '{name}' row size overflow"))
        })
}

fn validate_expert_slices(
    cfg: &ModelConfig,
    expert: usize,
    slices: &ExpertSliceTensors<'_>,
) -> Result<(usize, usize, usize, usize, usize), EngineError> {
    let e = cfg.n_embd;
    let ffe = cfg.n_ff_expert;
    let ne = cfg.n_expert;
    if expert >= ne {
        return Err(EngineError::Inference(format!(
            "MoE expert index {expert} out of range for {ne} experts"
        )));
    }
    let gate_row = expert_row_bytes("gate", slices.gate_ty, e)?;
    let up_row = expert_row_bytes("up", slices.up_ty, e)?;
    let down_row = expert_row_bytes("down", slices.down_ty, ffe)?;
    let gate_expect = ffe
        .checked_mul(gate_row)
        .ok_or_else(|| EngineError::Inference("MoE gate expert slice size overflow".into()))?;
    let up_expect = ffe
        .checked_mul(up_row)
        .ok_or_else(|| EngineError::Inference("MoE up expert slice size overflow".into()))?;
    let down_expect = e
        .checked_mul(down_row)
        .ok_or_else(|| EngineError::Inference("MoE down expert slice size overflow".into()))?;
    if slices.gate.len() != gate_expect {
        return Err(EngineError::Inference(format!(
            "MoE gate expert {expert} slice has {} bytes, expected {gate_expect} ({ffe} rows x {gate_row})",
            slices.gate.len()
        )));
    }
    if slices.up.len() != up_expect {
        return Err(EngineError::Inference(format!(
            "MoE up expert {expert} slice has {} bytes, expected {up_expect} ({ffe} rows x {up_row})",
            slices.up.len()
        )));
    }
    if slices.down.len() != down_expect {
        return Err(EngineError::Inference(format!(
            "MoE down expert {expert} slice has {} bytes, expected {down_expect} ({e} rows x {down_row})",
            slices.down.len()
        )));
    }
    Ok((e, ffe, gate_row, up_row, down_row))
}

/// Slice-based counterpart of [`copy_expert_raw`]: copies one expert's raw
/// gate/up/down rows from per-expert slices into `dst`.
pub(crate) fn copy_expert_raw_slices(
    cfg: &ModelConfig,
    layout: &ExpertSlotLayout,
    expert: usize,
    slices: &ExpertSliceTensors<'_>,
    dst: &mut [u8],
) -> Result<(), EngineError> {
    let kind = match layout.storage {
        ExpertStorageMode::Raw(kind) => kind,
        ExpertStorageMode::Packed(_) => {
            return Err(EngineError::Inference(
                "raw expert copy requires a raw ExpertSlotLayout".to_string(),
            ));
        }
    };
    if slices.gate_ty != kind.gate_ty.ggml()
        || slices.up_ty != kind.gate_ty.ggml()
        || slices.down_ty != kind.down_ty.ggml()
    {
        return Err(EngineError::Inference(format!(
            "raw expert slice types {:?}/{:?}/{:?} do not match slot layout {}/{}",
            slices.gate_ty,
            slices.up_ty,
            slices.down_ty,
            kind.gate_ty.name(),
            kind.down_ty.name()
        )));
    }
    if dst.len() != layout.slot_bytes as usize {
        return Err(EngineError::Inference(format!(
            "MoE expert slot buffer has {} bytes, expected {}",
            dst.len(),
            layout.slot_bytes
        )));
    }
    let (e, ffe, gate_row, up_row, down_row) = validate_expert_slices(cfg, expert, slices)?;
    let gate_stride = layout.row_words_embd as usize * 4;
    let down_stride = layout.row_words_ff as usize * 4;
    if gate_row > gate_stride || up_row > gate_stride || down_row > down_stride {
        return Err(EngineError::Inference(format!(
            "raw MoE row bytes (gate {gate_row}, up {up_row}, down {down_row}) exceed slot row strides ({gate_stride} / {down_stride})"
        )));
    }
    dst.fill(0);
    let gate_base = 0usize;
    let up_base = layout.gate_words as usize * 4;
    let down_base = (layout.gate_words as usize + layout.up_words as usize) * 4;
    copy_raw_rows(dst, slices.gate, ffe, gate_row, gate_stride, gate_base);
    copy_raw_rows(dst, slices.up, ffe, up_row, gate_stride, up_base);
    copy_raw_rows(dst, slices.down, e, down_row, down_stride, down_base);
    Ok(())
}

fn copy_raw_rows(
    dst: &mut [u8],
    src: &[u8],
    rows: usize,
    row_bytes: usize,
    stride: usize,
    dst_base: usize,
) {
    for r in 0..rows {
        let src_row = &src[r * row_bytes..(r + 1) * row_bytes];
        let dst_start = dst_base + r * stride;
        dst[dst_start..dst_start + row_bytes].copy_from_slice(src_row);
    }
}

fn dequant_expert_row(
    name: &str,
    ty: GgmlType,
    raw: &[u8],
    cols: usize,
    out: &mut Vec<f32>,
) -> Result<(), EngineError> {
    out.resize(cols, 0.0);
    if !dequantize_row_simd(ty, raw, out) {
        dequantize_row(ty, raw, out).map_err(|e: QuantError| {
            EngineError::Inference(format!(
                "failed to dequantize MoE source slice '{name}': {e}"
            ))
        })?;
    }
    Ok(())
}

/// Slice-based counterpart of [`pack_expert`]: packs one expert's gate/up/down
/// rows from per-expert slices into `dst` in the target GPU weight format.
pub(crate) fn pack_expert_slices(
    cfg: &ModelConfig,
    fmt: GpuWeightFormat,
    layout: &ExpertSlotLayout,
    expert: usize,
    slices: &ExpertSliceTensors<'_>,
    dst: &mut [u8],
) -> Result<(), EngineError> {
    if dst.len() != layout.slot_bytes as usize {
        return Err(EngineError::Inference(format!(
            "MoE expert slot buffer has {} bytes, expected {}",
            dst.len(),
            layout.slot_bytes
        )));
    }
    let (e, ffe, gate_row, up_row, down_row) = validate_expert_slices(cfg, expert, slices)?;
    let row_words_embd = layout.row_words_embd as usize;
    let row_words_ff = layout.row_words_ff as usize;
    let mut row_f32: Vec<f32> = Vec::new();
    let mut row_words: Vec<u32> = vec![0u32; row_words_embd.max(row_words_ff)];

    let gate_base = 0usize;
    let up_base = layout.gate_words as usize;
    let down_base = (layout.gate_words as usize) + (layout.up_words as usize);
    for r in 0..ffe {
        let g = &slices.gate[r * gate_row..(r + 1) * gate_row];
        dequant_expert_row("gate", slices.gate_ty, g, e, &mut row_f32)?;
        pack_row(&row_f32, fmt, &mut row_words[..row_words_embd])
            .map_err(EngineError::Inference)?;
        store_words(
            dst,
            gate_base + r * row_words_embd,
            &row_words[..row_words_embd],
        );
        let u = &slices.up[r * up_row..(r + 1) * up_row];
        dequant_expert_row("up", slices.up_ty, u, e, &mut row_f32)?;
        pack_row(&row_f32, fmt, &mut row_words[..row_words_embd])
            .map_err(EngineError::Inference)?;
        store_words(
            dst,
            up_base + r * row_words_embd,
            &row_words[..row_words_embd],
        );
    }
    for r in 0..e {
        let d = &slices.down[r * down_row..(r + 1) * down_row];
        dequant_expert_row("down", slices.down_ty, d, ffe, &mut row_f32)?;
        pack_row(&row_f32, fmt, &mut row_words[..row_words_ff]).map_err(EngineError::Inference)?;
        store_words(
            dst,
            down_base + r * row_words_ff,
            &row_words[..row_words_ff],
        );
    }
    Ok(())
}

struct RowReader<'a> {
    name: String,
    ty: loki_gguf::GgmlType,
    bytes: &'a [u8],
    row_bytes: usize,
    cols: usize,
    rows: usize,
}

impl<'a> RowReader<'a> {
    fn new(
        name: &str,
        info: &TensorInfo,
        bytes: &'a [u8],
        cols: usize,
        rows_per_expert: usize,
        n_expert: usize,
    ) -> Result<Self, EngineError> {
        let dims_string = |dims: &[u64]| {
            dims.iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("x")
        };
        let expected_dims = [cols as u64, rows_per_expert as u64, n_expert as u64];
        if info.dims.as_slice() != expected_dims {
            return Err(EngineError::TensorShape {
                name: info.name.clone(),
                actual: dims_string(&info.dims),
                expected: dims_string(&expected_dims),
            });
        }
        if !info.ty.is_supported() {
            return Err(EngineError::UnsupportedTensorType {
                name: info.name.clone(),
                ty: format!("{:?}", info.ty),
            });
        }
        let bs = info.ty.block_size();
        let ts = info.ty.type_size();
        if cols % bs != 0 {
            return Err(EngineError::Inference(format!(
                "MoE source tensor '{}' row width {cols} is not a multiple of {} block size {bs}",
                info.name, info.ty as u8
            )));
        }
        let row_bytes = (cols / bs).checked_mul(ts).ok_or_else(|| {
            EngineError::Inference(format!("tensor '{}' row size overflow", info.name))
        })?;
        let rows = rows_per_expert.checked_mul(n_expert).ok_or_else(|| {
            EngineError::Inference(format!("tensor '{}' row count overflow", info.name))
        })?;
        if bytes.len() != row_bytes.saturating_mul(rows) {
            return Err(EngineError::Inference(format!(
                "MoE source tensor '{}' has {} bytes, expected {} ({} rows x {} bytes)",
                info.name,
                bytes.len(),
                row_bytes.saturating_mul(rows),
                rows,
                row_bytes
            )));
        }
        Ok(Self {
            name: name.to_string(),
            ty: info.ty,
            bytes,
            row_bytes,
            cols,
            rows,
        })
    }

    fn read_row(&self, row: usize, out: &mut Vec<f32>) -> Result<(), EngineError> {
        if row >= self.rows {
            return Err(EngineError::Inference(format!(
                "MoE source tensor '{}' row {row} out of range ({} rows)",
                self.name, self.rows
            )));
        }
        let start = row * self.row_bytes;
        let raw = &self.bytes[start..start + self.row_bytes];
        out.resize(self.cols, 0.0);
        if !dequantize_row_simd(self.ty, raw, out) {
            dequantize_row(self.ty, raw, out).map_err(|e: QuantError| {
                EngineError::Inference(format!(
                    "failed to dequantize MoE source tensor '{}' row {row}: {e}",
                    self.name
                ))
            })?;
        }
        Ok(())
    }
}

#[inline]
fn store_words(dst: &mut [u8], word_off: usize, words: &[u32]) {
    let start = word_off * 4;
    for (chunk, &w) in dst[start..start + words.len() * 4]
        .chunks_exact_mut(4)
        .zip(words)
    {
        chunk.copy_from_slice(&w.to_le_bytes());
    }
}

/// Pack one expert's gate/up/down rows from the GGUF source tensors into
/// `dst` (exactly `layout.slot_bytes` bytes) in the target GPU weight format.
///
/// Source rows are dequantized with the same SIMD/scalar row path used by the
/// CPU kernels and packed with the same row helpers as the dense GPU weight
/// upload, so resident expert bytes are bit-identical to a fresh dense upload
/// of those rows.
pub(crate) fn pack_expert(
    cfg: &ModelConfig,
    fmt: GpuWeightFormat,
    layout: &ExpertSlotLayout,
    expert: usize,
    tensors: &ExpertTensors<'_>,
    dst: &mut [u8],
) -> Result<(), EngineError> {
    let e = cfg.n_embd;
    let ffe = cfg.n_ff_expert;
    let ne = cfg.n_expert;
    if expert >= ne {
        return Err(EngineError::Inference(format!(
            "MoE expert index {expert} out of range for {ne} experts"
        )));
    }
    if dst.len() != layout.slot_bytes as usize {
        return Err(EngineError::Inference(format!(
            "MoE expert slot buffer has {} bytes, expected {}",
            dst.len(),
            layout.slot_bytes
        )));
    }
    let gate = RowReader::new("gate", tensors.gate.0, tensors.gate.1, e, ffe, ne)?;
    let up = RowReader::new("up", tensors.up.0, tensors.up.1, e, ffe, ne)?;
    let down = RowReader::new("down", tensors.down.0, tensors.down.1, ffe, e, ne)?;

    let row_words_embd = layout.row_words_embd as usize;
    let row_words_ff = layout.row_words_ff as usize;
    let mut row_f32: Vec<f32> = Vec::new();
    let mut row_words: Vec<u32> = vec![0u32; row_words_embd.max(row_words_ff)];

    let gate_base = 0usize;
    let up_base = layout.gate_words as usize;
    let down_base = (layout.gate_words as usize) + (layout.up_words as usize);
    for r in 0..ffe {
        gate.read_row(expert * ffe + r, &mut row_f32)?;
        pack_row(&row_f32, fmt, &mut row_words[..row_words_embd])
            .map_err(EngineError::Inference)?;
        store_words(
            dst,
            gate_base + r * row_words_embd,
            &row_words[..row_words_embd],
        );
        up.read_row(expert * ffe + r, &mut row_f32)?;
        pack_row(&row_f32, fmt, &mut row_words[..row_words_embd])
            .map_err(EngineError::Inference)?;
        store_words(
            dst,
            up_base + r * row_words_embd,
            &row_words[..row_words_embd],
        );
    }
    for r in 0..e {
        down.read_row(expert * e + r, &mut row_f32)?;
        pack_row(&row_f32, fmt, &mut row_words[..row_words_ff]).map_err(EngineError::Inference)?;
        store_words(
            dst,
            down_base + r * row_words_ff,
            &row_words[..row_words_ff],
        );
    }
    Ok(())
}

/// Default tiny MoE configuration used by unit tests (synthetic only).
#[cfg(test)]
pub(crate) fn test_moe_cfg(n_embd: usize, n_ff_expert: usize, n_expert: usize) -> ModelConfig {
    ModelConfig {
        arch: "qwen3moe".to_string(),
        name: "test-moe".to_string(),
        n_vocab: 64,
        n_embd,
        n_layer: 2,
        n_ff: n_ff_expert,
        n_head: 2,
        n_head_kv: 2,
        key_len: 32,
        value_len: 32,
        rms_eps: 1e-5,
        context_length: 64,
        rope_freq_base: 10_000.0,
        rope_dim: 32,
        rope_adjacent_pairs: false,
        rope_scaling: crate::config::RopeScaling::None,
        n_expert,
        n_expert_used: 2,
        n_ff_expert,
        logit_scale: None,
        final_logit_softcap: None,
        file_type: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GpuWeightFormat::{F16, F32, Q8_0};
    use loki_gguf::GgmlType;

    fn cfg_e64_ff128_ne8() -> ModelConfig {
        test_moe_cfg(64, 128, 8)
    }

    fn huge_limits() -> MoePoolLimits {
        MoePoolLimits {
            max_buffer_size: 1 << 34,
            max_storage_binding_size: 1 << 32,
        }
    }

    #[test]
    fn slot_layout_words_and_bytes_per_format() {
        let cfg = cfg_e64_ff128_ne8();
        let f32l = ExpertSlotLayout::new(&cfg, F32).unwrap();
        assert_eq!(f32l.row_words_embd, 64);
        assert_eq!(f32l.row_words_ff, 128);
        assert_eq!(f32l.gate_words, 128 * 64);
        assert_eq!(f32l.up_words, 128 * 64);
        assert_eq!(f32l.down_words, 64 * 128);
        assert_eq!(f32l.slot_words, 3 * 128 * 64);
        assert_eq!(f32l.slot_bytes, 3 * 128 * 64 * 4);

        let f16l = ExpertSlotLayout::new(&cfg, F16).unwrap();
        assert_eq!(f16l.row_words_embd, 32);
        assert_eq!(f16l.row_words_ff, 64);
        assert_eq!(f16l.gate_words, 128 * 32);
        assert_eq!(f16l.down_words, 64 * 64);
        assert_eq!(f16l.slot_words, 3 * 128 * 32);
        assert_eq!(f16l.slot_bytes, f32l.slot_bytes / 2);

        let q8l = ExpertSlotLayout::new(&cfg, Q8_0).unwrap();
        assert_eq!(q8l.row_words_embd, (64 / 32) * 9);
        assert_eq!(q8l.row_words_ff, (128 / 32) * 9);
        assert_eq!(q8l.gate_words, 128 * 18);
        assert_eq!(q8l.down_words, 64 * 36);
        assert_eq!(q8l.slot_words, 3 * 128 * 18);
        assert_eq!(q8l.slot_bytes, q8l.slot_words as u64 * 4);
        // 9 bits/value vs 32 bits/value.
        assert_eq!(q8l.slot_bytes * 32, f32l.slot_bytes * 9);
    }

    #[test]
    fn slot_layout_rejects_unsupported_widths() {
        // q8_0 needs both n_embd and n_ff_expert divisible by 32.
        let cfg = test_moe_cfg(48, 128, 4);
        let err = ExpertSlotLayout::new(&cfg, Q8_0).unwrap_err();
        assert!(err.contains("divisible by 32"), "{err}");
        assert!(err.contains("--gpu-weights"), "{err}");
        assert!(ExpertSlotLayout::new(&cfg, F16).is_ok());
        assert!(ExpertSlotLayout::new(&cfg, F32).is_ok());

        let cfg = test_moe_cfg(64, 112, 4);
        let err = ExpertSlotLayout::new(&cfg, Q8_0).unwrap_err();
        assert!(err.contains("divisible by 32"), "{err}");
        assert!(ExpertSlotLayout::new(&cfg, F16).is_ok());

        // f16 needs even gate/up/down widths.
        let cfg = test_moe_cfg(65, 128, 4);
        let err = ExpertSlotLayout::new(&cfg, F16).unwrap_err();
        assert!(err.contains("even"), "{err}");
        let cfg = test_moe_cfg(64, 127, 4);
        let err = ExpertSlotLayout::new(&cfg, F16).unwrap_err();
        assert!(err.contains("even"), "{err}");
        assert!(ExpertSlotLayout::new(&cfg, F32).is_ok());

        // Zero experts / dims.
        let cfg = test_moe_cfg(64, 128, 0);
        assert!(ExpertSlotLayout::new(&cfg, F32).is_err());
    }

    #[test]
    fn plan_expert_cache_budgets_and_sharding() {
        let cfg = cfg_e64_ff128_ne8();
        let layout = ExpertSlotLayout::new(&cfg, F16).unwrap();
        let slot = layout.slot_bytes;
        let limits = huge_limits();

        // Budget for 3 slots, keyspace 2 layers * 8 experts = 16.
        let p = plan_expert_cache(&cfg, F16, 2, 3 * slot, limits).unwrap();
        assert_eq!(p.shards, 1);
        assert_eq!(p.shard_slots, vec![3]);
        assert_eq!(p.total_slots, 3);
        assert_eq!(p.shard_bytes, 3 * slot);
        assert_eq!(p.total_bytes, 3 * slot);
        assert_eq!(p.upload_ring_slots, 3);
        assert_eq!(p.upload_ring_bytes, 3 * slot);
        assert_eq!(p.reserved_bytes(), 6 * slot);
        assert_eq!(p.keys, 16);
        assert_eq!(p.gpu_layers, 2);
        assert_eq!(p.n_expert, 8);
        assert_eq!(p.layout, layout);
        assert_eq!(p.shard_byte_size(0), 3 * slot);

        // Budget larger than the key space caps at keys.
        let p = plan_expert_cache(&cfg, F16, 2, 1000 * slot, limits).unwrap();
        assert_eq!(p.total_slots, 16);
        assert_eq!(p.shards, 1);
        assert_eq!(p.shard_slots, vec![16]);
        // Ring depth is capped at 8 slots and budgeted separately from pool.
        assert_eq!(p.upload_ring_slots, 8);
        assert_eq!(p.upload_ring_bytes, 8 * slot);
        assert_eq!(p.reserved_bytes(), 24 * slot);

        // Shard cap from buffer limits: 2 slots per shard, 10 wanted -> 5 shards.
        let limited = MoePoolLimits {
            max_buffer_size: 2 * slot,
            max_storage_binding_size: 2 * slot,
        };
        let p = plan_expert_cache(&cfg, F16, 2, 10 * slot, limited).unwrap();
        assert_eq!(p.shards, 5);
        assert_eq!(p.shard_slots, vec![2; 5]);
        assert_eq!(p.total_slots, 10);
        assert_eq!(p.shard_bytes, 2 * slot);
        assert_eq!(p.total_bytes, 10 * slot);
        assert!(p.shard_bytes <= 2 * slot);

        // Exact distribution: wanted 5 with 2 slots/shard -> shards [2, 2, 1],
        // total stays 5 (never 6) and total_bytes stays within budget.
        let p = plan_expert_cache(&cfg, F16, 2, 5 * slot, limited).unwrap();
        assert_eq!(p.shards, 3);
        assert_eq!(p.shard_slots, vec![2, 2, 1]);
        assert_eq!(p.total_slots, 5);
        assert_eq!(p.total_bytes, 5 * slot);
        assert_eq!(p.shard_bytes, 2 * slot);
        assert_eq!(p.shard_byte_size(0), 2 * slot);
        assert_eq!(p.shard_byte_size(1), 2 * slot);
        assert_eq!(p.shard_byte_size(2), slot);
        assert_eq!(
            (0..5).map(|s| p.slot_location(s)).collect::<Vec<_>>(),
            vec![
                MoeSlot { shard: 0, local: 0 },
                MoeSlot { shard: 0, local: 1 },
                MoeSlot { shard: 1, local: 0 },
                MoeSlot { shard: 1, local: 1 },
                MoeSlot { shard: 2, local: 0 },
            ]
        );

        // Shard limit: 2 slots/shard x 16 shards max = 32 slots; keyspace 32.
        let cfg3 = ModelConfig {
            n_layer: 4,
            ..cfg.clone()
        };
        let p = plan_expert_cache(&cfg3, F16, 4, 1000 * slot, limited).unwrap();
        assert_eq!(p.keys, 32);
        assert_eq!(p.shards, MAX_MOE_SHARDS);
        assert_eq!(p.shard_slots, vec![2; MAX_MOE_SHARDS as usize]);
        assert_eq!(p.total_slots, 32);

        // Binding limit smaller than buffer limit is the binding one.
        let binding_tight = MoePoolLimits {
            max_buffer_size: 1 << 34,
            max_storage_binding_size: 3 * slot,
        };
        let p = plan_expert_cache(&cfg, F16, 2, 12 * slot, binding_tight).unwrap();
        assert_eq!(p.shards, 4);
        assert_eq!(p.shard_slots, vec![3; 4]);
        assert_eq!(p.total_slots, 12);
    }

    #[test]
    fn plan_expert_cache_exact_shard_distribution_and_budget_boundaries() {
        let cfg = cfg_e64_ff128_ne8();
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        // Capacity 2 slots per shard; exercise every wanted count 1..=16.
        let limited = MoePoolLimits {
            max_buffer_size: 2 * slot,
            max_storage_binding_size: 2 * slot,
        };
        for wanted in 1..=16u64 {
            let budget = wanted * slot;
            let p = plan_expert_cache(&cfg, F16, 2, budget, limited).unwrap();
            assert_eq!(p.total_slots as u64, wanted, "wanted {wanted}");
            assert_eq!(p.total_bytes, wanted * slot, "wanted {wanted}");
            assert!(p.total_bytes <= budget, "wanted {wanted} over budget");
            assert_eq!(p.upload_ring_slots, 8.min(wanted as u32));
            assert_eq!(p.upload_ring_bytes, 8.min(wanted) * slot);
            assert_eq!(p.reserved_bytes(), p.total_bytes + p.upload_ring_bytes);
            assert_eq!(
                p.shard_slots.iter().map(|&s| u64::from(s)).sum::<u64>(),
                wanted
            );
            assert_eq!(p.shard_slots.len() as u32, p.shards);
            for &n in &p.shard_slots {
                assert!(n >= 1 && n <= 2, "wanted {wanted}: invalid shard {n}");
                // A shard always fits the GPU buffer binding limit.
                assert!(u64::from(n) * slot <= 2 * slot);
            }
            // Exact round-trip of shard/local -> global slot -> mapping.
            let mut expected_slot = 0u32;
            for (shard, &n) in p.shard_slots.iter().enumerate() {
                for local in 0..n {
                    let loc = p.slot_location(expected_slot);
                    assert_eq!(
                        loc,
                        MoeSlot {
                            shard: shard as u32,
                            local
                        }
                    );
                    expected_slot += 1;
                }
            }
            assert_eq!(expected_slot, p.total_slots);
            // Keyspace budget boundary: one extra slot is charged exactly.
            if wanted < 16 {
                let p_next = plan_expert_cache(&cfg, F16, 2, (wanted + 1) * slot, limited).unwrap();
                assert_eq!(p_next.total_slots as u64, wanted + 1);
                assert_eq!(p_next.total_bytes, (wanted + 1) * slot);
            }
            // Any budget between wanted-1 and wanted slots plans wanted slots.
            if wanted > 1 {
                let p_low = plan_expert_cache(&cfg, F16, 2, wanted * slot - 1, limited).unwrap();
                assert_eq!(p_low.total_slots as u64, wanted - 1);
                assert!(p_low.total_bytes <= wanted * slot - 1);
            }
        }
        // Largest allowed sharded cache (32 slots with 16 shards of 2) still
        // leaves any extra budget unused.
        let cfg4 = ModelConfig {
            n_layer: 4,
            ..cfg.clone()
        };
        let p = plan_expert_cache(&cfg4, F16, 4, 100 * slot, limited).unwrap();
        assert_eq!(p.total_slots, 32);
        assert_eq!(p.total_bytes, 32 * slot);
        assert!(p.total_bytes <= 100 * slot);
    }

    #[test]
    fn plan_expert_cache_errors() {
        let cfg = cfg_e64_ff128_ne8();
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        let limits = huge_limits();

        // Budget below one slot.
        let err = plan_expert_cache(&cfg, F16, 2, slot - 1, limits).unwrap_err();
        assert!(err.contains("smaller than one expert slot"), "{err}");
        assert!(err.contains("--moe-expert-cache-mib"), "{err}");
        let err = plan_expert_cache(&cfg, F16, 2, 0, limits).unwrap_err();
        assert!(err.contains("smaller than one expert slot"), "{err}");

        // Slot larger than both GPU pool limits.
        let tiny_limits = MoePoolLimits {
            max_buffer_size: slot - 1,
            max_storage_binding_size: slot - 1,
        };
        let err = plan_expert_cache(&cfg, F16, 2, 10 * slot, tiny_limits).unwrap_err();
        assert!(err.contains("above the GPU storage-buffer limit"), "{err}");

        // Invalid layer counts.
        assert!(plan_expert_cache(&cfg, F16, 0, 10 * slot, limits).is_err());
        assert!(plan_expert_cache(&cfg, F16, cfg.n_layer + 1, 10 * slot, limits).is_err());
    }

    #[test]
    fn expert_cache_lru_hits_misses_evictions_and_pinning() {
        let cfg = cfg_e64_ff128_ne8();
        let layout = ExpertSlotLayout::new(&cfg, F32).unwrap();
        let plan = MoeCachePlan {
            layout,
            shards: 1,
            shard_slots: vec![3],
            total_slots: 3,
            shard_bytes: layout.slot_bytes * 3,
            total_bytes: layout.slot_bytes * 3,
            upload_ring_slots: 3,
            upload_ring_bytes: layout.slot_bytes * 3,
            keys: 8,
            gpu_layers: 1,
            n_expert: 8,
            layer_aligned: false,
            layer_blocks: Vec::new(),
            pinned_layers: 0,
            pinned_slots: 0,
        };
        let mut cache = ExpertCache::new(plan.clone());
        assert_eq!(cache.stats().resident, 0);

        // Wave 1: keys 0,1 -> free slots 0,1.
        let (slots, misses) = cache.acquire_wave(&[0, 1]).unwrap();
        assert_eq!(
            slots,
            vec![
                MoeSlot { shard: 0, local: 0 },
                MoeSlot { shard: 0, local: 1 }
            ]
        );
        assert_eq!(misses.iter().map(|m| m.key).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(misses[0].shard, 0);
        assert_eq!(misses[0].local, 0);
        assert_eq!(misses[1].local, 1);
        let st = cache.stats();
        assert_eq!(
            (st.hits, st.misses, st.evictions, st.resident, st.waves),
            (0, 2, 0, 2, 1)
        );

        // Wave 2: hit on 0 touches it MRU, so 1 is now LRU.
        let (slots, misses) = cache.acquire_wave(&[0]).unwrap();
        assert_eq!(slots[0], MoeSlot { shard: 0, local: 0 });
        assert!(misses.is_empty());
        let st = cache.stats();
        assert_eq!(
            (st.hits, st.misses, st.evictions, st.resident, st.waves),
            (1, 2, 0, 2, 2)
        );

        // Wave 3: keys 2,3,4 (fills all 3 slots):
        //  2 -> free slot 2 (pinned)
        //  3 -> evicts LRU 1 (slot 1, unpinned)
        //  4 -> evicts LRU 0 (slot 0, unpinned); 2 stays pinned.
        let (slots, misses) = cache.acquire_wave(&[2, 3, 4]).unwrap();
        assert_eq!(slots[0], MoeSlot { shard: 0, local: 2 });
        assert_eq!(slots[1], MoeSlot { shard: 0, local: 1 });
        assert_eq!(slots[2], MoeSlot { shard: 0, local: 0 });
        assert_eq!(misses.len(), 3);
        let st = cache.stats();
        assert_eq!(
            (st.hits, st.misses, st.evictions, st.resident, st.waves),
            (1, 5, 2, 3, 3)
        );
        assert!(cache.is_resident(2) && cache.is_resident(3) && cache.is_resident(4));
        assert!(!cache.is_resident(0) && !cache.is_resident(1));

        cache.note_upload(plan.layout.slot_bytes);
        cache.note_upload(plan.layout.slot_bytes);
        let st = cache.stats();
        assert_eq!(st.uploads, 2);
        assert_eq!(st.uploaded_bytes, 2 * plan.layout.slot_bytes);
        assert_eq!(st.keys, 8);
        assert_eq!(st.slots, 3);
        assert_eq!(st.shards, 1);
    }

    #[test]
    fn expert_cache_pins_whole_wave_against_eviction() {
        let cfg = cfg_e64_ff128_ne8();
        let layout = ExpertSlotLayout::new(&cfg, F32).unwrap();
        let plan = MoeCachePlan {
            layout,
            shards: 1,
            shard_slots: vec![2],
            total_slots: 2,
            shard_bytes: layout.slot_bytes * 2,
            total_bytes: layout.slot_bytes * 2,
            upload_ring_slots: 2,
            upload_ring_bytes: layout.slot_bytes * 2,
            keys: 8,
            gpu_layers: 1,
            n_expert: 8,
            layer_aligned: false,
            layer_blocks: Vec::new(),
            pinned_layers: 0,
            pinned_slots: 0,
        };
        let mut cache = ExpertCache::new(plan);
        // Fill with 0,1 (LRU order: 0 oldest, 1 newest).
        cache.acquire_wave(&[0, 1]).unwrap();
        // Wave of two new keys: key 2 evicts 0 and is pinned; key 3 must
        // evict the other unpinned slot (1), never the freshly pinned key 2.
        let (slots, misses) = cache.acquire_wave(&[2, 3]).unwrap();
        assert_ne!(slots[0], slots[1], "wave keys must occupy distinct slots");
        assert_eq!(misses.len(), 2);
        assert!(cache.is_resident(2) && cache.is_resident(3));
        assert!(!cache.is_resident(0) && !cache.is_resident(1));
        // Next wave: 2 and 3 are both hits (not evicted within the prior wave).
        let (_, misses) = cache.acquire_wave(&[2, 3]).unwrap();
        assert!(misses.is_empty());
        let st = cache.stats();
        assert_eq!(st.hits, 2);
        assert_eq!(st.evictions, 2);

        // Duplicate keys, out-of-range keys, and waves larger than capacity
        // are rejected cleanly.
        assert!(cache.acquire_wave(&[2, 2]).is_err());
        assert!(cache.acquire_wave(&[9]).is_err());
        assert!(cache.acquire_wave(&[0, 1, 2]).is_err());
    }

    #[test]
    fn expert_cache_one_slot_evicts_every_new_key() {
        let cfg = cfg_e64_ff128_ne8();
        let layout = ExpertSlotLayout::new(&cfg, F32).unwrap();
        let plan = MoeCachePlan {
            layout,
            shards: 1,
            shard_slots: vec![1],
            total_slots: 1,
            shard_bytes: layout.slot_bytes,
            total_bytes: layout.slot_bytes,
            upload_ring_slots: 1,
            upload_ring_bytes: layout.slot_bytes,
            keys: 8,
            gpu_layers: 1,
            n_expert: 8,
            layer_aligned: false,
            layer_blocks: Vec::new(),
            pinned_layers: 0,
            pinned_slots: 0,
        };
        let mut cache = ExpertCache::new(plan);
        let (slots, misses) = cache.acquire_wave(&[0]).unwrap();
        assert_eq!(slots[0], MoeSlot { shard: 0, local: 0 });
        assert_eq!(misses.len(), 1);
        // Same key hits; a wave longer than capacity is rejected.
        let (_, misses) = cache.acquire_wave(&[0]).unwrap();
        assert!(misses.is_empty());
        assert!(cache.acquire_wave(&[0, 1]).is_err());
        // Every different key evicts and reloads the single slot.
        for key in [1u32, 2, 3, 0, 7] {
            let (slots, misses) = cache.acquire_wave(&[key]).unwrap();
            assert_eq!(slots[0], MoeSlot { shard: 0, local: 0 });
            assert_eq!(misses.iter().map(|m| m.key).collect::<Vec<_>>(), vec![key]);
        }
        let st = cache.stats();
        assert_eq!(st.slots, 1);
        assert_eq!(st.resident, 1);
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 6);
        assert_eq!(st.evictions, 5);
        assert_eq!(st.waves, 7);
        assert!(!cache.is_resident(1) && cache.is_resident(7));
    }

    #[test]
    fn expert_cache_matches_naive_lru_pinning_oracle() {
        // Deterministic pseudo-random waves over an 8-key space with 3 slots.
        struct Oracle {
            slots: usize,
            resident: Vec<Option<u32>>,
            lru: Vec<usize>, // MRU .. LRU
            pinned: Vec<bool>,
            hits: u64,
            misses: u64,
            evictions: u64,
            waves: u64,
        }
        impl Oracle {
            fn new(slots: usize) -> Self {
                Self {
                    slots,
                    resident: vec![None; slots],
                    lru: Vec::new(),
                    pinned: vec![false; slots],
                    hits: 0,
                    misses: 0,
                    evictions: 0,
                    waves: 0,
                }
            }
            fn acquire(&mut self, keys: &[u32]) -> Vec<usize> {
                self.waves += 1;
                self.pinned.fill(false);
                let mut out = Vec::new();
                for &key in keys {
                    let slot =
                        if let Some(slot) = self.resident.iter().position(|k| *k == Some(key)) {
                            self.hits += 1;
                            self.lru.retain(|&s| s != slot);
                            self.lru.insert(0, slot);
                            slot
                        } else {
                            self.misses += 1;
                            let slot = if let Some(free) =
                                (0..self.slots).find(|&s| self.resident[s].is_none())
                            {
                                free
                            } else {
                                let pos = self
                                    .lru
                                    .iter()
                                    .rposition(|&s| !self.pinned[s])
                                    .expect("oracle victim");
                                self.evictions += 1;
                                self.lru.remove(pos)
                            };
                            self.resident[slot] = Some(key);
                            self.lru.insert(0, slot);
                            slot
                        };
                    self.pinned[slot] = true;
                    out.push(slot);
                }
                out
            }
        }
        let cfg = cfg_e64_ff128_ne8();
        let layout = ExpertSlotLayout::new(&cfg, F32).unwrap();
        let plan = MoeCachePlan {
            layout,
            shards: 1,
            shard_slots: vec![3],
            total_slots: 3,
            shard_bytes: layout.slot_bytes * 3,
            total_bytes: layout.slot_bytes * 3,
            upload_ring_slots: 3,
            upload_ring_bytes: layout.slot_bytes * 3,
            keys: 8,
            gpu_layers: 1,
            n_expert: 8,
            layer_aligned: false,
            layer_blocks: Vec::new(),
            pinned_layers: 0,
            pinned_slots: 0,
        };
        let mut cache = ExpertCache::new(plan);
        let mut oracle = Oracle::new(3);
        let mut x = 0x1234_5678_9abc_def0u64;
        for step in 0..250 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let len = ((x % 3) as usize) + 1; // 1..=3 keys per wave
            let mut keys: Vec<u32> = Vec::with_capacity(len);
            let mut k = ((x >> 33) % 8) as u32;
            while keys.len() < len {
                while keys.contains(&k) {
                    k = (k + 1) % 8;
                }
                keys.push(k);
                k = (k + 3) % 8;
            }
            let before = cache.stats();
            let (slots, misses) = cache.acquire_wave(&keys).unwrap();
            let expected_slots = oracle.acquire(&keys);
            let local: Vec<usize> = slots.iter().map(|s| s.local as usize).collect();
            assert_eq!(local, expected_slots, "step {step} keys {keys:?}");
            for s in &slots {
                assert_eq!(s.shard, 0, "step {step}");
            }
            let st = cache.stats();
            assert_eq!(
                misses.len() as u64,
                st.misses - before.misses,
                "step {step}"
            );
            assert_eq!(st.hits, oracle.hits, "step {step} hits");
            assert_eq!(st.misses, oracle.misses, "step {step} misses");
            assert_eq!(st.evictions, oracle.evictions, "step {step} evictions");
            assert_eq!(st.waves, oracle.waves, "step {step} waves");
            let resident = oracle.resident.iter().filter(|k| k.is_some()).count() as u32;
            assert_eq!(st.resident, resident, "step {step} resident");
            for (slot, expected) in oracle.resident.iter().enumerate() {
                match expected {
                    Some(k) => assert!(cache.is_resident(*k), "step {step} key {k} missing"),
                    None => {}
                }
                let _ = slot;
            }
        }
    }

    #[test]
    fn expert_cache_multishard_slot_mapping() {
        let cfg = cfg_e64_ff128_ne8();
        let layout = ExpertSlotLayout::new(&cfg, F32).unwrap();
        let plan = MoeCachePlan {
            layout,
            shards: 2,
            shard_slots: vec![2, 2],
            total_slots: 4,
            shard_bytes: layout.slot_bytes * 2,
            total_bytes: layout.slot_bytes * 4,
            upload_ring_slots: 4,
            upload_ring_bytes: layout.slot_bytes * 4,
            keys: 8,
            gpu_layers: 1,
            n_expert: 8,
            layer_aligned: false,
            layer_blocks: Vec::new(),
            pinned_layers: 0,
            pinned_slots: 0,
        };
        let mut cache = ExpertCache::new(plan);
        let (slots, misses) = cache.acquire_wave(&[0, 1, 2, 3]).unwrap();
        assert_eq!(
            slots,
            vec![
                MoeSlot { shard: 0, local: 0 },
                MoeSlot { shard: 0, local: 1 },
                MoeSlot { shard: 1, local: 0 },
                MoeSlot { shard: 1, local: 1 },
            ]
        );
        assert_eq!(
            misses
                .iter()
                .map(|m| (m.shard, m.local))
                .collect::<Vec<_>>(),
            vec![(0, 0), (0, 1), (1, 0), (1, 1)]
        );

        // Unequal shard sizes from exact distribution: [2, 1] maps slot 2 to
        // shard 1 local 0 (never shard 0 local 2).
        let plan = MoeCachePlan {
            layout,
            shards: 2,
            shard_slots: vec![2, 1],
            total_slots: 3,
            shard_bytes: layout.slot_bytes * 2,
            total_bytes: layout.slot_bytes * 3,
            upload_ring_slots: 3,
            upload_ring_bytes: layout.slot_bytes * 3,
            keys: 8,
            gpu_layers: 1,
            n_expert: 8,
            layer_aligned: false,
            layer_blocks: Vec::new(),
            pinned_layers: 0,
            pinned_slots: 0,
        };
        let mut cache = ExpertCache::new(plan);
        let (slots, misses) = cache.acquire_wave(&[5, 2, 7]).unwrap();
        assert_eq!(
            slots,
            vec![
                MoeSlot { shard: 0, local: 0 },
                MoeSlot { shard: 0, local: 1 },
                MoeSlot { shard: 1, local: 0 },
            ]
        );
        assert_eq!(
            misses
                .iter()
                .map(|m| (m.shard, m.local))
                .collect::<Vec<_>>(),
            vec![(0, 0), (0, 1), (1, 0)]
        );
    }

    #[test]
    fn q8_0_row_pack_matches_dense_quantize_semantics() {
        // 2 rows x 64 cols, one all-zero block row, values chosen to exercise
        // rounding/clamping and negative values.
        let mut values = Vec::new();
        for i in 0..128 {
            values.push(((i as f32 * 0.37).sin() * 1.5) + 0.01);
        }
        values[64..96].fill(0.0);
        let mut packed = vec![0u32; 2 * 2 * 9];
        for (row, out) in values.chunks_exact(64).zip(packed.chunks_exact_mut(18)) {
            pack_q8_0_row(row, out).unwrap();
        }
        // Bit-identical to the packing loop the dense uploader used.
        for (row_i, row) in values.chunks_exact(64).enumerate() {
            for block in 0..2 {
                let src = &row[block * 32..(block + 1) * 32];
                let out = &packed[row_i * 18 + block * 9..row_i * 18 + block * 9 + 9];
                let mut amax = 0f32;
                for &v in src {
                    amax = amax.max(v.abs());
                }
                if amax == 0.0 {
                    assert!(out.iter().all(|&w| w == 0));
                    continue;
                }
                let scale = amax / 127.0;
                let inv = 1.0 / scale;
                for w in 0..8 {
                    let mut word = 0u32;
                    for j in 0..4 {
                        let q = (src[w * 4 + j] * inv).round().clamp(-127.0, 127.0) as i8;
                        word |= (q as u8 as u32) << (j * 8);
                    }
                    assert_eq!(out[w], word);
                }
                assert_eq!(out[8], (scale * 127.0).to_bits());
            }
        }
        assert!(pack_q8_0_row(&[1.0; 48], &mut [0u32; 18]).is_err());
        assert!(pack_q8_0_row(&[1.0; 32], &mut [0u32; 8]).is_err());
    }

    #[test]
    fn pack_expert_formats_match_dequantized_rows() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
        let spec = TinyMoeSpec::small_for_graph(GgmlType::F32, 64, 128, 4);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("pack-f32", &spec);
        let tensors = expert_tensors(&gguf, 0).unwrap();
        // Compare pack against dequantizing the source rows directly.
        let src_gate = gguf.tensor_f32("blk.0.ffn_gate_exps.weight").unwrap();
        let src_up = gguf.tensor_f32("blk.0.ffn_up_exps.weight").unwrap();
        let src_down = gguf.tensor_f32("blk.0.ffn_down_exps.weight").unwrap();
        let e = cfg.n_embd;
        let ffe = cfg.n_ff_expert;
        let expert = 2usize;

        for fmt in [F32, F16, Q8_0] {
            let layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
            let mut dst = vec![0u8; layout.slot_bytes as usize];
            pack_expert(&cfg, fmt, &layout, expert, &tensors, &mut dst).unwrap();
            // Decode dst words and compare each matrix against the expected
            // row packing of the dequantized source rows.
            let words: Vec<u32> = dst
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(words.len() as u32, layout.slot_words);
            for r in 0..ffe {
                let gate_row = &src_gate[(expert * ffe + r) * e..(expert * ffe + r + 1) * e];
                let up_row = &src_up[(expert * ffe + r) * e..(expert * ffe + r + 1) * e];
                let mut expected_gate = vec![0u32; layout.row_words_embd as usize];
                let mut expected_up = vec![0u32; layout.row_words_embd as usize];
                pack_row(gate_row, fmt, &mut expected_gate).unwrap();
                pack_row(up_row, fmt, &mut expected_up).unwrap();
                let go = r * layout.row_words_embd as usize;
                let uo = layout.gate_words as usize + r * layout.row_words_embd as usize;
                assert_eq!(
                    &words[go..go + expected_gate.len()],
                    &expected_gate[..],
                    "{fmt:?} gate row {r}"
                );
                assert_eq!(
                    &words[uo..uo + expected_up.len()],
                    &expected_up[..],
                    "{fmt:?} up row {r}"
                );
            }
            for r in 0..e {
                let down_row = &src_down[(expert * e + r) * ffe..(expert * e + r + 1) * ffe];
                let mut expected = vec![0u32; layout.row_words_ff as usize];
                pack_row(down_row, fmt, &mut expected).unwrap();
                let dofs = (layout.gate_words + layout.up_words) as usize
                    + r * layout.row_words_ff as usize;
                assert_eq!(
                    &words[dofs..dofs + expected.len()],
                    &expected[..],
                    "{fmt:?} down row {r}"
                );
            }
        }
    }

    #[test]
    fn pack_expert_full_slot_parity_all_sources_formats_and_experts() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
        // Full-slot word-for-word parity against scalar-dequantized source rows
        // for every supported source x GPU-format combination, multiple
        // experts, and all gate/up/down rows (including Q8_0 -> F32).
        let combos = [
            ("f32", GgmlType::F32),
            ("q8", GgmlType::Q8_0),
            ("q4k", GgmlType::Q4_K),
        ];
        for (tag, src_ty) in combos {
            let spec = if src_ty == GgmlType::Q4_K {
                TinyMoeSpec::q4k("qwen3moe")
            } else {
                TinyMoeSpec::small_for_graph(src_ty, 64, 128, 4)
            };
            let (gguf, cfg) = write_tiny_moe_model_in_memory("pack-all", &spec);
            let tensors = expert_tensors(&gguf, 0).unwrap();
            let e = cfg.n_embd;
            let ffe = cfg.n_ff_expert;
            for fmt in [F32, F16, Q8_0] {
                let layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
                let row_words_embd = layout.row_words_embd as usize;
                let row_words_ff = layout.row_words_ff as usize;
                for expert in [0usize, 2] {
                    let mut dst = vec![0u8; layout.slot_bytes as usize];
                    pack_expert(&cfg, fmt, &layout, expert, &tensors, &mut dst).unwrap();
                    let dst_words: Vec<u32> = dst
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    assert_eq!(dst_words.len() as u32, layout.slot_words);
                    let mut expected = vec![0u32; layout.slot_words as usize];
                    let mut gate_base = 0usize;
                    let mut up_base = layout.gate_words as usize;
                    for r in 0..ffe {
                        let gate_row = gguf
                            .tensor_row_f32("blk.0.ffn_gate_exps.weight", expert * ffe + r)
                            .unwrap();
                        let up_row = gguf
                            .tensor_row_f32("blk.0.ffn_up_exps.weight", expert * ffe + r)
                            .unwrap();
                        pack_row(
                            &gate_row,
                            fmt,
                            &mut expected[gate_base..gate_base + row_words_embd],
                        )
                        .unwrap();
                        pack_row(
                            &up_row,
                            fmt,
                            &mut expected[up_base..up_base + row_words_embd],
                        )
                        .unwrap();
                        gate_base += row_words_embd;
                        up_base += row_words_embd;
                    }
                    let mut down_base = (layout.gate_words + layout.up_words) as usize;
                    for r in 0..e {
                        let down_row = gguf
                            .tensor_row_f32("blk.0.ffn_down_exps.weight", expert * e + r)
                            .unwrap();
                        pack_row(
                            &down_row,
                            fmt,
                            &mut expected[down_base..down_base + row_words_ff],
                        )
                        .unwrap();
                        down_base += row_words_ff;
                    }
                    assert_eq!(
                        dst_words, expected,
                        "full-slot parity failed for src={tag} fmt={fmt:?} expert={expert}"
                    );
                }
            }
        }
    }

    #[test]
    fn pack_expert_errors_on_bad_inputs() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
        let spec = TinyMoeSpec::small_for_graph(GgmlType::F32, 64, 128, 4);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("pack-err", &spec);
        let tensors = expert_tensors(&gguf, 0).unwrap();
        let layout = ExpertSlotLayout::new(&cfg, F32).unwrap();
        let mut dst = vec![0u8; layout.slot_bytes as usize];
        // Expert out of range.
        assert!(pack_expert(&cfg, F32, &layout, cfg.n_expert, &tensors, &mut dst).is_err());
        // Wrong destination size.
        let mut short = vec![0u8; dst.len() - 4];
        assert!(pack_expert(&cfg, F32, &layout, 0, &tensors, &mut short).is_err());
        // Tensor shape mismatch (pretend the model expects more experts).
        let mut wrong_cfg = cfg.clone();
        wrong_cfg.n_expert += 1;
        let err = pack_expert(&wrong_cfg, F32, &layout, 0, &tensors, &mut dst).unwrap_err();
        assert!(matches!(err, EngineError::TensorShape { .. }), "{err}");
        // Missing layer tensors.
        assert!(expert_tensors(&gguf, 99).is_err());
    }

    #[test]
    fn expert_slice_copy_and_pack_match_full_tensor_paths_and_reject_bad_slices() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
        // Packed paths over F32 and Q4_K sources (all GPU formats).
        for spec in [
            TinyMoeSpec::small_for_graph(GgmlType::F32, 64, 128, 4),
            TinyMoeSpec::q4k("qwen3moe"),
        ] {
            let (gguf, cfg) = write_tiny_moe_model_in_memory("slice-pack", &spec);
            let tensors = expert_tensors(&gguf, 0).unwrap();
            let e = cfg.n_embd;
            let ffe = cfg.n_ff_expert;
            let ne = cfg.n_expert;
            let gate_slice = tensors.gate.1.len() / ne;
            let up_slice = tensors.up.1.len() / ne;
            let down_slice = tensors.down.1.len() / ne;
            for expert in [0usize, ne - 1] {
                let slices = ExpertSliceTensors {
                    gate: &tensors.gate.1[expert * gate_slice..(expert + 1) * gate_slice],
                    up: &tensors.up.1[expert * up_slice..(expert + 1) * up_slice],
                    down: &tensors.down.1[expert * down_slice..(expert + 1) * down_slice],
                    gate_ty: tensors.gate.0.ty,
                    up_ty: tensors.up.0.ty,
                    down_ty: tensors.down.0.ty,
                };
                for fmt in [F32, F16, Q8_0] {
                    let layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
                    let mut full = vec![0xA5u8; layout.slot_bytes as usize];
                    let mut sliced = vec![0x5Au8; layout.slot_bytes as usize];
                    pack_expert(&cfg, fmt, &layout, expert, &tensors, &mut full).unwrap();
                    pack_expert_slices(&cfg, fmt, &layout, expert, &slices, &mut sliced).unwrap();
                    assert_eq!(
                        full, sliced,
                        "packed slice mismatch fmt={fmt:?} expert={expert}"
                    );
                }
            }
            // Raw path (uniform/all-supported Q4_K+Q6_K; F32 has no raw GPU
            // storage and is covered only by the packed loop above).
            let raw_storage = resolve_expert_storage(
                &gguf,
                &cfg,
                crate::config::MoeExpertFormat::Raw,
                GpuWeightFormat::F16,
            );
            let Ok(storage) = raw_storage else {
                continue;
            };
            let layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
            for expert in [0usize, 3] {
                let slices = ExpertSliceTensors {
                    gate: &tensors.gate.1[expert * gate_slice..(expert + 1) * gate_slice],
                    up: &tensors.up.1[expert * up_slice..(expert + 1) * up_slice],
                    down: &tensors.down.1[expert * down_slice..(expert + 1) * down_slice],
                    gate_ty: tensors.gate.0.ty,
                    up_ty: tensors.up.0.ty,
                    down_ty: tensors.down.0.ty,
                };
                let mut full = vec![0xA5u8; layout.slot_bytes as usize];
                let mut sliced = vec![0x5Au8; layout.slot_bytes as usize];
                copy_expert_raw(&cfg, &layout, expert, &tensors, &mut full).unwrap();
                copy_expert_raw_slices(&cfg, &layout, expert, &slices, &mut sliced).unwrap();
                assert_eq!(full, sliced, "raw slice mismatch expert={expert}");
            }
            // Error paths: out-of-range expert, truncated slice, type mismatch,
            // wrong destination size.
            let expert = 0usize;
            let mut dst = vec![0u8; layout.slot_bytes as usize];
            let good = ExpertSliceTensors {
                gate: &tensors.gate.1[..gate_slice],
                up: &tensors.up.1[..up_slice],
                down: &tensors.down.1[..down_slice],
                gate_ty: tensors.gate.0.ty,
                up_ty: tensors.up.0.ty,
                down_ty: tensors.down.0.ty,
            };
            assert!(copy_expert_raw_slices(&cfg, &layout, cfg.n_expert, &good, &mut dst).is_err());
            let bad_type = ExpertSliceTensors {
                gate_ty: GgmlType::F32,
                ..good
            };
            if tensors.gate.0.ty != GgmlType::F32 {
                assert!(
                    copy_expert_raw_slices(&cfg, &layout, expert, &bad_type, &mut dst).is_err()
                );
            }
            let truncated = ExpertSliceTensors {
                gate: &good.gate[..good.gate.len() - 1],
                ..good
            };
            assert!(copy_expert_raw_slices(&cfg, &layout, expert, &truncated, &mut dst).is_err());
            let dst_len = dst.len();
            assert!(
                copy_expert_raw_slices(&cfg, &layout, expert, &good, &mut dst[..dst_len - 4])
                    .is_err()
            );
            let fmt = GpuWeightFormat::F32;
            let pack_layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
            let mut pdst = vec![0u8; pack_layout.slot_bytes as usize];
            let pdst_len = pdst.len();
            assert!(
                pack_expert_slices(&cfg, fmt, &pack_layout, cfg.n_expert, &good, &mut pdst)
                    .is_err()
            );
            assert!(
                pack_expert_slices(&cfg, fmt, &pack_layout, expert, &truncated, &mut pdst).is_err()
            );
            assert!(pack_expert_slices(
                &cfg,
                fmt,
                &pack_layout,
                expert,
                &good,
                &mut pdst[..pdst_len - 4]
            )
            .is_err());
            let _ = (e, ffe);
        }
    }

    #[test]
    fn raw_quant_type_all_is_complete_and_names_match_exhaustively() {
        // Exhaustive match over every RawQuantType variant: adding a variant
        // without updating ALL / name() / ggml() mapping / this test fails to
        // compile or fails the assertions below.
        fn expected(ty: RawQuantType) -> (&'static str, GgmlType) {
            match ty {
                RawQuantType::Q4_K => ("Q4_K", GgmlType::Q4_K),
                RawQuantType::Q5_K => ("Q5_K", GgmlType::Q5_K),
                RawQuantType::Q6_K => ("Q6_K", GgmlType::Q6_K),
                RawQuantType::Q8_0 => ("Q8_0", GgmlType::Q8_0),
                RawQuantType::Q4_0 => ("Q4_0", GgmlType::Q4_0),
                RawQuantType::Q5_0 => ("Q5_0", GgmlType::Q5_0),
                RawQuantType::Q2_K => ("Q2_K", GgmlType::Q2_K),
                RawQuantType::Q3_K => ("Q3_K", GgmlType::Q3_K),
                RawQuantType::IQ2_XXS => ("IQ2_XXS", GgmlType::IQ2_XXS),
                RawQuantType::IQ2_XS => ("IQ2_XS", GgmlType::IQ2_XS),
                RawQuantType::MXFP4 => ("MXFP4", GgmlType::MXFP4),
                RawQuantType::IQ2_S => ("IQ2_S", GgmlType::IQ2_S),
                RawQuantType::IQ4_XS => ("IQ4_XS", GgmlType::IQ4_XS),
                RawQuantType::IQ1_S => ("IQ1_S", GgmlType::IQ1_S),
                RawQuantType::IQ1_M => ("IQ1_M", GgmlType::IQ1_M),
                RawQuantType::Q4_1 => ("Q4_1", GgmlType::Q4_1),
                RawQuantType::Q5_1 => ("Q5_1", GgmlType::Q5_1),
                RawQuantType::Q8_1 => ("Q8_1", GgmlType::Q8_1),
                RawQuantType::Q8_K => ("Q8_K", GgmlType::Q8_K),
                RawQuantType::Q2_0 => ("Q2_0", GgmlType::Q2_0),
                RawQuantType::Q1_0 => ("Q1_0", GgmlType::Q1_0),
                RawQuantType::IQ4_NL => ("IQ4_NL", GgmlType::IQ4_NL),
                RawQuantType::IQ3_XXS => ("IQ3_XXS", GgmlType::IQ3_XXS),
                RawQuantType::IQ3_S => ("IQ3_S", GgmlType::IQ3_S),
                RawQuantType::TQ1_0 => ("TQ1_0", GgmlType::TQ1_0),
                RawQuantType::TQ2_0 => ("TQ2_0", GgmlType::TQ2_0),
                RawQuantType::NVFP4 => ("NVFP4", GgmlType::NVFP4),
                RawQuantType::PTQ1_0 => ("PTQ1_0", GgmlType::PTQ1_0),
            }
        }
        assert_eq!(RawQuantType::ALL.len(), 28);
        for ty in RawQuantType::ALL {
            let (name, ggml) = expected(ty);
            assert_eq!(ty.name(), name, "{ty:?}");
            assert_eq!(ty.to_string(), name, "{ty:?}");
            assert_eq!(ty.ggml(), ggml, "{ty:?}");
            assert_eq!(RawQuantType::from_ggml(ggml), Some(ty), "{ty:?}");
            let occurrences = RawQuantType::ALL.iter().filter(|&&x| x == ty).count();
            assert_eq!(occurrences, 1, "{ty:?} must appear exactly once in ALL");
        }
        let listed: Vec<RawQuantType> = RawQuantType::ALL.to_vec();
        for ty in [
            RawQuantType::Q4_K,
            RawQuantType::Q5_K,
            RawQuantType::Q6_K,
            RawQuantType::Q8_0,
            RawQuantType::Q4_0,
            RawQuantType::Q5_0,
            RawQuantType::Q2_K,
            RawQuantType::Q3_K,
            RawQuantType::IQ2_XXS,
            RawQuantType::IQ2_XS,
            RawQuantType::MXFP4,
            RawQuantType::IQ2_S,
            RawQuantType::IQ4_XS,
            RawQuantType::IQ1_S,
            RawQuantType::IQ1_M,
            RawQuantType::Q4_1,
            RawQuantType::Q5_1,
            RawQuantType::Q8_1,
            RawQuantType::Q8_K,
            RawQuantType::Q2_0,
            RawQuantType::Q1_0,
            RawQuantType::IQ4_NL,
            RawQuantType::IQ3_XXS,
            RawQuantType::IQ3_S,
            RawQuantType::TQ1_0,
            RawQuantType::TQ2_0,
            RawQuantType::NVFP4,
            RawQuantType::PTQ1_0,
        ] {
            assert!(
                listed.contains(&ty),
                "{ty:?} missing from RawQuantType::ALL"
            );
        }
    }

    #[test]
    fn raw_slot_layout_types_row_padding_and_sizes() {
        // All supported raw types are enumerated, map to supported GGML
        // layouts, and match their declared block/value metadata.
        assert_eq!(RawQuantType::ALL.len(), 28);
        for ty in RawQuantType::ALL {
            assert_eq!(RawQuantType::from_ggml(ty.ggml()), Some(ty));
            assert_eq!(ty.block_size(), ty.ggml().block_size());
            assert_eq!(ty.block_bytes(), ty.ggml().type_size());
            assert_eq!(ty.to_string().len() >= 4, true);
        }
        // (gate, down, n_embd, n_ff_expert, n_expert)
        let cases = [
            (RawQuantType::Q4_K, RawQuantType::Q6_K, 256, 256, 4),
            (RawQuantType::Q4_K, RawQuantType::Q4_K, 256, 512, 2),
            (RawQuantType::Q5_K, RawQuantType::Q4_K, 256, 256, 2),
            (RawQuantType::Q6_K, RawQuantType::Q6_K, 256, 256, 2),
            (RawQuantType::Q8_0, RawQuantType::Q8_0, 96, 128, 2),
            (RawQuantType::Q4_0, RawQuantType::Q4_0, 96, 128, 2),
            (RawQuantType::Q5_0, RawQuantType::Q5_0, 96, 128, 2),
            (RawQuantType::Q2_K, RawQuantType::Q2_K, 256, 256, 2),
            (RawQuantType::Q2_K, RawQuantType::Q6_K, 256, 256, 2),
            (RawQuantType::Q3_K, RawQuantType::Q3_K, 256, 256, 2),
            (RawQuantType::IQ2_XXS, RawQuantType::IQ2_XXS, 256, 256, 2),
            (RawQuantType::IQ2_XS, RawQuantType::IQ2_XS, 256, 256, 2),
            (RawQuantType::IQ2_XXS, RawQuantType::IQ2_XS, 256, 256, 2),
            (RawQuantType::MXFP4, RawQuantType::MXFP4, 96, 128, 2),
            (RawQuantType::Q8_0, RawQuantType::MXFP4, 96, 128, 2),
            (RawQuantType::IQ4_XS, RawQuantType::IQ4_XS, 256, 256, 2),
            (RawQuantType::IQ2_S, RawQuantType::IQ2_S, 256, 256, 2),
            (RawQuantType::Q4_K, RawQuantType::IQ4_XS, 256, 256, 2),
            (RawQuantType::IQ2_XXS, RawQuantType::IQ2_S, 256, 256, 2),
            (RawQuantType::IQ1_S, RawQuantType::IQ1_S, 256, 256, 2),
            (RawQuantType::IQ1_M, RawQuantType::IQ1_M, 256, 256, 2),
            (RawQuantType::IQ1_S, RawQuantType::IQ1_M, 256, 256, 2),
            (RawQuantType::Q4_1, RawQuantType::Q4_1, 96, 96, 2),
            (RawQuantType::Q5_1, RawQuantType::Q5_1, 96, 96, 2),
            (RawQuantType::Q8_1, RawQuantType::Q8_1, 96, 96, 2),
            (RawQuantType::IQ4_NL, RawQuantType::IQ4_NL, 96, 96, 2),
            (RawQuantType::Q4_1, RawQuantType::Q5_1, 96, 96, 2),
            (RawQuantType::Q8_K, RawQuantType::Q8_K, 256, 256, 2),
            (RawQuantType::Q2_0, RawQuantType::Q2_0, 256, 256, 2),
            (RawQuantType::Q1_0, RawQuantType::Q1_0, 256, 256, 2),
            (RawQuantType::IQ3_XXS, RawQuantType::IQ3_XXS, 256, 256, 2),
            (RawQuantType::IQ3_S, RawQuantType::IQ3_S, 256, 256, 2),
            (RawQuantType::Q8_K, RawQuantType::IQ4_NL, 256, 256, 2),
            (RawQuantType::Q2_0, RawQuantType::Q1_0, 256, 256, 2),
            (RawQuantType::IQ3_XXS, RawQuantType::IQ3_S, 256, 256, 2),
            (RawQuantType::Q8_K, RawQuantType::Q6_K, 256, 256, 2),
            (RawQuantType::Q4_K, RawQuantType::IQ3_S, 256, 256, 2),
            (RawQuantType::TQ1_0, RawQuantType::TQ1_0, 256, 256, 2),
            (RawQuantType::TQ2_0, RawQuantType::TQ2_0, 256, 256, 2),
            (RawQuantType::NVFP4, RawQuantType::NVFP4, 256, 256, 2),
            (RawQuantType::PTQ1_0, RawQuantType::PTQ1_0, 256, 256, 2),
            (RawQuantType::TQ1_0, RawQuantType::PTQ1_0, 256, 256, 2),
            (RawQuantType::NVFP4, RawQuantType::TQ2_0, 256, 256, 2),
            (RawQuantType::PTQ1_0, RawQuantType::NVFP4, 256, 256, 2),
            (RawQuantType::TQ1_0, RawQuantType::TQ2_0, 256, 256, 2),
            (RawQuantType::PTQ1_0, RawQuantType::NVFP4, 128, 256, 2),
            (RawQuantType::NVFP4, RawQuantType::PTQ1_0, 256, 128, 2),
        ];
        for (g, d, e, ffe, ne) in cases {
            let cfg = test_moe_cfg(e, ffe, ne);
            let kind = RawExpertKind {
                gate_ty: g,
                down_ty: d,
            };
            let storage = ExpertStorageMode::Raw(kind);
            let l = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
            let gate_row_bytes = (e / g.block_size()) * g.block_bytes();
            let down_row_bytes = (ffe / d.block_size()) * d.block_bytes();
            let gate_row_words = gate_row_bytes.div_ceil(4);
            let down_row_words = down_row_bytes.div_ceil(4);
            assert_eq!(l.storage, storage, "{g:?}/{d:?}");
            assert_eq!(l.gate_ty, Some(g));
            assert_eq!(l.down_ty, Some(d));
            assert_eq!(l.row_words_embd as usize, gate_row_words);
            assert_eq!(l.row_words_ff as usize, down_row_words);
            assert_eq!(l.gate_words as usize, ffe * gate_row_words);
            assert_eq!(l.up_words as usize, ffe * gate_row_words);
            assert_eq!(l.down_words as usize, e * down_row_words);
            let expected_words = 2 * ffe * gate_row_words + e * down_row_words;
            assert_eq!(l.slot_words as usize, expected_words);
            assert_eq!(l.slot_bytes, expected_words as u64 * 4);
            // Raw padded slots are smaller than packed f16 for every supported
            // raw type: 1.125-9.125 bits/value (Q8_K 9.125 and Q8_1 9.0 are the
            // widest; all others are <= 6.5625 bits/value).
            let f16 = ExpertSlotLayout::new(&cfg, F16).unwrap();
            assert!(
                l.slot_bytes < f16.slot_bytes,
                "{g:?}/{d:?}: raw {} vs f16 {}",
                l.slot_bytes,
                f16.slot_bytes
            );
        }

        // Q4_K gate/up + Q6_K down at e=ffe=256: gate/up row 144 B = 36
        // words; down row 210 B padded to 53 words (212 B).
        let cfg = test_moe_cfg(256, 256, 4);
        let kind = RawExpertKind {
            gate_ty: RawQuantType::Q4_K,
            down_ty: RawQuantType::Q6_K,
        };
        let raw = ExpertSlotLayout::from_storage(&cfg, ExpertStorageMode::Raw(kind)).unwrap();
        assert_eq!(raw.row_words_embd, 36);
        assert_eq!(raw.row_words_ff, 53);
        assert_eq!(raw.gate_words, 256 * 36);
        assert_eq!(raw.up_words, 256 * 36);
        assert_eq!(raw.down_words, 256 * 53);
        assert_eq!(raw.slot_words, 2 * 256 * 36 + 256 * 53);
        assert_eq!(raw.slot_bytes, 128_000);
        let f16 = ExpertSlotLayout::new(&cfg, F16).unwrap();
        assert_eq!(f16.slot_bytes, 393_216);
        // ~3.07x smaller resident slots and uploads for Q4_K/Q6_K vs f16.
        assert!(raw.slot_bytes * 3 < f16.slot_bytes);

        // Non-4B-aligned rows are rounded up to whole words: Q8_0 e=96 has
        // 3*34=102 raw row bytes -> 26 words (104 B); Q6_K row 210 -> 53 words.
        let cfg = test_moe_cfg(96, 128, 2);
        let q8 = ExpertSlotLayout::from_storage(
            &cfg,
            ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::Q8_0,
                down_ty: RawQuantType::Q8_0,
            }),
        )
        .unwrap();
        assert_eq!(q8.row_words_embd, 26);
        assert_eq!(q8.row_words_ff, 34); // 4*34=136 B = 34 words
        assert_eq!(q8.gate_words, 128 * 26);
        assert_eq!(q8.down_words, 96 * 34);

        // New low-bit raw slot bytes at e=ffe=256 (one 256-value block/row):
        // Q2_K row 84 B -> 21 words, slot 64,512 B vs f16 393,216 B (6.09x);
        // Q3_K row 110 B -> 28 words (112 B), slot 86,016 B (4.57x);
        // IQ2_XXS row 66 B -> 17 words (68 B), slot 52,224 B (7.53x);
        // IQ2_XS row 74 B -> 19 words (76 B), slot 58,368 B (6.74x).
        let cfg = test_moe_cfg(256, 256, 2);
        let f16 = ExpertSlotLayout::new(&cfg, F16).unwrap();
        for (g, d, row_words, slot_bytes) in [
            (RawQuantType::Q2_K, RawQuantType::Q2_K, 21u32, 64_512u64),
            (
                RawQuantType::Q2_K,
                RawQuantType::Q6_K,
                21,
                2 * 256 * 21 * 4 + 256 * 53 * 4,
            ),
            (RawQuantType::Q3_K, RawQuantType::Q3_K, 28, 86_016),
            (RawQuantType::IQ2_XXS, RawQuantType::IQ2_XXS, 17, 52_224),
            (RawQuantType::IQ2_XS, RawQuantType::IQ2_XS, 19, 58_368),
            (RawQuantType::IQ4_XS, RawQuantType::IQ4_XS, 34, 104_448),
            (RawQuantType::IQ2_S, RawQuantType::IQ2_S, 21, 64_512),
            (RawQuantType::IQ1_S, RawQuantType::IQ1_S, 13, 39_936),
            (RawQuantType::IQ1_M, RawQuantType::IQ1_M, 14, 43_008),
            // Batch-2 additions at e=ffe=256 (f16 slot 393,216 B):
            // Q4_1 8x20=160 B=40 words; Q5_1 8x24=192 B=48 words;
            // Q8_1 8x36=288 B=72 words; Q8_K 292 B=73 words (exact);
            // Q2_0 4x18=72 B=18 words; Q1_0 2x18=36 B=9 words;
            // IQ4_NL 8x18=144 B=36 words; IQ3_XXS 98 B -> 25 words;
            // IQ3_S 110 B -> 28 words.
            (RawQuantType::Q4_1, RawQuantType::Q4_1, 40, 122_880),
            (RawQuantType::Q5_1, RawQuantType::Q5_1, 48, 147_456),
            (RawQuantType::Q8_1, RawQuantType::Q8_1, 72, 221_184),
            (RawQuantType::Q8_K, RawQuantType::Q8_K, 73, 224_256),
            (RawQuantType::Q2_0, RawQuantType::Q2_0, 18, 55_296),
            (RawQuantType::Q1_0, RawQuantType::Q1_0, 9, 27_648),
            (RawQuantType::IQ4_NL, RawQuantType::IQ4_NL, 36, 110_592),
            (RawQuantType::IQ3_XXS, RawQuantType::IQ3_XXS, 25, 76_800),
            (RawQuantType::IQ3_S, RawQuantType::IQ3_S, 28, 86_016),
            // Batch-3 additions at e=ffe=256 (f16 slot 393,216 B):
            // TQ1_0 54 B -> 14 words (56 B); TQ2_0 66 B -> 17 words (68 B);
            // NVFP4 4x36=144 B=36 words (exact); PTQ1_0 2x28=56 B=14 words
            // (exact).
            (RawQuantType::TQ1_0, RawQuantType::TQ1_0, 14, 43_008),
            (RawQuantType::TQ2_0, RawQuantType::TQ2_0, 17, 52_224),
            (RawQuantType::NVFP4, RawQuantType::NVFP4, 36, 110_592),
            (RawQuantType::PTQ1_0, RawQuantType::PTQ1_0, 14, 43_008),
            (
                RawQuantType::TQ1_0,
                RawQuantType::PTQ1_0,
                14,
                2 * 256 * 14 * 4 + 256 * 14 * 4,
            ),
            (
                RawQuantType::NVFP4,
                RawQuantType::TQ2_0,
                36,
                2 * 256 * 36 * 4 + 256 * 17 * 4,
            ),
            (
                RawQuantType::PTQ1_0,
                RawQuantType::NVFP4,
                14,
                2 * 256 * 14 * 4 + 256 * 36 * 4,
            ),
            (
                RawQuantType::Q8_K,
                RawQuantType::IQ4_NL,
                73,
                2 * 256 * 73 * 4 + 256 * 36 * 4,
            ),
            (
                RawQuantType::IQ3_XXS,
                RawQuantType::IQ3_S,
                25,
                2 * 256 * 25 * 4 + 256 * 28 * 4,
            ),
        ] {
            let l = ExpertSlotLayout::from_storage(
                &cfg,
                ExpertStorageMode::Raw(RawExpertKind {
                    gate_ty: g,
                    down_ty: d,
                }),
            )
            .unwrap();
            assert_eq!(l.row_words_embd, row_words, "{g:?}/{d:?}");
            assert_eq!(l.slot_bytes, slot_bytes, "{g:?}/{d:?}");
            assert!(l.slot_bytes < f16.slot_bytes, "{g:?}/{d:?}");
        }
        // 32-value MXFP4 block (17 B): e=96/ffe=128 -> gate row 3*17=51 B
        // padded to 13 words (52 B), down row 4*17=68 B = 17 words; slot
        // (2*128*13 + 96*17)*4 = 19,840 B vs f16 73,728 B (3.72x).
        let cfg = test_moe_cfg(96, 128, 2);
        let mxfp4 = ExpertSlotLayout::from_storage(
            &cfg,
            ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::MXFP4,
                down_ty: RawQuantType::MXFP4,
            }),
        )
        .unwrap();
        assert_eq!(mxfp4.row_words_embd, 13);
        assert_eq!(mxfp4.row_words_ff, 17);
        assert_eq!(mxfp4.slot_bytes, 19_840);
        assert_eq!(ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes, 73_728);

        // Batch-2 types: 1/2/3-block rows exercise word padding for every
        // block width: 18 B blocks (IQ4_NL/Q2_0/Q1_0) pad 1 block to 5 words
        // (20 B) and 3 blocks to 14 words (56 B); 20 B (Q4_1), 24 B (Q5_1),
        // 36 B (Q8_1) and 292 B (Q8_K) are exact word multiples; IQ3_XXS 98 B
        // pads 98->25 words (100 B) / 294->74 words (296 B); IQ3_S 110 B pads
        // 110->28 words (112 B) / 330->83 words (332 B).
        for (ty, blocks) in [
            (RawQuantType::Q4_1, [(32usize, 5u32), (64, 10), (96, 15)]),
            (RawQuantType::Q5_1, [(32, 6), (64, 12), (96, 18)]),
            (RawQuantType::Q8_1, [(32, 9), (64, 18), (96, 27)]),
            (RawQuantType::IQ4_NL, [(32, 5), (64, 9), (96, 14)]),
            (RawQuantType::Q2_0, [(64, 5), (128, 9), (192, 14)]),
            (RawQuantType::Q1_0, [(128, 5), (256, 9), (384, 14)]),
            (RawQuantType::Q8_K, [(256, 73), (512, 146), (768, 219)]),
            (RawQuantType::IQ3_XXS, [(256, 25), (512, 49), (768, 74)]),
            (RawQuantType::IQ3_S, [(256, 28), (512, 55), (768, 83)]),
            // Batch-3 types: TQ1_0 54 B/block pads 1->14 w, 2->27 w, 3->41 w;
            // TQ2_0 66 B pads 1->17 w, 2->33 w, 3->50 w; NVFP4 36 B is exact
            // (9/18/27 w); PTQ1_0 28 B is exact (7/14/21 w).
            (RawQuantType::TQ1_0, [(256, 14), (512, 27), (768, 41)]),
            (RawQuantType::TQ2_0, [(256, 17), (512, 33), (768, 50)]),
            (RawQuantType::NVFP4, [(64, 9), (192, 27), (256, 36)]),
            (RawQuantType::PTQ1_0, [(128, 7), (256, 14), (384, 21)]),
        ] {
            for (cols, row_words) in blocks {
                let cfg = test_moe_cfg(cols, cols, 2);
                let l = ExpertSlotLayout::from_storage(
                    &cfg,
                    ExpertStorageMode::Raw(RawExpertKind {
                        gate_ty: ty,
                        down_ty: ty,
                    }),
                )
                .unwrap();
                assert_eq!(l.row_words_embd, row_words, "{ty:?} cols={cols}");
                assert_eq!(l.row_words_ff, row_words, "{ty:?} cols={cols}");
                assert_eq!(
                    l.gate_words as usize,
                    cols * row_words as usize,
                    "{ty:?} cols={cols}"
                );
                assert_eq!(
                    l.slot_words as usize,
                    3 * cols * row_words as usize,
                    "{ty:?} cols={cols}"
                );
                assert_eq!(
                    l.slot_bytes,
                    3 * cols as u64 * row_words as u64 * 4,
                    "{ty:?} cols={cols}"
                );
                // Raw row bytes padded up to the word width: check exact
                // block-byte math against the type's layout constants.
                let nblocks = cols / ty.block_size();
                let row_bytes = nblocks * ty.block_bytes();
                assert_eq!(
                    row_words as usize,
                    row_bytes.div_ceil(4),
                    "{ty:?} cols={cols} row_bytes={row_bytes}"
                );
                let f16 = ExpertSlotLayout::new(&cfg, F16).unwrap();
                assert!(l.slot_bytes < f16.slot_bytes, "{ty:?} cols={cols}");
            }
        }
    }

    #[test]
    fn raw_slot_layout_rejects_unaligned_widths_and_zero_experts() {
        // Gate/up K-quants need n_embd divisible by 256.
        let cfg = test_moe_cfg(64, 128, 4);
        let err = ExpertSlotLayout::from_storage(
            &cfg,
            ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::Q4_K,
                down_ty: RawQuantType::Q8_0,
            }),
        )
        .unwrap_err();
        assert!(err.contains("Q4_K"), "{err}");
        assert!(err.contains("n_embd 64"), "{err}");
        assert!(err.contains("block size 256"), "{err}");
        assert!(err.contains("--moe-expert-format"), "{err}");

        // Down K-quants need n_ff_expert divisible by 256.
        let cfg = test_moe_cfg(256, 64, 4);
        let err = ExpertSlotLayout::from_storage(
            &cfg,
            ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::Q4_K,
                down_ty: RawQuantType::Q6_K,
            }),
        )
        .unwrap_err();
        assert!(err.contains("Q6_K"), "{err}");
        assert!(err.contains("n_ff_expert 64"), "{err}");
        assert!(err.contains("block size 256"), "{err}");

        // All 256-value-block low-bit types reject n_embd=128 (not a
        // multiple of the 256-value block size).
        for ty in [
            RawQuantType::Q2_K,
            RawQuantType::Q3_K,
            RawQuantType::IQ2_XXS,
            RawQuantType::IQ2_XS,
            RawQuantType::IQ2_S,
            RawQuantType::IQ4_XS,
            RawQuantType::IQ1_S,
            RawQuantType::IQ1_M,
            RawQuantType::Q8_K,
            RawQuantType::IQ3_XXS,
            RawQuantType::IQ3_S,
            RawQuantType::TQ1_0,
            RawQuantType::TQ2_0,
        ] {
            let err = ExpertSlotLayout::from_storage(
                &test_moe_cfg(128, 256, 2),
                ExpertStorageMode::Raw(RawExpertKind {
                    gate_ty: ty,
                    down_ty: ty,
                }),
            )
            .unwrap_err();
            assert!(err.contains(ty.name()), "{ty:?}: {err}");
            assert!(err.contains("block size 256"), "{ty:?}: {err}");
        }
        // Batch-2 block widths: Q1_0 128, Q2_0 64, 32-value Q4_1/Q5_1/Q8_1/
        // IQ4_NL. Each rejects an unaligned gate width and an unaligned down
        // width, and accepts a width divisible by its block size.
        for (ty, bad_e, good_e, block_size) in [
            (RawQuantType::Q1_0, 64usize, 128usize, 128usize),
            (RawQuantType::Q2_0, 32, 64, 64),
            (RawQuantType::Q4_1, 48, 64, 32),
            (RawQuantType::Q5_1, 48, 64, 32),
            (RawQuantType::Q8_1, 48, 64, 32),
            (RawQuantType::IQ4_NL, 48, 64, 32),
            // Batch-3 non-256 block widths: NVFP4 64, PTQ1_0 128.
            (RawQuantType::NVFP4, 48, 64, 64),
            (RawQuantType::PTQ1_0, 96, 128, 128),
        ] {
            let err = ExpertSlotLayout::from_storage(
                &test_moe_cfg(bad_e, 256, 2),
                ExpertStorageMode::Raw(RawExpertKind {
                    gate_ty: ty,
                    down_ty: ty,
                }),
            )
            .unwrap_err();
            assert!(err.contains(ty.name()), "{ty:?}: {err}");
            assert!(
                err.contains(&format!("block size {block_size}")),
                "{ty:?}: {err}"
            );
            let err = ExpertSlotLayout::from_storage(
                &test_moe_cfg(256, bad_e, 2),
                ExpertStorageMode::Raw(RawExpertKind {
                    gate_ty: ty,
                    down_ty: ty,
                }),
            )
            .unwrap_err();
            assert!(err.contains("n_ff_expert"), "{ty:?}: {err}");
            assert!(
                err.contains(&format!("block size {block_size}")),
                "{ty:?}: {err}"
            );
            assert!(ExpertSlotLayout::from_storage(
                &test_moe_cfg(good_e, good_e, 2),
                ExpertStorageMode::Raw(RawExpertKind {
                    gate_ty: ty,
                    down_ty: ty,
                }),
            )
            .is_ok());
        }
        // MXFP4 uses 32-value (17-byte) blocks: width 48 is rejected while
        // width 96 is accepted.
        let mxfp4_err = ExpertSlotLayout::from_storage(
            &test_moe_cfg(48, 64, 2),
            ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::MXFP4,
                down_ty: RawQuantType::MXFP4,
            }),
        )
        .unwrap_err();
        assert!(mxfp4_err.contains("MXFP4"), "{mxfp4_err}");
        assert!(mxfp4_err.contains("block size 32"), "{mxfp4_err}");
        assert!(ExpertSlotLayout::from_storage(
            &test_moe_cfg(96, 64, 2),
            ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::MXFP4,
                down_ty: RawQuantType::MXFP4,
            }),
        )
        .is_ok());

        // 32-value blocks accept widths divisible by 32.
        assert!(ExpertSlotLayout::from_storage(
            &test_moe_cfg(64, 96, 2),
            ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::Q8_0,
                down_ty: RawQuantType::Q5_0,
            }),
        )
        .is_ok());

        let cfg = test_moe_cfg(64, 128, 0);
        assert!(ExpertSlotLayout::from_storage(
            &cfg,
            ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::Q8_0,
                down_ty: RawQuantType::Q8_0,
            }),
        )
        .is_err());
    }

    #[test]
    fn resolve_expert_storage_auto_raw_packed_explicit_and_fallbacks() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};

        // Mixed Q4_K gate/up + Q6_K down resolves to raw in Auto/Raw; explicit
        // packed formats force packed storage.
        let spec = TinyMoeSpec::raw_moe("qwen3moe", GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("resolve-raw", &spec);
        let expected_kind = RawExpertKind {
            gate_ty: RawQuantType::Q4_K,
            down_ty: RawQuantType::Q6_K,
        };
        assert_eq!(
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, F16).unwrap(),
            ExpertStorageMode::Raw(expected_kind)
        );
        assert_eq!(
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, F16).unwrap(),
            ExpertStorageMode::Raw(expected_kind)
        );
        for (requested, fmt) in [
            (MoeExpertFormat::F16, GpuWeightFormat::F16),
            (MoeExpertFormat::F32, GpuWeightFormat::F32),
            (MoeExpertFormat::Q8_0, GpuWeightFormat::Q8_0),
        ] {
            assert_eq!(
                resolve_expert_storage(&gguf, &cfg, requested, GpuWeightFormat::F16).unwrap(),
                ExpertStorageMode::Packed(fmt)
            );
        }

        // Every supported raw type (all 28 variants, including the nine
        // low-bit, nine batch-2 and four batch-3 types) resolves to raw
        // storage in both Auto and explicit Raw modes.
        for raw_ty in RawQuantType::ALL {
            let ty = raw_ty.ggml();
            let spec = TinyMoeSpec::raw_moe("qwen3moe", ty, ty, ty);
            let (gguf, cfg) = write_tiny_moe_model_in_memory("resolve-ty", &spec);
            let want = ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: raw_ty,
                down_ty: raw_ty,
            });
            assert_eq!(
                resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, F16).unwrap(),
                want,
                "Auto {raw_ty:?}"
            );
            assert_eq!(
                resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, F16).unwrap(),
                want,
                "Raw {raw_ty:?}"
            );
        }

        // F32 source experts are unsupported raw: Auto falls back to packed
        // `--gpu-weights`; explicit Raw errors clearly.
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("resolve-f32", &spec);
        assert_eq!(
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, F16).unwrap(),
            ExpertStorageMode::Packed(F16)
        );
        assert_eq!(
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, Q8_0).unwrap(),
            ExpertStorageMode::Packed(Q8_0)
        );
        let err = resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--moe-expert-format raw"), "{err}");
        assert!(err.contains("unsupported raw GGML type"), "{err}");
        assert!(err.contains("F32"), "{err}");
        let listed = err
            .split_once("supported raw types:")
            .map(|(_, tail)| tail)
            .unwrap_or_else(|| panic!("missing supported raw types list: {err}"));
        for ty in RawQuantType::ALL {
            assert!(
                listed.contains(ty.name()),
                "{ty:?} missing from raw error: {err}"
            );
        }
        // Explicitly cover the low-bit, batch-2 and batch-3 names.
        assert!(err.contains("Q4_K"), "{err}");
        assert!(err.contains("Q6_K"), "{err}");
        assert!(err.contains("IQ2_XXS"), "{err}");
        assert!(err.contains("IQ1_M"), "{err}");
        assert!(err.contains("MXFP4"), "{err}");
        assert!(err.contains("Q4_1"), "{err}");
        assert!(err.contains("Q5_1"), "{err}");
        assert!(err.contains("Q8_1"), "{err}");
        assert!(err.contains("Q8_K"), "{err}");
        assert!(err.contains("Q2_0"), "{err}");
        assert!(err.contains("Q1_0"), "{err}");
        assert!(err.contains("IQ4_NL"), "{err}");
        assert!(err.contains("IQ3_XXS"), "{err}");
        assert!(err.contains("IQ3_S"), "{err}");
        assert!(err.contains("TQ1_0"), "{err}");
        assert!(err.contains("TQ2_0"), "{err}");
        assert!(err.contains("NVFP4"), "{err}");
        assert!(err.contains("PTQ1_0"), "{err}");

        // Gate/up type mismatch: Auto falls back; Raw explains the mismatch.
        let spec = TinyMoeSpec::raw_moe("qwen3moe", GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("resolve-gateup", &spec);
        assert_eq!(
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, F16).unwrap(),
            ExpertStorageMode::Packed(F16)
        );
        let err = resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("gate/up raw types differ"), "{err}");
        assert!(err.contains("Q4_K") && err.contains("Q5_K"), "{err}");

        // Unsupported down type (F32) falls back in Auto, errors in Raw.
        let spec = TinyMoeSpec::raw_moe("qwen3moe", GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("resolve-down", &spec);
        assert_eq!(
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, F16).unwrap(),
            ExpertStorageMode::Packed(F16)
        );
        let err = resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("ffn_down_exps.weight"), "{err}");
        assert!(err.contains("F32"), "{err}");

        // Width not block-aligned (e=64 with Q4_K gates) falls back in Auto;
        // explicit Raw names the block-size requirement.
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32).with_expert_types(
            GgmlType::Q4_K,
            GgmlType::Q4_K,
            GgmlType::Q8_0,
        );
        let (gguf, cfg) = write_tiny_moe_model_in_memory("resolve-width", &spec);
        assert_eq!(
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, F16).unwrap(),
            ExpertStorageMode::Packed(F16)
        );
        let err = resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Q4_K"), "{err}");
        assert!(err.contains("block size 256"), "{err}");
        assert!(err.contains("n_embd 64"), "{err}");

        // Per-layer mixed raw types (layer 1 down differs): Auto falls back to
        // packed; explicit raw names the layer mismatch clearly.
        let spec = TinyMoeSpec::raw_moe_with_dims(
            "qwen3moe",
            GgmlType::Q4_K,
            GgmlType::Q4_K,
            GgmlType::Q4_K,
            512,
            768,
        )
        .with_layer_expert_types(1, GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("resolve-layer-mix", &spec);
        assert_eq!(
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, F16).unwrap(),
            ExpertStorageMode::Packed(F16)
        );
        assert_eq!(
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, F32).unwrap(),
            ExpertStorageMode::Packed(F32)
        );
        let err = resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("layer 1 raw expert types"), "{err}");
        assert!(err.contains("differ from layer 0"), "{err}");
        assert!(err.contains("Q4_K/Q6_K"), "{err}");
        assert!(err.contains("Q4_K/Q4_K"), "{err}");
        assert!(err.contains("uniform types across all layers"), "{err}");
    }

    #[test]
    fn raw_moe_k_dims_include_up_type() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};

        // Only `up` is a K-quant (Q4_K block size 256): `raw_moe` must select
        // the K-aligned geometry even though gate/down are 32-value Q8_0
        // blocks. The fixture is invalid for raw storage (gate/up type
        // mismatch), but it must build and report a clear resolution error
        // instead of failing tensor encoding with non-256-multiple rows.
        let spec = TinyMoeSpec::raw_moe("qwen3moe", GgmlType::Q8_0, GgmlType::Q4_K, GgmlType::Q8_0);
        assert_eq!(spec.n_embd, 256);
        assert_eq!(spec.n_ff_expert, 256);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("resolve-up-k-dims", &spec);
        assert_eq!(cfg.n_embd % GgmlType::Q4_K.block_size(), 0);
        assert_eq!(cfg.n_ff_expert % GgmlType::Q4_K.block_size(), 0);
        assert_eq!(
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, F16).unwrap(),
            ExpertStorageMode::Packed(F16)
        );
        let err = resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("gate/up raw types differ"), "{err}");
        assert!(err.contains("Q8_0") && err.contains("Q4_K"), "{err}");
    }

    #[test]
    fn raw_copy_expert_copies_exact_gguf_rows_and_zeroes_padding() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};

        // (gate, up, down, n_embd, n_ff_expert): K-quants use multi-block rows
        // (e=512 -> 2 blocks, ffe=768 -> 3 blocks; Q6_K down row 630 B -> 158
        // words); 32-value blocks use e=ffe=96 so rows need end padding
        // (Q8_0 102->104, Q4_0 54->56, Q5_0 66->68 bytes).
        let cases = [
            (GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K, 512, 768),
            (GgmlType::Q5_K, GgmlType::Q5_K, GgmlType::Q4_K, 512, 768),
            (GgmlType::Q6_K, GgmlType::Q6_K, GgmlType::Q6_K, 512, 768),
            (GgmlType::Q8_0, GgmlType::Q8_0, GgmlType::Q8_0, 96, 96),
            (GgmlType::Q4_0, GgmlType::Q4_0, GgmlType::Q4_0, 96, 96),
            (GgmlType::Q5_0, GgmlType::Q5_0, GgmlType::Q5_0, 96, 96),
            (GgmlType::Q2_K, GgmlType::Q2_K, GgmlType::Q2_K, 512, 768),
            (GgmlType::Q2_K, GgmlType::Q2_K, GgmlType::Q6_K, 512, 768),
            (GgmlType::Q3_K, GgmlType::Q3_K, GgmlType::Q3_K, 512, 768),
            (
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_XXS,
                512,
                768,
            ),
            (
                GgmlType::IQ2_XS,
                GgmlType::IQ2_XS,
                GgmlType::IQ2_XS,
                512,
                768,
            ),
            (
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_XS,
                512,
                768,
            ),
            (GgmlType::MXFP4, GgmlType::MXFP4, GgmlType::MXFP4, 96, 96),
            (GgmlType::Q8_0, GgmlType::Q8_0, GgmlType::MXFP4, 96, 96),
            (
                GgmlType::IQ4_XS,
                GgmlType::IQ4_XS,
                GgmlType::IQ4_XS,
                512,
                768,
            ),
            (GgmlType::IQ2_S, GgmlType::IQ2_S, GgmlType::IQ2_S, 512, 768),
            (GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::IQ4_XS, 512, 768),
            (
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_S,
                512,
                768,
            ),
            (GgmlType::IQ1_S, GgmlType::IQ1_S, GgmlType::IQ1_S, 512, 768),
            (GgmlType::IQ1_M, GgmlType::IQ1_M, GgmlType::IQ1_M, 512, 768),
            (GgmlType::IQ1_S, GgmlType::IQ1_S, GgmlType::IQ1_M, 512, 768),
            // Batch-2 types: 32-value blocks at e=ffe=96 (Q4_1 60 B=15 w,
            // Q5_1 72 B=18 w, Q8_1 108 B=27 w, IQ4_NL 54 B -> 14 w with 2 B
            // padding) and 64/128/256-value blocks at e=512/ffe=768 (Q2_0
            // 8/12 blocks, Q1_0 4/6 blocks, Q8_K 2/3 blocks = 584/876 B,
            // IQ3_XXS 2/3 blocks = 196 B=49 w / 294 B -> 74 w, IQ3_S 2/3
            // blocks = 220 B=55 w / 330 B -> 83 w).
            (GgmlType::Q4_1, GgmlType::Q4_1, GgmlType::Q4_1, 96, 96),
            (GgmlType::Q5_1, GgmlType::Q5_1, GgmlType::Q5_1, 96, 96),
            (GgmlType::Q8_1, GgmlType::Q8_1, GgmlType::Q8_1, 96, 96),
            (GgmlType::IQ4_NL, GgmlType::IQ4_NL, GgmlType::IQ4_NL, 96, 96),
            (GgmlType::Q4_1, GgmlType::Q4_1, GgmlType::Q5_1, 96, 96),
            (GgmlType::Q8_K, GgmlType::Q8_K, GgmlType::Q8_K, 512, 768),
            (GgmlType::Q2_0, GgmlType::Q2_0, GgmlType::Q2_0, 512, 768),
            (GgmlType::Q1_0, GgmlType::Q1_0, GgmlType::Q1_0, 512, 768),
            (GgmlType::Q2_0, GgmlType::Q2_0, GgmlType::Q1_0, 512, 768),
            (
                GgmlType::IQ3_XXS,
                GgmlType::IQ3_XXS,
                GgmlType::IQ3_XXS,
                512,
                768,
            ),
            (GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ3_S, 512, 768),
            (
                GgmlType::IQ3_XXS,
                GgmlType::IQ3_XXS,
                GgmlType::IQ3_S,
                512,
                768,
            ),
            (GgmlType::Q8_K, GgmlType::Q8_K, GgmlType::IQ4_NL, 512, 768),
            // Batch-3 types: TQ1_0 (54 B/block), TQ2_0 (66 B/block), NVFP4
            // (36 B/64-value block), PTQ1_0 (28 B/128-value block); multi-block
            // rows at e=512/ffe=768 plus odd-block padded rows (TQ1_0/TQ2_0 1
            // block 54->14 w / 66->17 w and 3 blocks 162->41 w / 198->50 w).
            (GgmlType::TQ1_0, GgmlType::TQ1_0, GgmlType::TQ1_0, 512, 768),
            (GgmlType::TQ2_0, GgmlType::TQ2_0, GgmlType::TQ2_0, 512, 768),
            (GgmlType::NVFP4, GgmlType::NVFP4, GgmlType::NVFP4, 512, 768),
            (
                GgmlType::PTQ1_0,
                GgmlType::PTQ1_0,
                GgmlType::PTQ1_0,
                512,
                768,
            ),
            (GgmlType::TQ1_0, GgmlType::TQ1_0, GgmlType::PTQ1_0, 512, 768),
            (GgmlType::NVFP4, GgmlType::NVFP4, GgmlType::TQ2_0, 512, 768),
            (
                GgmlType::PTQ1_0,
                GgmlType::PTQ1_0,
                GgmlType::NVFP4,
                512,
                768,
            ),
            (GgmlType::TQ1_0, GgmlType::TQ1_0, GgmlType::TQ1_0, 768, 768),
            (GgmlType::TQ2_0, GgmlType::TQ2_0, GgmlType::TQ2_0, 768, 768),
            (GgmlType::TQ1_0, GgmlType::TQ1_0, GgmlType::TQ2_0, 256, 256),
            (GgmlType::NVFP4, GgmlType::NVFP4, GgmlType::NVFP4, 192, 192),
            (
                GgmlType::PTQ1_0,
                GgmlType::PTQ1_0,
                GgmlType::PTQ1_0,
                128,
                128,
            ),
            (GgmlType::NVFP4, GgmlType::NVFP4, GgmlType::PTQ1_0, 192, 128),
        ];
        for (gate_ty, up_ty, down_ty, e_dim, ffe_dim) in cases {
            let spec =
                TinyMoeSpec::raw_moe_with_dims("qwen3moe", gate_ty, up_ty, down_ty, e_dim, ffe_dim);
            let (gguf, cfg) = write_tiny_moe_model_in_memory("raw-copy", &spec);
            let kind = RawExpertKind {
                gate_ty: RawQuantType::from_ggml(gate_ty).unwrap(),
                down_ty: RawQuantType::from_ggml(down_ty).unwrap(),
            };
            let layout =
                ExpertSlotLayout::from_storage(&cfg, ExpertStorageMode::Raw(kind)).unwrap();
            let e = cfg.n_embd;
            let ffe = cfg.n_ff_expert;
            let ne = cfg.n_expert;
            let gate_row_bytes = (e / kind.gate_ty.block_size()) * kind.gate_ty.block_bytes();
            let down_row_bytes = (ffe / kind.down_ty.block_size()) * kind.down_ty.block_bytes();
            if gate_ty == GgmlType::Q6_K && down_ty == GgmlType::Q6_K {
                // e=512 gate row: 2 blocks * 210 = 420 B = 105 words; ffe=768
                // down row: 3 blocks * 210 = 630 B -> 158 words (2 B padding).
                assert_eq!((gate_row_bytes, down_row_bytes), (420, 630));
                assert_eq!((layout.row_words_embd, layout.row_words_ff), (105, 158));
            }
            if gate_ty == GgmlType::Q8_0 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (102, 26));
            }
            if gate_ty == GgmlType::Q4_0 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (54, 14));
            }
            if gate_ty == GgmlType::Q5_0 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (66, 17));
            }
            if gate_ty == GgmlType::Q4_1 && e_dim == 96 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (60, 15));
            }
            if gate_ty == GgmlType::Q5_1 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (72, 18));
            }
            if gate_ty == GgmlType::Q8_1 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (108, 27));
            }
            if gate_ty == GgmlType::IQ4_NL && e_dim == 96 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (54, 14));
            }
            if gate_ty == GgmlType::Q8_K {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (584, 146));
                if down_ty == GgmlType::Q8_K {
                    assert_eq!((down_row_bytes, layout.row_words_ff), (876, 219));
                } else {
                    assert_eq!((down_row_bytes, layout.row_words_ff), (432, 108));
                }
            }
            if gate_ty == GgmlType::Q2_0 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (144, 36));
                assert_eq!(
                    (down_row_bytes, layout.row_words_ff),
                    if down_ty == GgmlType::Q2_0 {
                        (216, 54)
                    } else {
                        (108, 27)
                    }
                );
            }
            if gate_ty == GgmlType::Q1_0 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (72, 18));
                assert_eq!((down_row_bytes, layout.row_words_ff), (108, 27));
            }
            if gate_ty == GgmlType::IQ3_XXS {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (196, 49));
                assert_eq!(
                    (down_row_bytes, layout.row_words_ff),
                    if down_ty == GgmlType::IQ3_XXS {
                        (294, 74)
                    } else {
                        (330, 83)
                    }
                );
            }
            if gate_ty == GgmlType::IQ3_S {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (220, 55));
                assert_eq!((down_row_bytes, layout.row_words_ff), (330, 83));
            }
            if gate_ty == GgmlType::TQ1_0 && e_dim == 512 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (108, 27));
            }
            if gate_ty == GgmlType::TQ1_0 && e_dim == 768 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (162, 41));
            }
            if gate_ty == GgmlType::TQ1_0 && e_dim == 256 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (54, 14));
            }
            if gate_ty == GgmlType::TQ2_0 && e_dim == 768 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (198, 50));
            }
            if down_ty == GgmlType::TQ2_0 && ffe_dim == 768 {
                assert_eq!((down_row_bytes, layout.row_words_ff), (198, 50));
            }
            if down_ty == GgmlType::TQ2_0 && ffe_dim == 256 {
                assert_eq!((down_row_bytes, layout.row_words_ff), (66, 17));
            }
            if gate_ty == GgmlType::NVFP4 && e_dim == 512 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (288, 72));
            }
            if gate_ty == GgmlType::NVFP4 && e_dim == 192 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (108, 27));
            }
            if down_ty == GgmlType::NVFP4 && ffe_dim == 768 {
                assert_eq!((down_row_bytes, layout.row_words_ff), (432, 108));
            }
            if down_ty == GgmlType::NVFP4 && ffe_dim == 128 {
                assert_eq!((down_row_bytes, layout.row_words_ff), (28, 7));
            }
            if gate_ty == GgmlType::PTQ1_0 && e_dim == 512 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (112, 28));
            }
            if gate_ty == GgmlType::PTQ1_0 && e_dim == 128 {
                assert_eq!((gate_row_bytes, layout.row_words_embd), (28, 7));
            }
            if down_ty == GgmlType::PTQ1_0 && ffe_dim == 768 {
                assert_eq!((down_row_bytes, layout.row_words_ff), (168, 42));
            }
            if down_ty == GgmlType::PTQ1_0 && ffe_dim == 128 {
                assert_eq!((down_row_bytes, layout.row_words_ff), (28, 7));
            }
            let gate_stride = layout.row_words_embd as usize * 4;
            let down_stride = layout.row_words_ff as usize * 4;
            let gate_base = 0usize;
            let up_base = layout.gate_words as usize * 4;
            let down_base = (layout.gate_words as usize + layout.up_words as usize) * 4;
            for expert in [0usize, ne - 1] {
                let tensors = expert_tensors(&gguf, 0).unwrap();
                let mut dst = vec![0xAAu8; layout.slot_bytes as usize];
                copy_expert_raw(&cfg, &layout, expert, &tensors, &mut dst).unwrap();
                // Gate rows equal exact source slices; word padding is zeroed.
                for r in 0..ffe {
                    let src_row = expert * ffe + r;
                    let src = &tensors.gate.1[src_row * gate_row_bytes..][..gate_row_bytes];
                    let d0 = gate_base + r * gate_stride;
                    assert_eq!(
                        &dst[d0..d0 + gate_row_bytes],
                        src,
                        "{gate_ty:?} gate row {r}"
                    );
                    assert!(
                        dst[d0 + gate_row_bytes..d0 + gate_stride]
                            .iter()
                            .all(|&b| b == 0),
                        "{gate_ty:?} gate padding not zeroed"
                    );
                    let src_up = &tensors.up.1[src_row * gate_row_bytes..][..gate_row_bytes];
                    let u0 = up_base + r * gate_stride;
                    assert_eq!(&dst[u0..u0 + gate_row_bytes], src_up, "up row {r}");
                    assert!(dst[u0 + gate_row_bytes..u0 + gate_stride]
                        .iter()
                        .all(|&b| b == 0));
                }
                for r in 0..e {
                    let src_row = expert * e + r;
                    let src = &tensors.down.1[src_row * down_row_bytes..][..down_row_bytes];
                    let d0 = down_base + r * down_stride;
                    assert_eq!(
                        &dst[d0..d0 + down_row_bytes],
                        src,
                        "{down_ty:?} down row {r}"
                    );
                    assert!(dst[d0 + down_row_bytes..d0 + down_stride]
                        .iter()
                        .all(|&b| b == 0));
                }
                // No bytes outside the three regions were touched.
                assert_eq!(dst.len(), down_base + e * down_stride);
            }

            // Errors: out-of-range expert, wrong destination size, packed layout.
            let tensors = expert_tensors(&gguf, 0).unwrap();
            let mut dst = vec![0u8; layout.slot_bytes as usize];
            assert!(copy_expert_raw(&cfg, &layout, ne, &tensors, &mut dst).is_err());
            let mut short = vec![0u8; dst.len() - 4];
            assert!(copy_expert_raw(&cfg, &layout, 0, &tensors, &mut short).is_err());
            let packed = ExpertSlotLayout::new(&cfg, F16).unwrap();
            let mut pdst = vec![0u8; packed.slot_bytes as usize];
            let err = copy_expert_raw(&cfg, &packed, 0, &tensors, &mut pdst).unwrap_err();
            assert!(err.to_string().contains("raw ExpertSlotLayout"), "{err}");
        }

        // Pure Q6_K at e=ffe=768: gate/up rows are 3 blocks * 210 = 630 B ->
        // 158 words (2 B zero padding), same for down rows.
        let mut spec = TinyMoeSpec::raw_moe_with_dims(
            "qwen3moe",
            GgmlType::Q6_K,
            GgmlType::Q6_K,
            GgmlType::Q6_K,
            768,
            768,
        )
        .with_handcrafted_raw_blocks();
        spec.n_layer = 1;
        spec.n_expert = 1;
        spec.n_expert_used = 1;
        let (gguf, cfg) = write_tiny_moe_model_in_memory("raw-copy-q6k-768", &spec);
        let kind = RawExpertKind {
            gate_ty: RawQuantType::Q6_K,
            down_ty: RawQuantType::Q6_K,
        };
        let layout = ExpertSlotLayout::from_storage(&cfg, ExpertStorageMode::Raw(kind)).unwrap();
        assert_eq!(layout.row_words_embd, 158);
        assert_eq!(layout.row_words_ff, 158);
        let tensors = expert_tensors(&gguf, 0).unwrap();
        let mut dst = vec![0xAAu8; layout.slot_bytes as usize];
        copy_expert_raw(&cfg, &layout, 0, &tensors, &mut dst).unwrap();
        let stride = 158 * 4;
        for r in 0..cfg.n_ff_expert {
            let src = &tensors.gate.1[r * 630..(r + 1) * 630];
            let d0 = r * stride;
            assert_eq!(&dst[d0..d0 + 630], src, "Q6_K e=768 gate row {r}");
            assert!(dst[d0 + 630..d0 + stride].iter().all(|&b| b == 0));
        }
        let up_base = layout.gate_words as usize * 4;
        let down_base = (layout.gate_words as usize + layout.up_words as usize) * 4;
        for r in 0..cfg.n_embd {
            let src = &tensors.down.1[r * 630..(r + 1) * 630];
            let d0 = down_base + r * stride;
            assert_eq!(&dst[d0..d0 + 630], src, "Q6_K ffe=768 down row {r}");
            assert!(dst[d0 + 630..d0 + stride].iter().all(|&b| b == 0));
        }
        let up_src = &tensors.up.1[..630];
        assert_eq!(&dst[up_base..up_base + 630], up_src);
        assert!(dst[up_base + 630..up_base + stride].iter().all(|&b| b == 0));
    }

    #[test]
    fn raw_copy_expert_rejects_malformed_metadata_and_row_widths() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};

        let spec = TinyMoeSpec::raw_moe_with_dims(
            "qwen3moe",
            GgmlType::Q4_K,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            512,
            768,
        );
        let (gguf, cfg) = write_tiny_moe_model_in_memory("raw-bad-meta", &spec);
        let kind = RawExpertKind {
            gate_ty: RawQuantType::Q4_K,
            down_ty: RawQuantType::Q6_K,
        };
        let layout = ExpertSlotLayout::from_storage(&cfg, ExpertStorageMode::Raw(kind)).unwrap();
        let tensors = expert_tensors(&gguf, 0).unwrap();
        let mut dst = vec![0u8; layout.slot_bytes as usize];

        // Wrong tensor dims -> Inference with shape diagnostics.
        let mut info = tensors.gate.0.clone();
        info.dims[0] -= 1;
        let bad = ExpertTensors {
            gate: (&info, tensors.gate.1),
            up: tensors.up,
            down: tensors.down,
        };
        let err = copy_expert_raw(&cfg, &layout, 0, &bad, &mut dst).unwrap_err();
        assert!(matches!(err, EngineError::Inference(_)), "{err}");
        assert!(err.to_string().contains("shape"), "{err}");
        assert!(err.to_string().contains("expected"), "{err}");

        // Wrong GGML type.
        let mut info = tensors.up.0.clone();
        info.ty = GgmlType::F32;
        let bad = ExpertTensors {
            gate: tensors.gate,
            up: (&info, tensors.up.1),
            down: tensors.down,
        };
        let err = copy_expert_raw(&cfg, &layout, 0, &bad, &mut dst).unwrap_err();
        assert!(matches!(err, EngineError::Inference(_)), "{err}");
        assert!(err.to_string().contains("GGML type"), "{err}");
        assert!(err.to_string().contains("F32"), "{err}");

        // Wrong metadata byte length.
        let mut info = tensors.down.0.clone();
        info.byte_len -= 1;
        let bad = ExpertTensors {
            gate: tensors.gate,
            up: tensors.up,
            down: (&info, tensors.down.1),
        };
        let err = copy_expert_raw(&cfg, &layout, 0, &bad, &mut dst).unwrap_err();
        assert!(matches!(err, EngineError::Inference(_)), "{err}");
        assert!(err.to_string().contains("expected"), "{err}");
        assert!(err.to_string().contains("bytes"), "{err}");

        // Source slice shorter than metadata/tensor expectation.
        let short = &tensors.gate.1[..tensors.gate.1.len() - 1];
        let bad = ExpertTensors {
            gate: (tensors.gate.0, short),
            up: tensors.up,
            down: tensors.down,
        };
        let err = copy_expert_raw(&cfg, &layout, 0, &bad, &mut dst).unwrap_err();
        assert!(matches!(err, EngineError::Inference(_)), "{err}");
        assert!(err.to_string().contains("expected"), "{err}");

        // Expert index out of range and destination size mismatch.
        let err = copy_expert_raw(&cfg, &layout, cfg.n_expert, &tensors, &mut dst).unwrap_err();
        assert!(matches!(err, EngineError::Inference(_)), "{err}");
        assert!(err.to_string().contains("out of range"), "{err}");
        let mut short_dst = vec![0u8; layout.slot_bytes as usize - 1];
        let err = copy_expert_raw(&cfg, &layout, 0, &tensors, &mut short_dst).unwrap_err();
        assert!(matches!(err, EngineError::Inference(_)), "{err}");
        assert!(err.to_string().contains("expected"), "{err}");

        // Row width not a multiple of the block size (direct reader validation
        // because the layout/planner rejects misaligned widths earlier).
        let info = TensorInfo {
            name: "bad-width".into(),
            dims: vec![250, 256, 4],
            ty: GgmlType::Q4_K,
            offset: 0,
            numel: 250 * 256 * 4,
            byte_len: 0,
        };
        let err =
            match RawTensorReader::new("bad-width", &info, &[], RawQuantType::Q4_K, 250, 256, 4) {
                Ok(_) => panic!("misaligned raw row width unexpectedly accepted"),
                Err(e) => e,
            };
        assert!(matches!(err, EngineError::Inference(_)), "{err}");
        assert!(err.to_string().contains("not a multiple of"), "{err}");
        assert!(err.to_string().contains("block size 256"), "{err}");
    }

    #[test]
    fn raw_plan_expert_cache_uses_smaller_slots_and_reports_storage_stats() {
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
        let (gguf, cfg) = write_tiny_moe_model_in_memory(
            "raw-plan",
            &TinyMoeSpec::raw_moe("qwen3moe", GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K),
        );
        let kind = RawExpertKind {
            gate_ty: RawQuantType::Q4_K,
            down_ty: RawQuantType::Q6_K,
        };
        let storage = ExpertStorageMode::Raw(kind);
        let raw_layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
        let f16_layout = ExpertSlotLayout::new(&cfg, F16).unwrap();
        assert_eq!(raw_layout.slot_bytes, 128_000);
        assert_eq!(f16_layout.slot_bytes, 393_216);

        let budget = 3 * f16_layout.slot_bytes;
        let limits = huge_limits();
        let packed_plan = plan_expert_cache(&cfg, F16, cfg.n_layer, budget, limits).unwrap();
        let raw_plan =
            plan_expert_cache_storage(&cfg, storage, cfg.n_layer, budget, limits).unwrap();
        assert_eq!(packed_plan.total_slots, 3);
        // Raw slots (128000 B) fit 8 keys (keyspace cap; floor budget/slot=9).
        let keys = (cfg.n_layer * cfg.n_expert) as u32;
        assert_eq!(keys, 8);
        assert_eq!(raw_plan.total_slots, keys);
        assert!(raw_plan.layout.slot_bytes < packed_plan.layout.slot_bytes);
        assert!(raw_plan.total_bytes <= budget);
        assert_eq!(raw_plan.layout.storage, storage);
        assert_eq!(raw_plan.layout, raw_layout);
        assert_eq!(raw_plan.total_bytes, keys as u64 * raw_layout.slot_bytes);

        let stats = ExpertCache::new(raw_plan.clone()).stats();
        assert_eq!(stats.storage.as_deref(), Some("raw"));
        assert_eq!(stats.expert_format.as_deref(), Some("Q4_K/Q6_K"));
        assert_eq!(stats.gate_type.as_deref(), Some("Q4_K"));
        assert_eq!(stats.down_type.as_deref(), Some("Q6_K"));
        assert_eq!(stats.slot_bytes, Some(raw_layout.slot_bytes));
        let packed_stats = ExpertCache::new(packed_plan).stats();
        assert_eq!(packed_stats.storage.as_deref(), Some("packed"));
        assert_eq!(packed_stats.expert_format.as_deref(), Some("f16"));
        assert_eq!(packed_stats.gate_type, None);
        assert_eq!(packed_stats.down_type, None);
        assert_eq!(packed_stats.slot_bytes, Some(f16_layout.slot_bytes));
        let _ = gguf;
    }

    #[test]
    fn plan_expert_cache_layer_aligned_complete_and_fallback() {
        let base = cfg_e64_ff128_ne8();
        let cfg = ModelConfig {
            n_layer: 5,
            n_expert: 4,
            n_expert_used: 2,
            ..base.clone()
        };
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        let keys = (cfg.n_layer * cfg.n_expert) as u64;
        assert_eq!(keys, 20);
        // 8 slots/shard -> at most 2 layers (8 experts) per shard.
        let cap_slots = 8u64;
        let limits = MoePoolLimits {
            max_buffer_size: cap_slots * slot,
            max_storage_binding_size: cap_slots * slot,
        };
        let plan = plan_expert_cache(&cfg, F16, cfg.n_layer, keys * slot, limits).unwrap();
        assert!(plan.layer_aligned);
        assert_eq!(plan.shards, 3);
        assert_eq!(plan.shard_slots, vec![8, 8, 4]);
        assert_eq!(plan.total_slots, 20);
        assert_eq!(plan.keys, 20);
        assert_eq!(plan.total_bytes, 20 * slot);
        assert_eq!(
            plan.layer_blocks,
            vec![
                MoeLayerBlock {
                    shard: 0,
                    local_base: 0
                },
                MoeLayerBlock {
                    shard: 0,
                    local_base: 4
                },
                MoeLayerBlock {
                    shard: 1,
                    local_base: 0
                },
                MoeLayerBlock {
                    shard: 1,
                    local_base: 4
                },
                MoeLayerBlock {
                    shard: 2,
                    local_base: 0
                },
            ]
        );
        // Global slot index == key; each layer's experts are contiguous in
        // its shard block starting at layer_blocks[l].
        for l in 0..cfg.n_layer {
            let block = plan.layer_blocks[l];
            for e in 0..cfg.n_expert as u32 {
                let key = l as u32 * cfg.n_expert as u32 + e;
                let loc = plan.slot_location(key);
                assert_eq!(
                    loc,
                    MoeSlot {
                        shard: block.shard,
                        local: block.local_base + e
                    },
                    "layer {l} expert {e}"
                );
            }
        }
        // Verify every shard holds only whole contiguous layers.
        let mut start = 0u32;
        for (shard_idx, &count) in plan.shard_slots.iter().enumerate() {
            assert!(count <= cap_slots as u32);
            for l in 0..cfg.n_layer {
                let b = plan.layer_blocks[l];
                let first = (l as u32) * cfg.n_expert as u32;
                if b.shard == shard_idx as u32 {
                    assert_eq!(b.local_base, first - start);
                }
            }
            start += count;
        }

        // Partial cache (one slot short) cannot use the complete fast path:
        // equal split with layer_aligned=false, empty layer blocks.
        let partial = plan_expert_cache(&cfg, F16, cfg.n_layer, 19 * slot, limits).unwrap();
        assert!(!partial.layer_aligned);
        assert!(partial.layer_blocks.is_empty());
        assert_eq!(partial.total_slots, 19);
        assert_eq!(partial.shards, 3);
        assert_eq!(partial.shard_slots, vec![7, 6, 6]);

        // cap_per_shard < n_expert fails eligibility even with all keys:
        // fall back to exact equal-shard distribution.
        let narrow_limits = MoePoolLimits {
            max_buffer_size: 3 * slot,
            max_storage_binding_size: 3 * slot,
        };
        let fallback =
            plan_expert_cache(&cfg, F16, cfg.n_layer, keys * slot, narrow_limits).unwrap();
        assert!(!fallback.layer_aligned);
        assert!(fallback.layer_blocks.is_empty());
        assert_eq!(fallback.total_slots, 20);
        assert_eq!(fallback.shards, 7);
        assert_eq!(fallback.shard_slots, vec![3, 3, 3, 3, 3, 3, 2]);
        assert_ne!(plan.shard_slots, fallback.shard_slots);
        let mut differing_keys = 0u32;
        for key in 0..20u32 {
            if plan.slot_location(key) != fallback.slot_location(key) {
                differing_keys += 1;
            }
        }
        assert_eq!(
            differing_keys, 17,
            "keys 3..19 must map to different (shard, local) slots in the fallback"
        );
        // Concrete fallback expectation: equal split [3,3,3,3,3,3,2] puts
        // global slot 8 in shard 2 local 2 (and key 19 in shard 6 local 1),
        // whereas the layer-aligned plan keeps whole layers contiguous
        // (key 8 -> shard 1 local 0, key 19 -> shard 2 local 3).
        assert_eq!(plan.slot_location(8), MoeSlot { shard: 1, local: 0 });
        assert_eq!(fallback.slot_location(8), MoeSlot { shard: 2, local: 2 });
        assert_eq!(plan.slot_location(19), MoeSlot { shard: 2, local: 3 });
        assert_eq!(fallback.slot_location(19), MoeSlot { shard: 6, local: 1 });
    }

    #[test]
    fn expert_cache_layer_aligned_dedicated_slots_complete_no_evictions() {
        let base = cfg_e64_ff128_ne8();
        let cfg = ModelConfig {
            n_layer: 5,
            n_expert: 4,
            n_expert_used: 2,
            ..base.clone()
        };
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        let limits = MoePoolLimits {
            max_buffer_size: 8 * slot,
            max_storage_binding_size: 8 * slot,
        };
        let plan = plan_expert_cache(&cfg, F16, 5, 20 * slot, limits).unwrap();
        assert!(plan.layer_aligned);
        let mut cache = ExpertCache::new(plan.clone());
        assert!(!cache.is_complete());
        // Arbitrary interleaved acquisition order: global key 0..20 visited as
        // a permutation in waves of <=3 keys.
        let order: Vec<u32> = (0..20u32).map(|i| (i * 7 + 3) % 20).collect();
        let mut expected_misses = 0u64;
        for chunk in order.chunks(3) {
            let (slots, misses) = cache.acquire_wave(chunk).unwrap();
            expected_misses += misses.len() as u64;
            assert_eq!(misses.len(), chunk.len());
            for (&key, &miss) in chunk.iter().zip(misses.iter()) {
                assert_eq!(miss.key, key);
                let loc = plan.slot_location(key);
                assert_eq!(miss.shard, loc.shard);
                assert_eq!(miss.local, loc.local);
            }
            for (&key, &got) in chunk.iter().zip(slots.iter()) {
                assert_eq!(got, plan.slot_location(key));
                // Dedicated slot: slot index == key (no free-list/victim reuse).
                assert_eq!(cache.key_slot[key as usize], key);
                assert_eq!(cache.slot_key[key as usize], key);
            }
            assert_eq!(cache.evictions, 0);
        }
        assert_eq!(expected_misses, 20);
        assert!(cache.is_complete());
        let st = cache.stats();
        assert_eq!(st.resident, 20);
        assert_eq!(st.misses, 20);
        assert_eq!(st.evictions, 0);
        assert_eq!(st.hits, 0);
        assert_eq!(st.uploads, 0);
        // Complete cache hits only; still no evictions and dedicated slots.
        let (all_slots, all_misses) = cache.acquire_wave(&order).unwrap();
        assert!(all_misses.is_empty());
        for (&key, &got) in order.iter().zip(all_slots.iter()) {
            assert_eq!(got, plan.slot_location(key));
            assert_eq!(cache.key_slot[key as usize], key);
        }
        let st = cache.stats();
        assert_eq!(st.resident, 20);
        assert_eq!(st.hits, 20);
        assert_eq!(st.evictions, 0);
        assert!(cache.is_complete());
    }

    fn pinned_test_cfg(n_layer: usize, n_expert: usize) -> ModelConfig {
        ModelConfig {
            n_layer,
            n_expert,
            n_expert_used: 2.min(n_expert),
            ..cfg_e64_ff128_ne8()
        }
    }

    fn slot_cap_limits(cap_slots: u64, slot: u64) -> MoePoolLimits {
        MoePoolLimits {
            max_buffer_size: cap_slots * slot,
            max_storage_binding_size: cap_slots * slot,
        }
    }

    /// Reference formula for the deterministic pinned prefix length (also used
    /// for a complete keyspace that failed layer alignment).
    fn expected_pinned_layers(
        wanted: u64,
        gpu_layers: u64,
        n_expert: u64,
        cap_per_shard: u64,
        allow: bool,
    ) -> u64 {
        if !allow || cap_per_shard < n_expert || n_expert == 0 {
            return 0;
        }
        let max_layers = cap_per_shard / n_expert;
        ((wanted - 1) / n_expert)
            .min(gpu_layers - 1)
            .min(u64::from(MAX_MOE_SHARDS) * max_layers)
    }

    #[test]
    fn partial_plan_pins_prefix_layers_and_shares_shards() {
        let base = cfg_e64_ff128_ne8();
        let cfg = ModelConfig {
            n_layer: 5,
            n_expert: 4,
            n_expert_used: 2,
            ..base.clone()
        };
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        let keys = (cfg.n_layer * cfg.n_expert) as u64;
        assert_eq!(keys, 20);

        // L=5, E=4, cap=8 slots/shard, wanted=19:
        // P = min((18)/4=4, 4, 16*2) = 4; pinned_shards = ceil(4/2) = 2;
        // shards = max(ceil(19/8)=3, 2) = 3; pinned layers [2,2] -> [8,8,0];
        // D = 19 - 16 = 3 fills shard 2 -> [8,8,3].
        let limits = slot_cap_limits(8, slot);
        let plan = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            19 * slot,
            limits,
            true,
        )
        .unwrap();
        assert!(!plan.layer_aligned);
        assert!(plan.is_partial_pinned());
        assert_eq!(plan.pinned_layers, 4);
        assert_eq!(plan.pinned_slots, 16);
        assert_eq!(plan.dynamic_slots(), 3);
        assert_eq!(plan.total_slots, 19);
        assert_eq!(plan.keys, 20);
        assert_eq!(plan.shards, 3);
        assert_eq!(plan.shard_slots, vec![8, 8, 3]);
        assert_eq!(
            plan.layer_blocks,
            vec![
                MoeLayerBlock {
                    shard: 0,
                    local_base: 0
                },
                MoeLayerBlock {
                    shard: 0,
                    local_base: 4
                },
                MoeLayerBlock {
                    shard: 1,
                    local_base: 0
                },
                MoeLayerBlock {
                    shard: 1,
                    local_base: 4
                },
            ]
        );
        assert_eq!(plan.shard_slot_base(0), 0);
        assert_eq!(plan.shard_slot_base(1), 8);
        assert_eq!(plan.shard_slot_base(2), 16);
        assert_eq!(plan.total_bytes, 19 * slot);
        assert_eq!(plan.shard_bytes, 8 * slot);
        assert_eq!(plan.upload_ring_slots, 8);
        // Every pinned key maps through its layer block; the dynamic slots are
        // global 16..18 in shard 2.
        for layer in 0..4u32 {
            let block = plan.layer_blocks[layer as usize];
            for expert in 0..4u32 {
                let slot_loc = plan.pinned_slot(layer, expert);
                assert_eq!(slot_loc.shard, block.shard);
                assert_eq!(slot_loc.local, block.local_base + expert);
                let global = plan.pinned_global_slot(layer, expert);
                assert_eq!(global, layer * 4 + expert, "slot == key for this layout");
                assert_eq!(plan.slot_location(global), slot_loc);
            }
        }
        for global in 0..16u32 {
            assert_eq!(plan.slot_location(global).shard, global / 8);
        }
        assert_eq!(plan.slot_location(16), MoeSlot { shard: 2, local: 0 });
        assert_eq!(plan.slot_location(18), MoeSlot { shard: 2, local: 2 });
        // Pinned blocks are disjoint, contiguous whole layers inside their
        // shard and within shard capacity.
        for (l, block) in plan.layer_blocks.iter().enumerate() {
            assert_eq!(block.local_base % 4, 0);
            assert!(
                u64::from(block.local_base) + 4
                    <= u64::from(plan.shard_slots[block.shard as usize])
            );
            for other in (l + 1)..plan.layer_blocks.len() {
                let ob = plan.layer_blocks[other];
                if ob.shard == block.shard {
                    let a0 = block.local_base;
                    let a1 = a0 + 4;
                    let b0 = ob.local_base;
                    let b1 = b0 + 4;
                    assert!(a1 <= b0 || b1 <= a0, "blocks overlap");
                }
            }
        }

        // L=5, E=4, cap=10, wanted=17 -> [9, 8]; layer 2 expert 0 (key 8)
        // sits in shard 1 local 0 = global slot 9 != key; global slot 8 is a
        // dynamic slot in shard 0 local 8. Always use block mapping.
        let limits = slot_cap_limits(10, slot);
        let plan2 = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            17 * slot,
            limits,
            true,
        )
        .unwrap();
        assert_eq!(plan2.pinned_layers, 4);
        assert_eq!(plan2.pinned_slots, 16);
        assert_eq!(plan2.dynamic_slots(), 1);
        assert_eq!(plan2.shards, 2);
        assert_eq!(plan2.shard_slots, vec![9, 8]);
        assert_eq!(
            plan2.layer_blocks,
            vec![
                MoeLayerBlock {
                    shard: 0,
                    local_base: 0
                },
                MoeLayerBlock {
                    shard: 0,
                    local_base: 4
                },
                MoeLayerBlock {
                    shard: 1,
                    local_base: 0
                },
                MoeLayerBlock {
                    shard: 1,
                    local_base: 4
                },
            ]
        );
        assert_eq!(plan2.pinned_slot(2, 0), MoeSlot { shard: 1, local: 0 });
        assert_eq!(plan2.pinned_global_slot(2, 0), 9);
        assert_ne!(plan2.pinned_global_slot(2, 0), 8);
        assert_eq!(plan2.slot_location(9), MoeSlot { shard: 1, local: 0 });
        // Global slot 8 (shard 0 local 8) is the single dynamic slot.
        assert_eq!(plan2.slot_location(8), MoeSlot { shard: 0, local: 8 });
        assert_eq!(plan2.pinned_global_slot(3, 3), 16);
        assert_eq!(plan2.pinned_slot(3, 3), plan2.slot_location(16));
        let mut pinned_globals: Vec<u32> = Vec::new();
        for l in 0..4u32 {
            for e in 0..4u32 {
                pinned_globals.push(plan2.pinned_global_slot(l, e));
            }
        }
        pinned_globals.sort_unstable();
        let mut expected: Vec<u32> = (0..8u32).chain(9..17u32).collect();
        expected.sort_unstable();
        assert_eq!(pinned_globals, expected);
        assert!(pinned_globals.iter().all(|&g| g != 8));

        // Property loop over every wanted slot count, several shard capacities
        // and both allow_partial_pin values.
        let caps: [u64; 5] = [4, 5, 8, 10, u64::MAX];
        for &cap_slots in &caps {
            let limits = if cap_slots == u64::MAX {
                huge_limits()
            } else {
                slot_cap_limits(cap_slots, slot)
            };
            let cap_per_shard = if cap_slots == u64::MAX {
                (huge_limits()
                    .max_buffer_size
                    .min(huge_limits().max_storage_binding_size))
                    / slot
            } else {
                cap_slots
            };
            for wanted in 1..=keys {
                let budget = wanted * slot;
                let plan_on = plan_expert_cache_storage_pinned(
                    &cfg,
                    ExpertStorageMode::Packed(F16),
                    5,
                    budget,
                    limits,
                    true,
                )
                .unwrap();
                let plan_off = plan_expert_cache_storage_pinned(
                    &cfg,
                    ExpertStorageMode::Packed(F16),
                    5,
                    budget,
                    limits,
                    false,
                )
                .unwrap();
                let tag = format!("cap {cap_slots} wanted {wanted}");
                for plan in [&plan_on, &plan_off] {
                    assert_eq!(u64::from(plan.total_slots), wanted, "{tag}");
                    assert_eq!(plan.total_bytes, wanted * slot, "{tag}");
                    assert!(plan.total_bytes <= budget, "{tag}");
                    assert_eq!(plan.keys, keys as u32, "{tag}");
                    assert_eq!(plan.shards as usize, plan.shard_slots.len(), "{tag}");
                    let sum: u64 = plan.shard_slots.iter().map(|&s| u64::from(s)).sum();
                    assert_eq!(sum, wanted, "{tag}");
                    for &n in &plan.shard_slots {
                        assert!(n >= 1 && u64::from(n) <= cap_per_shard, "{tag}");
                    }
                    let max_shard = *plan.shard_slots.iter().max().unwrap();
                    assert_eq!(plan.shard_bytes, u64::from(max_shard) * slot, "{tag}");
                    assert_eq!(plan.upload_ring_slots, 8u32.min(wanted as u32), "{tag}");
                    assert_eq!(
                        plan.dynamic_slots(),
                        plan.total_slots - plan.pinned_slots,
                        "{tag}"
                    );
                    if plan.layer_aligned {
                        assert_eq!(wanted, keys, "{tag}");
                        assert_eq!(plan.pinned_layers, 5, "{tag}");
                        assert_eq!(plan.pinned_slots, keys as u32, "{tag}");
                        assert_eq!(plan.layer_blocks.len(), 5, "{tag}");
                        assert_eq!(plan.dynamic_slots(), 0, "{tag}");
                        for l in 0..5u32 {
                            for e in 0..4u32 {
                                let key = l * 4 + e;
                                let global = plan.pinned_global_slot(l, e);
                                assert_eq!(global, key, "{tag}");
                                assert_eq!(plan.pinned_slot(l, e), plan.slot_location(key));
                            }
                        }
                    } else {
                        let expected = expected_pinned_layers(wanted, 5, 4, cap_per_shard, true);
                        if plan_on.pinned_layers != 0 {
                            assert!(plan_on.pinned_layers < 5, "{tag}");
                            assert_eq!(u64::from(plan_on.pinned_layers), expected, "{tag}");
                            assert_eq!(plan_on.pinned_slots, plan_on.pinned_layers * 4, "{tag}");
                            assert_eq!(
                                plan_on.layer_blocks.len() as u32,
                                plan_on.pinned_layers,
                                "{tag}"
                            );
                            assert!(plan_on.dynamic_slots() >= 1, "{tag}");
                            let mut seen = std::collections::BTreeSet::new();
                            for (l, block) in plan_on.layer_blocks.iter().enumerate() {
                                assert!(
                                    u64::from(block.local_base) + 4
                                        <= u64::from(plan_on.shard_slots[block.shard as usize]),
                                    "{tag}"
                                );
                                assert_eq!(block.local_base % 4, 0, "{tag}");
                                for e in 0..4u32 {
                                    let global = plan_on.pinned_global_slot(l as u32, e);
                                    assert!(seen.insert(global), "{tag}: duplicate pinned slot");
                                    assert_eq!(
                                        plan_on.slot_location(global),
                                        MoeSlot {
                                            shard: block.shard,
                                            local: block.local_base + e
                                        },
                                        "{tag}"
                                    );
                                }
                            }
                            assert_eq!(seen.len() as u32, plan_on.pinned_slots, "{tag}");
                        } else {
                            assert_eq!(expected, 0, "{tag}");
                            assert_eq!(plan_on.pinned_slots, 0, "{tag}");
                            assert!(plan_on.layer_blocks.is_empty(), "{tag}");
                        }
                    }
                    if plan.layer_aligned {
                        assert!(!plan.is_partial_pinned(), "{tag}");
                    }
                }
                if wanted < keys || cap_per_shard < 4 {
                    // Partial pools with allow=false (and all fallbacks) keep
                    // the exact equal-split layout with no pinned blocks.
                    assert_eq!(plan_off.pinned_layers, 0, "{tag}");
                    assert_eq!(plan_off.pinned_slots, 0, "{tag}");
                    assert!(plan_off.layer_blocks.is_empty(), "{tag}");
                    if wanted < keys {
                        assert!(!plan_off.layer_aligned, "{tag}");
                        let off_base = plan_off.total_slots;
                        let base = u64::from(off_base) / plan_off.shards as u64;
                        let rem = u64::from(off_base) % plan_off.shards as u64;
                        for (s, &n) in plan_off.shard_slots.iter().enumerate() {
                            assert_eq!(u64::from(n), base + u64::from((s as u64) < rem), "{tag}");
                        }
                    }
                }
                // Without partial pinning the plan equals the legacy planner.
                let legacy = plan_expert_cache_storage(
                    &cfg,
                    ExpertStorageMode::Packed(F16),
                    5,
                    budget,
                    limits,
                )
                .unwrap();
                assert_eq!(plan_off, legacy, "{tag}");
                if !plan_on.layer_aligned && plan_on.pinned_layers == 0 {
                    assert_eq!(plan_on, plan_off, "{tag}");
                }
            }
        }

        // Wider property sweep: E=1/2 and larger layer counts, including
        // complete keyspaces that fail layer alignment because layer-aligned
        // shards exceed MAX_MOE_SHARDS.
        for (n_layer, n_expert) in [
            (1usize, 1usize),
            (2, 1),
            (5, 1),
            (4, 2),
            (6, 2),
            (9, 2),
            (9, 4),
            (17, 4),
        ] {
            let cfg_n = pinned_test_cfg(n_layer, n_expert);
            let slot_n = ExpertSlotLayout::new(&cfg_n, F16).unwrap().slot_bytes;
            let keys_n = (n_layer * n_expert) as u64;
            let e_n = n_expert as u64;
            let caps_n = [
                e_n,
                e_n + 1,
                2 * e_n,
                10,
                (n_layer * n_expert) as u64,
                u64::MAX,
            ];
            let min_cap = keys_n.div_ceil(u64::from(MAX_MOE_SHARDS)).max(1);
            for &cap_slots in &caps_n {
                // Skip capacities where even MAX_MOE_SHARDS would cap `wanted`
                // below the keyspace (the planner caps cached slots at that
                // limit by design; covered by other planner tests).
                if cap_slots != u64::MAX && cap_slots < min_cap {
                    continue;
                }
                let limits = if cap_slots == u64::MAX {
                    huge_limits()
                } else {
                    slot_cap_limits(cap_slots, slot_n)
                };
                let cap_per_shard = if cap_slots == u64::MAX {
                    (huge_limits()
                        .max_buffer_size
                        .min(huge_limits().max_storage_binding_size))
                        / slot_n
                } else {
                    cap_slots
                };
                // Every wanted value for keyspaces up to 68 keys.
                for wanted in 1..=keys_n {
                    let budget = wanted * slot_n;
                    let plan_on = plan_expert_cache_storage_pinned(
                        &cfg_n,
                        ExpertStorageMode::Packed(F16),
                        n_layer,
                        budget,
                        limits,
                        true,
                    )
                    .unwrap();
                    let plan_off = plan_expert_cache_storage_pinned(
                        &cfg_n,
                        ExpertStorageMode::Packed(F16),
                        n_layer,
                        budget,
                        limits,
                        false,
                    )
                    .unwrap();
                    let tag = format!("L={n_layer} E={n_expert} cap={cap_slots} wanted={wanted}");
                    assert_eq!(plan_on.total_slots as u64, wanted, "{tag}");
                    assert_eq!(plan_off.total_slots as u64, wanted, "{tag}");
                    assert_eq!(plan_on.total_bytes, wanted * slot_n, "{tag}");
                    assert_eq!(plan_off.total_bytes, wanted * slot_n, "{tag}");
                    assert_eq!(plan_on.keys as u64, keys_n, "{tag}");
                    assert_eq!(plan_on.shards as usize, plan_on.shard_slots.len(), "{tag}");
                    assert_eq!(
                        plan_off.shards as usize,
                        plan_off.shard_slots.len(),
                        "{tag}"
                    );
                    let sum_on: u64 = plan_on.shard_slots.iter().map(|&s| u64::from(s)).sum();
                    let sum_off: u64 = plan_off.shard_slots.iter().map(|&s| u64::from(s)).sum();
                    assert_eq!(sum_on, wanted, "{tag}");
                    assert_eq!(sum_off, wanted, "{tag}");
                    for &n in &plan_on.shard_slots {
                        assert!(n >= 1 && u64::from(n) <= cap_per_shard, "{tag}");
                    }
                    for &n in &plan_off.shard_slots {
                        assert!(n >= 1 && u64::from(n) <= cap_per_shard, "{tag}");
                    }
                    if plan_on.layer_aligned {
                        assert_eq!(wanted, keys_n, "{tag}");
                        assert_eq!(plan_on.pinned_layers as usize, n_layer, "{tag}");
                        assert_eq!(plan_on.pinned_slots as u64, keys_n, "{tag}");
                        assert_eq!(plan_on.layer_blocks.len(), n_layer, "{tag}");
                        assert_eq!(plan_on.dynamic_slots(), 0, "{tag}");
                    } else {
                        let expected = expected_pinned_layers(
                            wanted,
                            n_layer as u64,
                            e_n,
                            cap_per_shard,
                            true,
                        );
                        if plan_on.pinned_layers != 0 {
                            assert_eq!(u64::from(plan_on.pinned_layers), expected, "{tag}");
                            assert_eq!(
                                u64::from(plan_on.pinned_slots),
                                u64::from(plan_on.pinned_layers) * e_n,
                                "{tag}"
                            );
                            assert!(plan_on.pinned_layers < n_layer as u32, "{tag}");
                            assert!(plan_on.dynamic_slots() >= 1, "{tag}");
                            assert_eq!(
                                plan_on.layer_blocks.len() as u32,
                                plan_on.pinned_layers,
                                "{tag}"
                            );
                            for (l, block) in plan_on.layer_blocks.iter().enumerate() {
                                assert_eq!(block.local_base % e_n as u32, 0, "{tag}");
                                assert!(
                                    u64::from(block.local_base) + e_n
                                        <= u64::from(plan_on.shard_slots[block.shard as usize]),
                                    "{tag}"
                                );
                                for e in 0..n_expert as u32 {
                                    let global = plan_on.pinned_global_slot(l as u32, e);
                                    assert_eq!(
                                        plan_on.slot_location(global),
                                        MoeSlot {
                                            shard: block.shard,
                                            local: block.local_base + e
                                        },
                                        "{tag}"
                                    );
                                }
                            }
                        } else {
                            assert_eq!(expected, 0, "{tag}");
                            assert_eq!(plan_on.pinned_slots, 0, "{tag}");
                            assert!(plan_on.layer_blocks.is_empty(), "{tag}");
                        }
                    }
                    if plan_off.layer_aligned {
                        assert_eq!(wanted, keys_n, "{tag}");
                        assert_eq!(plan_off.pinned_layers as usize, n_layer, "{tag}");
                        assert_eq!(plan_off.pinned_slots as u64, keys_n, "{tag}");
                        assert_eq!(plan_off.layer_blocks.len(), n_layer, "{tag}");
                    } else {
                        assert_eq!(plan_off.pinned_layers, 0, "{tag}");
                        assert_eq!(plan_off.pinned_slots, 0, "{tag}");
                        assert!(plan_off.layer_blocks.is_empty(), "{tag}");
                        if wanted < keys_n || cap_per_shard < e_n {
                            assert!(!plan_off.layer_aligned, "{tag}");
                        }
                    }
                    if !plan_on.layer_aligned && plan_on.pinned_layers == 0 {
                        assert_eq!(plan_on, plan_off, "{tag}");
                    }
                }
            }
        }
    }

    #[test]
    fn partial_plan_pinning_disabled_matches_equal_split_and_fallbacks() {
        let base = cfg_e64_ff128_ne8();
        let cfg = ModelConfig {
            n_layer: 5,
            n_expert: 4,
            n_expert_used: 2,
            ..base.clone()
        };
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        let limits8 = slot_cap_limits(8, slot);

        // allow=false reproduces the legacy equal split [7,6,6]/empty blocks.
        let off = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            19 * slot,
            limits8,
            false,
        )
        .unwrap();
        assert!(!off.layer_aligned);
        assert_eq!(off.pinned_layers, 0);
        assert_eq!(off.pinned_slots, 0);
        assert!(off.layer_blocks.is_empty());
        assert_eq!(off.total_slots, 19);
        assert_eq!(off.shards, 3);
        assert_eq!(off.shard_slots, vec![7, 6, 6]);
        assert_eq!(
            off,
            plan_expert_cache(&cfg, F16, 5, 19 * slot, limits8).unwrap()
        );

        // wanted <= E -> no pinned prefix (P=0) even with allow=true.
        for wanted in 1..=4u64 {
            let plan = plan_expert_cache_storage_pinned(
                &cfg,
                ExpertStorageMode::Packed(F16),
                5,
                wanted * slot,
                limits8,
                true,
            )
            .unwrap();
            assert_eq!(plan.pinned_layers, 0, "wanted {wanted}");
            assert_eq!(plan.pinned_slots, 0, "wanted {wanted}");
            assert!(plan.layer_blocks.is_empty(), "wanted {wanted}");
            assert_eq!(plan.total_slots as u64, wanted);
        }
        // wanted = E + 1 pins one whole layer (P=1, D=1).
        let p1 = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            5 * slot,
            limits8,
            true,
        )
        .unwrap();
        assert_eq!(p1.pinned_layers, 1);
        assert_eq!(p1.pinned_slots, 4);
        assert_eq!(p1.dynamic_slots(), 1);
        assert_eq!(p1.shard_slots, vec![5]);

        // cap_per_shard < E -> no pinned blocks; equal split.
        let limits3 = slot_cap_limits(3, slot);
        let narrow = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            12 * slot,
            limits3,
            true,
        )
        .unwrap();
        assert_eq!(narrow.pinned_layers, 0);
        assert_eq!(narrow.pinned_slots, 0);
        assert!(narrow.layer_blocks.is_empty());
        assert_eq!(narrow.shards, 4);
        assert_eq!(narrow.shard_slots, vec![3, 3, 3, 3]);
        assert!(!narrow.layer_aligned);

        // gpu_layers = 1 -> never partial-pinned (cannot keep a legacy layer
        // and >=1 dynamic slot).
        let cfg1 = ModelConfig {
            n_layer: 1,
            ..cfg.clone()
        };
        let one = plan_expert_cache_storage_pinned(
            &cfg1,
            ExpertStorageMode::Packed(F16),
            1,
            3 * slot,
            limits8,
            true,
        )
        .unwrap();
        assert_eq!(one.pinned_layers, 0);
        assert_eq!(one.pinned_slots, 0);
        assert!(one.layer_blocks.is_empty());
        assert_eq!(one.shard_slots, vec![3]);
        // Complete single-layer plan still works and is layer_aligned.
        let one_full = plan_expert_cache_storage_pinned(
            &cfg1,
            ExpertStorageMode::Packed(F16),
            1,
            4 * slot,
            limits8,
            true,
        )
        .unwrap();
        assert!(one_full.layer_aligned);
        assert_eq!(one_full.pinned_layers, 1);
        assert_eq!(one_full.pinned_slots, 4);
        assert_eq!(one_full.layer_blocks.len(), 1);
        assert!(!one_full.is_partial_pinned());

        // E = 1 works: P = min(L-1, wanted-1, ...), blocks pack per shard.
        let cfg_e1 = pinned_test_cfg(5, 1);
        let e1 = plan_expert_cache_storage_pinned(
            &cfg_e1,
            ExpertStorageMode::Packed(F16),
            5,
            4 * slot,
            limits8,
            true,
        )
        .unwrap();
        assert_eq!(e1.pinned_layers, 3);
        assert_eq!(e1.pinned_slots, 3);
        assert_eq!(e1.dynamic_slots(), 1);
        assert_eq!(e1.shards, 1);
        assert_eq!(e1.shard_slots, vec![4]);
        assert_eq!(
            e1.layer_blocks,
            vec![
                MoeLayerBlock {
                    shard: 0,
                    local_base: 0
                },
                MoeLayerBlock {
                    shard: 0,
                    local_base: 1
                },
                MoeLayerBlock {
                    shard: 0,
                    local_base: 2
                },
            ]
        );
        for layer in 0..3u32 {
            assert_eq!(
                e1.pinned_slot(layer, 0),
                MoeSlot {
                    shard: 0,
                    local: layer
                }
            );
            assert_eq!(e1.pinned_global_slot(layer, 0), layer);
        }

        // MAX_MOE_SHARDS cap: E=6, cap=10, wanted=160, gpu_layers=27 ->
        // max_layers_per_shard=1, P capped at 16, shards [10;16].
        let cfg_cap = ModelConfig {
            n_layer: 27,
            n_expert: 6,
            n_expert_used: 2,
            ..base.clone()
        };
        let keys_cap = (cfg_cap.n_layer * cfg_cap.n_expert) as u64;
        assert_eq!(keys_cap, 162);
        let limits10 = slot_cap_limits(10, slot);
        let capped = plan_expert_cache_storage_pinned(
            &cfg_cap,
            ExpertStorageMode::Packed(F16),
            27,
            160 * slot,
            limits10,
            true,
        )
        .unwrap();
        assert_eq!(capped.total_slots, 160);
        assert_eq!(capped.pinned_layers, 16);
        assert_eq!(capped.pinned_slots, 96);
        assert_eq!(capped.dynamic_slots(), 64);
        assert_eq!(capped.shards, 16);
        assert_eq!(capped.shard_slots, vec![10; 16]);
        assert_eq!(capped.layer_blocks.len(), 16);
        for (layer, block) in capped.layer_blocks.iter().enumerate() {
            assert_eq!(block.shard as usize, layer);
            assert_eq!(block.local_base, 0);
        }
        for l in 0..16u32 {
            for e in 0..6u32 {
                let global = capped.pinned_global_slot(l, e);
                assert_eq!(global, l * 10 + e);
                assert_eq!(capped.pinned_slot(l, e), MoeSlot { shard: l, local: e });
                assert_eq!(capped.slot_location(global), capped.pinned_slot(l, e));
            }
        }

        // Complete plan still sets layer_aligned && pinned_layers == gpu_layers.
        let complete = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            20 * slot,
            limits8,
            true,
        )
        .unwrap();
        assert!(complete.layer_aligned);
        assert_eq!(complete.pinned_layers, 5);
        assert_eq!(complete.pinned_slots, 20);
        assert_eq!(complete.layer_blocks.len(), 5);
        assert_eq!(complete.shard_slots, vec![8, 8, 4]);
        assert_eq!(
            complete,
            plan_expert_cache(&cfg, F16, 5, 20 * slot, limits8).unwrap()
        );
        // Complete keyspace that cannot be layer-aligned because
        // cap_per_shard < n_expert still falls back with no pinned prefix.
        let complete_fallback = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            20 * slot,
            limits3,
            true,
        )
        .unwrap();
        assert!(!complete_fallback.layer_aligned);
        assert_eq!(complete_fallback.pinned_layers, 0);
        assert_eq!(complete_fallback.pinned_slots, 0);
        assert!(complete_fallback.layer_blocks.is_empty());
    }

    #[test]
    fn partial_plan_complete_unaligned_and_pinned_shards_edge_cases() {
        let base = cfg_e64_ff128_ne8();

        // Complete keyspace that fails layer alignment because 17 aligned
        // shards exceed MAX_MOE_SHARDS=16: L=17, E=128, cap=192 slots, wanted
        // = keys = 2176 (budget >= 2176*slot). With allow_partial_pin the
        // complete pool falls through to prefix pinning: P=16, pinned_slots
        // = 2048, D=128, 16 shards [192,192,128 x14]. Without pinning the
        // legacy complete-alignment fallback stays equal-split with no blocks.
        let cfg_big = ModelConfig {
            n_layer: 17,
            n_expert: 128,
            n_expert_used: 2,
            ..base.clone()
        };
        let slot_big = ExpertSlotLayout::new(&cfg_big, F16).unwrap().slot_bytes;
        let keys_big = (cfg_big.n_layer * cfg_big.n_expert) as u64;
        assert_eq!(keys_big, 2176);
        let limits_big = slot_cap_limits(192, slot_big);
        let big_on = plan_expert_cache_storage_pinned(
            &cfg_big,
            ExpertStorageMode::Packed(F16),
            17,
            keys_big * slot_big,
            limits_big,
            true,
        )
        .unwrap();
        assert!(!big_on.layer_aligned);
        assert!(big_on.is_partial_pinned());
        assert_eq!(big_on.pinned_layers, 16);
        assert_eq!(big_on.pinned_slots, 2048);
        assert_eq!(big_on.dynamic_slots(), 128);
        assert_eq!(big_on.total_slots, 2176);
        assert_eq!(big_on.keys, 2176);
        assert_eq!(big_on.shards, 16);
        let mut expected_slots_big = vec![192u32, 192];
        expected_slots_big.extend(std::iter::repeat(128).take(14));
        assert_eq!(big_on.shard_slots, expected_slots_big);
        assert_eq!(big_on.total_bytes, keys_big * slot_big);
        assert_eq!(big_on.shard_bytes, 192 * slot_big);
        assert_eq!(
            big_on
                .shard_slots
                .iter()
                .map(|&s| u64::from(s))
                .sum::<u64>(),
            keys_big
        );
        assert!(big_on
            .shard_slots
            .iter()
            .all(|&s| s >= 1 && u64::from(s) <= 192));
        assert_eq!(big_on.layer_blocks.len(), 16);
        for (layer, block) in big_on.layer_blocks.iter().enumerate() {
            assert_eq!(block.shard as usize, layer);
            assert_eq!(block.local_base, 0);
        }
        // Layer 1 (key 128) maps to shard 1 local 0 = global slot 192 != 128.
        assert_eq!(big_on.pinned_slot(1, 0), MoeSlot { shard: 1, local: 0 });
        assert_eq!(big_on.pinned_global_slot(1, 0), 192);
        assert_ne!(big_on.pinned_global_slot(1, 0), 128);
        assert_eq!(big_on.slot_location(192), big_on.pinned_slot(1, 0));
        let mut pinned_big = std::collections::BTreeSet::new();
        for l in 0..16u32 {
            for e in 0..128u32 {
                let global = big_on.pinned_global_slot(l, e);
                assert!(
                    pinned_big.insert(global),
                    "duplicate pinned global {global}"
                );
                assert_eq!(big_on.slot_location(global), MoeSlot { shard: l, local: e });
            }
        }
        assert_eq!(pinned_big.len(), 2048);
        assert_eq!(big_on.pinned_slots as usize, pinned_big.len());
        let big_off = plan_expert_cache_storage_pinned(
            &cfg_big,
            ExpertStorageMode::Packed(F16),
            17,
            keys_big * slot_big,
            limits_big,
            false,
        )
        .unwrap();
        assert!(!big_off.layer_aligned);
        assert_eq!(big_off.pinned_layers, 0);
        assert_eq!(big_off.pinned_slots, 0);
        assert!(big_off.layer_blocks.is_empty());
        // Legacy equal split over ceil(2176/192)=12 shards.
        assert_eq!(big_off.shards, 12);
        let base_slots = keys_big / 12;
        let rem_slots = keys_big % 12;
        for (s, &n) in big_off.shard_slots.iter().enumerate() {
            assert_eq!(u64::from(n), base_slots + u64::from((s as u64) < rem_slots));
            assert!(n >= 1 && n <= 192);
        }
        assert_eq!(
            big_off
                .shard_slots
                .iter()
                .map(|&s| u64::from(s))
                .sum::<u64>(),
            keys_big
        );

        // L=8, E=4, cap=10, wanted=29: pinned_shards (4) > base_shards (3).
        // P=7, pinned_slots=28, D=1, shards 4 [9,8,8,4]; layer 2 key 8 maps to
        // global slot 9 != key 8; global slot 8 is the dynamic slot at (0,8).
        let cfg_l8 = ModelConfig {
            n_layer: 8,
            n_expert: 4,
            n_expert_used: 2,
            ..base.clone()
        };
        let slot_l8 = ExpertSlotLayout::new(&cfg_l8, F16).unwrap().slot_bytes;
        let l8_limits = slot_cap_limits(10, slot_l8);
        let l8 = plan_expert_cache_storage_pinned(
            &cfg_l8,
            ExpertStorageMode::Packed(F16),
            8,
            29 * slot_l8,
            l8_limits,
            true,
        )
        .unwrap();
        assert!(!l8.layer_aligned);
        assert!(l8.is_partial_pinned());
        assert_eq!(l8.pinned_layers, 7);
        assert_eq!(l8.pinned_slots, 28);
        assert_eq!(l8.dynamic_slots(), 1);
        assert_eq!(l8.total_slots, 29);
        assert_eq!(l8.shards, 4);
        assert_eq!(l8.shard_slots, vec![9, 8, 8, 4]);
        assert_eq!(
            l8.layer_blocks,
            vec![
                MoeLayerBlock {
                    shard: 0,
                    local_base: 0
                },
                MoeLayerBlock {
                    shard: 0,
                    local_base: 4
                },
                MoeLayerBlock {
                    shard: 1,
                    local_base: 0
                },
                MoeLayerBlock {
                    shard: 1,
                    local_base: 4
                },
                MoeLayerBlock {
                    shard: 2,
                    local_base: 0
                },
                MoeLayerBlock {
                    shard: 2,
                    local_base: 4
                },
                MoeLayerBlock {
                    shard: 3,
                    local_base: 0
                },
            ]
        );
        assert_eq!(l8.pinned_slot(2, 0), MoeSlot { shard: 1, local: 0 });
        assert_eq!(l8.pinned_global_slot(2, 0), 9);
        assert_ne!(l8.pinned_global_slot(2, 0), 8);
        assert_eq!(l8.slot_location(8), MoeSlot { shard: 0, local: 8 });
        assert_eq!(l8.slot_location(9), MoeSlot { shard: 1, local: 0 });
        let mut seen_l8 = std::collections::BTreeSet::new();
        for (layer, block) in l8.layer_blocks.iter().enumerate() {
            assert_eq!(block.local_base % 4, 0);
            assert!(
                u64::from(block.local_base) + 4 <= u64::from(l8.shard_slots[block.shard as usize])
            );
            for e in 0..4u32 {
                let global = l8.pinned_global_slot(layer as u32, e);
                assert!(seen_l8.insert(global));
                assert_eq!(
                    l8.slot_location(global),
                    MoeSlot {
                        shard: block.shard,
                        local: block.local_base + e
                    }
                );
            }
        }
        assert_eq!(seen_l8.len(), 28);
        assert!(l8.shard_slots.iter().all(|&s| s >= 1 && s <= 10));
        assert_eq!(
            l8.shard_slots.iter().map(|&s| u32::from(s)).sum::<u32>(),
            29
        );

        // L=10, E=4, cap=8, wanted=25: base_shards (4) > pinned_shards (3);
        // partial [8,8,8,1] vs legacy [7,6,6,6]; total_bytes/upload ring are
        // unchanged while shards/shard_slots/shard_bytes differ.
        let cfg_l10 = ModelConfig {
            n_layer: 10,
            n_expert: 4,
            n_expert_used: 2,
            ..base.clone()
        };
        let slot_l10 = ExpertSlotLayout::new(&cfg_l10, F16).unwrap().slot_bytes;
        let l10_limits = slot_cap_limits(8, slot_l10);
        let l10_on = plan_expert_cache_storage_pinned(
            &cfg_l10,
            ExpertStorageMode::Packed(F16),
            10,
            25 * slot_l10,
            l10_limits,
            true,
        )
        .unwrap();
        assert_eq!(l10_on.pinned_layers, 6);
        assert_eq!(l10_on.pinned_slots, 24);
        assert_eq!(l10_on.dynamic_slots(), 1);
        assert_eq!(l10_on.shards, 4);
        assert_eq!(l10_on.shard_slots, vec![8, 8, 8, 1]);
        assert_eq!(l10_on.total_bytes, 25 * slot_l10);
        assert_eq!(l10_on.shard_bytes, 8 * slot_l10);
        assert_eq!(l10_on.upload_ring_slots, 8);
        assert_eq!(l10_on.upload_ring_bytes, 8 * slot_l10);
        for (layer, block) in l10_on.layer_blocks.iter().enumerate() {
            assert_eq!(block.shard as usize, layer / 2);
            assert_eq!(block.local_base, (layer % 2) as u32 * 4);
        }
        // Global slot 24 is the dynamic slot in the extra shard 3 local 0.
        assert_eq!(l10_on.slot_location(24), MoeSlot { shard: 3, local: 0 });
        let l10_off = plan_expert_cache_storage_pinned(
            &cfg_l10,
            ExpertStorageMode::Packed(F16),
            10,
            25 * slot_l10,
            l10_limits,
            false,
        )
        .unwrap();
        assert_eq!(l10_off.pinned_layers, 0);
        assert_eq!(l10_off.shards, 4);
        assert_eq!(l10_off.shard_slots, vec![7, 6, 6, 6]);
        assert_eq!(l10_off.shard_bytes, 7 * slot_l10);
        assert_eq!(l10_off.total_bytes, l10_on.total_bytes);
        assert_eq!(l10_off.upload_ring_slots, l10_on.upload_ring_slots);
        assert_eq!(l10_off.upload_ring_bytes, l10_on.upload_ring_bytes);

        // Sanity: L=8,E=4,cap=10,wanted=32 is layer-aligned (not unaligned).
        let l8_complete = plan_expert_cache_storage_pinned(
            &cfg_l8,
            ExpertStorageMode::Packed(F16),
            8,
            32 * slot_l8,
            l8_limits,
            true,
        )
        .unwrap();
        assert!(l8_complete.layer_aligned);
        assert_eq!(l8_complete.pinned_layers, 8);
        assert_eq!(l8_complete.pinned_slots, 32);
        assert_eq!(l8_complete.shard_slots, vec![8, 8, 8, 8]);
    }

    #[test]
    fn expert_cache_preload_maps_slot_not_equal_key() {
        // L=5, E=4, cap=10, wanted=17 -> shard_slots [9,8], P=4, D=1.
        // Key 8 (layer 2 expert 0) is pinned at (shard 1, local 0) = global 9,
        // while global slot 8 (shard 0, local 8) is the single dynamic slot.
        let base = cfg_e64_ff128_ne8();
        let cfg = ModelConfig {
            n_layer: 5,
            n_expert: 4,
            n_expert_used: 2,
            ..base
        };
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        let plan = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            17 * slot,
            slot_cap_limits(10, slot),
            true,
        )
        .unwrap();
        assert_eq!(plan.pinned_layers, 4);
        assert_eq!(plan.pinned_slots, 16);
        assert_eq!(plan.dynamic_slots(), 1);
        assert_eq!(plan.shard_slots, vec![9, 8]);
        assert_eq!(plan.pinned_slot(2, 0), MoeSlot { shard: 1, local: 0 });
        assert_eq!(plan.pinned_global_slot(2, 0), 9);
        assert_eq!(plan.slot_location(8), MoeSlot { shard: 0, local: 8 });
        assert_eq!(plan.slot_location(9), MoeSlot { shard: 1, local: 0 });

        let mut cache = ExpertCache::new(plan.clone());
        assert!(cache.slot_static[..8].iter().all(|&s| s));
        assert!(!cache.slot_static[8]);
        assert!(cache.slot_static[9..].iter().all(|&s| s));
        assert_eq!(cache.free_slots, vec![8]);
        let misses = cache.preload_pinned().unwrap();
        assert_eq!(misses.len(), 16);
        // Preload order is layer/expert; key 8 is the 9th slot (layer 2,
        // expert 0) and maps to shard 1 local 0, not shard 0 local 8.
        let key8 = misses.iter().find(|m| m.key == 8).unwrap();
        assert_eq!((key8.shard, key8.local), (1, 0));
        assert_eq!(cache.slot_of_key(8), Some(9));
        assert_eq!(cache.slot_of_key(7), Some(7));
        assert_eq!(cache.slot_of_key(9), Some(10));
        assert_eq!(cache.slot_of_key(12), Some(13));
        assert_eq!(cache.slot_of_key(15), Some(16));
        assert_eq!(cache.slot_of_key(16), None);
        let st = cache.stats();
        assert_eq!(st.resident, 16);
        assert_eq!(st.misses, 16);
        assert_eq!(st.waves, 0);
        // Static slots are not linked into the LRU list: no dynamic slots.
        assert_eq!(cache.head, NONE);
        assert_eq!(cache.tail, NONE);
        assert_eq!(cache.pinned_layer_resident, vec![4, 4, 4, 4]);

        // Dynamic layer 4 keys 16..19 all use global slot 8 (shard 0 local 8)
        // via LRU eviction; pinned keys stay at their block-mapped slots.
        let (slots, misses) = cache.acquire_wave(&[16]).unwrap();
        assert_eq!(slots, vec![MoeSlot { shard: 0, local: 8 }]);
        assert_eq!(misses.len(), 1);
        assert_eq!((misses[0].shard, misses[0].local), (0, 8));
        assert_eq!(cache.slot_of_key(16), Some(8));
        let st = cache.stats();
        assert_eq!(
            (st.resident, st.hits, st.misses, st.evictions, st.waves),
            (17, 0, 17, 0, 1)
        );
        // Pinned hit of key 8 returns its block-mapped (shard 1, local 0)
        // slot and does not disturb the dynamic slot 8 LRU entry.
        let (slots, misses) = cache.acquire_wave(&[8]).unwrap();
        assert!(misses.is_empty());
        assert_eq!(slots, vec![MoeSlot { shard: 1, local: 0 }]);
        assert_eq!(cache.head, 8);
        assert_eq!(cache.tail, 8);
        assert_eq!(cache.slot_of_key(8), Some(9));
        // Next dynamic key 17 evicts key 16 from global slot 8; pinned key 8
        // remains resident at global slot 9 (never evicted).
        let (slots, misses) = cache.acquire_wave(&[17]).unwrap();
        assert_eq!(slots, vec![MoeSlot { shard: 0, local: 8 }]);
        assert_eq!(misses.len(), 1);
        assert_eq!(misses[0].key, 17);
        assert_eq!((misses[0].shard, misses[0].local), (0, 8));
        assert!(!cache.is_resident(16));
        assert!(cache.is_resident(17));
        assert_eq!(cache.slot_of_key(8), Some(9));
        assert_eq!(cache.slot_of_key(17), Some(8));
        let st = cache.stats();
        assert_eq!(
            (st.resident, st.hits, st.misses, st.evictions, st.waves),
            (17, 1, 18, 1, 3)
        );
        for l in 0..4u32 {
            for e in 0..4u32 {
                let key = l * 4 + e;
                assert!(cache.is_resident(key), "pinned key {key} evicted");
                assert_eq!(cache.slot_of_key(key), Some(plan.pinned_global_slot(l, e)));
            }
        }
        // Dynamic wave capacity is D=1: a 2-key wave errors before mutation.
        let before = cache.stats();
        let err = cache.acquire_wave(&[18, 19]).unwrap_err().to_string();
        assert!(err.contains("dynamic cache capacity 1"), "{err}");
        assert_eq!(cache.stats(), before);
        // Next dynamic wave evicts 17; the pinned mapping is still intact.
        let (slots, _) = cache.acquire_wave(&[18]).unwrap();
        assert_eq!(slots, vec![MoeSlot { shard: 0, local: 8 }]);
        assert!(cache.is_resident(18));
        assert_eq!(cache.slot_of_key(8), Some(9));
        assert_eq!(cache.slot_of_key(15), Some(16));
    }

    fn partial_p2_d2_plan() -> MoeCachePlan {
        let cfg = pinned_test_cfg(4, 4);
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        let plan = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            4,
            10 * slot,
            slot_cap_limits(8, slot),
            true,
        )
        .unwrap();
        assert_eq!(plan.pinned_layers, 2);
        assert_eq!(plan.pinned_slots, 8);
        assert_eq!(plan.dynamic_slots(), 2);
        assert_eq!(plan.shard_slots, vec![8, 2]);
        plan
    }

    #[test]
    fn expert_cache_pinned_blocks_never_evicted_and_lru_oracle() {
        let plan = partial_p2_d2_plan();
        assert!(plan.is_partial_pinned());
        let mut cache = ExpertCache::new(plan.clone());
        assert_eq!(cache.free_slots, vec![9, 8]);
        assert!(cache.slot_static[..8].iter().all(|&s| s));
        assert!(cache.slot_static[8..].iter().all(|&s| !s));
        assert_eq!(cache.pinned_layer_resident, vec![0, 0]);
        let preload = cache.preload_pinned().unwrap();
        assert_eq!(preload.len(), 8);
        assert_eq!(cache.pinned_layer_resident, vec![4, 4]);
        assert_eq!(cache.stats().resident, 8);
        assert_eq!(cache.stats().misses, 8);
        assert_eq!(cache.stats().waves, 0);

        struct Oracle {
            slots: usize,
            resident: Vec<Option<u32>>,
            lru: Vec<usize>,
            pinned: Vec<bool>,
            hits: u64,
            misses: u64,
            evictions: u64,
            waves: u64,
        }
        impl Oracle {
            fn new(slots: usize) -> Self {
                Self {
                    slots,
                    resident: vec![None; slots],
                    lru: Vec::new(),
                    pinned: vec![false; slots],
                    hits: 0,
                    misses: 0,
                    evictions: 0,
                    waves: 0,
                }
            }
            fn acquire(&mut self, keys: &[u32]) -> (Vec<usize>, Vec<u32>) {
                self.waves += 1;
                self.pinned.fill(false);
                let mut out = Vec::new();
                let mut missed = Vec::new();
                for &key in keys {
                    let slot =
                        if let Some(slot) = self.resident.iter().position(|k| *k == Some(key)) {
                            self.hits += 1;
                            self.lru.retain(|&s| s != slot);
                            self.lru.insert(0, slot);
                            slot
                        } else {
                            self.misses += 1;
                            missed.push(key);
                            let slot = if let Some(free) =
                                (0..self.slots).find(|&s| self.resident[s].is_none())
                            {
                                free
                            } else {
                                let pos = self
                                    .lru
                                    .iter()
                                    .rposition(|&s| !self.pinned[s])
                                    .expect("oracle victim");
                                self.evictions += 1;
                                self.lru.remove(pos)
                            };
                            self.resident[slot] = Some(key);
                            self.lru.insert(0, slot);
                            slot
                        };
                    self.pinned[slot] = true;
                    out.push(slot);
                }
                (out, missed)
            }
        }

        let mut oracle = Oracle::new(2);
        let mut x = 0x0bad_f00d_cafe_1234u64;
        let base_hits = cache.stats().hits;
        let base_misses = cache.stats().misses;
        for step in 0..300 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let len = ((x % 2) as usize) + 1; // 1..=2 dynamic keys per wave
            let mut keys: Vec<u32> = Vec::with_capacity(len);
            let mut k = 8u32 + ((x >> 33) % 8) as u32;
            while keys.len() < len {
                while keys.contains(&k) {
                    k = 8 + ((k - 8 + 1) % 8);
                }
                keys.push(k);
                k = 8 + ((k - 8 + 3) % 8);
            }
            let before = cache.stats();
            let (slots, misses) = cache.acquire_wave(&keys).unwrap();
            let (expected_slots, expected_misses) = oracle.acquire(&keys);
            let locals: Vec<usize> = slots.iter().map(|s| s.local as usize).collect();
            assert_eq!(locals, expected_slots, "step {step} keys {keys:?}");
            for (s, &k) in slots.iter().zip(keys.iter()) {
                assert_eq!(s.shard, 1, "step {step} key {k} must use dynamic shard");
                assert!(s.local < 2);
                assert_eq!(plan.slot_location(8 + s.local), *s);
            }
            assert_eq!(
                misses.iter().map(|m| m.key).collect::<Vec<_>>(),
                expected_misses,
                "step {step} miss keys in wave order"
            );
            for miss in &misses {
                assert_eq!(miss.shard, 1, "step {step} miss targeted pinned shard");
                assert!(miss.local < 2);
            }
            let st = cache.stats();
            assert_eq!(st.hits, base_hits + oracle.hits, "step {step} hits");
            assert_eq!(st.misses, base_misses + oracle.misses, "step {step} misses");
            assert_eq!(st.evictions, oracle.evictions, "step {step} evictions");
            assert_eq!(st.waves, oracle.waves, "step {step} waves");
            assert_eq!(
                st.resident,
                8 + oracle.resident.iter().filter(|k| k.is_some()).count() as u32,
                "step {step} resident"
            );
            assert_eq!(misses.len() as u64, st.misses - before.misses);
            // Pinned keys are always resident at their dedicated slots.
            for l in 0..2u32 {
                for e in 0..4u32 {
                    let key = l * 4 + e;
                    assert!(cache.is_resident(key), "step {step} pinned key {key}");
                    assert_eq!(cache.key_slot[key as usize], plan.pinned_global_slot(l, e));
                    assert_eq!(cache.slot_key[plan.pinned_global_slot(l, e) as usize], key);
                }
            }
            for (slot, expected) in oracle.resident.iter().enumerate() {
                if let Some(key) = expected {
                    assert!(cache.is_resident(*key), "step {step} key {key} missing");
                    assert_eq!(cache.key_slot[*key as usize], 8 + slot as u32);
                }
            }
        }

        // A wave of D+1 dynamic keys is rejected before mutating any counters.
        let before = cache.stats();
        let err = cache.acquire_wave(&[8, 9, 10]).unwrap_err().to_string();
        assert!(err.contains("dynamic cache capacity 2"), "{err}");
        assert_eq!(cache.stats(), before, "capacity error mutated counters");
        // Duplicate/out-of-range errors also leave counters unchanged.
        assert!(cache.acquire_wave(&[8, 8]).is_err());
        assert!(cache.acquire_wave(&[16, 17]).is_err());
        assert_eq!(cache.stats(), before);

        // Pinned keys hit without touches or evictions; dynamic LRU order is
        // unaffected by static hits (the next dynamic acquisition still evicts
        // the oracle's LRU slot).
        let pinned_hit = cache.acquire_wave(&[0, 1]).unwrap();
        assert!(pinned_hit.1.is_empty());
        assert_eq!(
            pinned_hit.0,
            vec![
                MoeSlot { shard: 0, local: 0 },
                MoeSlot { shard: 0, local: 1 }
            ]
        );
        let after_pinned = cache.stats();
        assert_eq!(after_pinned.hits, before.hits + 2);
        assert_eq!(after_pinned.evictions, before.evictions);
        assert_eq!(after_pinned.resident, before.resident);
        // Oracle does not include the pinned hit wave; compare one dynamic
        // wave directly.
        let before_dyn = cache.stats();
        let (slots, misses) = cache.acquire_wave(&[8, 9]).unwrap();
        let (expected, _) = oracle.acquire(&[8, 9]);
        assert_eq!(
            slots.iter().map(|s| s.local as usize).collect::<Vec<_>>(),
            expected
        );
        let after_dyn = cache.stats();
        assert_eq!(after_dyn.hits, before_dyn.hits + (2 - misses.len() as u64));
        assert_eq!(after_dyn.misses, before_dyn.misses + misses.len() as u64);

        // Legacy P=0 plans keep total-slot capacity and free-list behavior.
        let legacy = MoeCachePlan {
            layout: plan.layout,
            shards: 1,
            shard_slots: vec![3],
            total_slots: 3,
            shard_bytes: plan.layout.slot_bytes * 3,
            total_bytes: plan.layout.slot_bytes * 3,
            upload_ring_slots: 3,
            upload_ring_bytes: plan.layout.slot_bytes * 3,
            keys: 8,
            gpu_layers: 1,
            n_expert: 8,
            layer_aligned: false,
            layer_blocks: Vec::new(),
            pinned_layers: 0,
            pinned_slots: 0,
        };
        let mut legacy_cache = ExpertCache::new(legacy);
        assert!(legacy_cache.preload_pinned().unwrap().is_empty());
        assert_eq!(legacy_cache.free_slots, vec![2, 1, 0]);
        legacy_cache.acquire_wave(&[0, 1, 2]).unwrap();
        assert_eq!(legacy_cache.stats().resident, 3);
    }

    #[test]
    fn expert_cache_preload_pinned_counts_and_order() {
        let plan = partial_p2_d2_plan();
        let mut cache = ExpertCache::new(plan.clone());
        let misses = cache.preload_pinned().unwrap();
        assert_eq!(misses.len(), 8);
        for (i, miss) in misses.iter().enumerate() {
            let layer = (i / 4) as u32;
            let expert = (i % 4) as u32;
            let key = layer * 4 + expert;
            let expected = plan.pinned_slot(layer, expert);
            assert_eq!(miss.key, key);
            assert_eq!(miss.shard, expected.shard);
            assert_eq!(miss.local, expected.local);
        }
        let st = cache.stats();
        assert_eq!(st.resident, 8);
        assert_eq!(st.misses, 8);
        assert_eq!(st.hits, 0);
        assert_eq!(st.evictions, 0);
        assert_eq!(st.waves, 0);
        assert_eq!(st.uploads, 0);
        assert_eq!(st.pinned_layers, Some(2));
        assert_eq!(st.pinned_slots, Some(8));
        assert_eq!(cache.pinned_layer_resident, vec![4, 4]);
        assert_eq!(cache.free_slots, vec![9, 8]);

        // Second preload errors on occupied static slots without changing
        // counters.
        let snapshot = cache.stats();
        let err = cache.preload_pinned().unwrap_err().to_string();
        assert!(err.contains("already occupied"), "{err}");
        assert_eq!(cache.stats(), snapshot);
        assert_eq!(cache.pinned_layer_resident, vec![4, 4]);

        // A hit wave over pinned keys adds hits, no evictions/misses.
        let (slots, wave_misses) = cache.acquire_wave(&[0, 1]).unwrap();
        assert!(wave_misses.is_empty());
        assert_eq!(
            slots,
            vec![
                MoeSlot { shard: 0, local: 0 },
                MoeSlot { shard: 0, local: 1 }
            ]
        );
        let st = cache.stats();
        assert_eq!(st.hits, 2);
        assert_eq!(st.evictions, 0);
        assert_eq!(st.resident, 8);
        assert_eq!(st.waves, 1);

        // Dynamic allocation uses exactly the D remaining slots.
        let (slots, misses) = cache.acquire_wave(&[8, 9]).unwrap();
        assert_eq!(misses.len(), 2);
        assert_eq!(
            slots,
            vec![
                MoeSlot { shard: 1, local: 0 },
                MoeSlot { shard: 1, local: 1 }
            ]
        );
        assert!(cache.free_slots.is_empty());
        let st = cache.stats();
        assert_eq!(st.resident, 10);
        assert_eq!(st.misses, 10);
        assert_eq!(st.pinned_layers, Some(2));
        assert_eq!(st.pinned_slots, Some(8));

        // Non-partial plans no-op (legacy and complete layer-aligned).
        let cfg = pinned_test_cfg(2, 4);
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        let complete = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            2,
            8 * slot,
            slot_cap_limits(8, slot),
            true,
        )
        .unwrap();
        assert!(complete.layer_aligned && !complete.is_partial_pinned());
        let mut complete_cache = ExpertCache::new(complete);
        assert!(complete_cache.preload_pinned().unwrap().is_empty());
        assert_eq!(complete_cache.stats().resident, 0);
        assert_eq!(complete_cache.stats().misses, 0);
        assert_eq!(complete_cache.stats().pinned_layers, Some(2));
        assert_eq!(complete_cache.stats().pinned_slots, Some(8));
    }

    #[test]
    fn legacy_wave_cap_respects_dynamic_slots() {
        let cfg = pinned_test_cfg(5, 4);
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        let limits = slot_cap_limits(8, slot);
        // Complete layer-aligned: total slots (20 across 3 shards).
        let complete = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            20 * slot,
            limits,
            true,
        )
        .unwrap();
        assert!(complete.layer_aligned);
        assert_eq!(complete.legacy_wave_cap(1), 1);
        assert_eq!(complete.legacy_wave_cap(7), 7);
        assert_eq!(complete.legacy_wave_cap(64), 20);

        // Partial pinned: capped by dynamic slots D = 3.
        let partial = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            19 * slot,
            limits,
            true,
        )
        .unwrap();
        assert_eq!(partial.dynamic_slots(), 3);
        assert_eq!(partial.legacy_wave_cap(1), 1);
        assert_eq!(partial.legacy_wave_cap(2), 2);
        assert_eq!(partial.legacy_wave_cap(3), 3);
        assert_eq!(partial.legacy_wave_cap(4), 3);
        assert_eq!(partial.legacy_wave_cap(64), 3);
        assert_eq!(partial.legacy_wave_cap(usize::MAX), 3);

        // D = 1 stress: legacy waves are always one group, so the wave can
        // never pin all dynamic slots without an evictable candidate.
        let d1 = plan_expert_cache_storage_pinned(
            &cfg,
            ExpertStorageMode::Packed(F16),
            5,
            17 * slot,
            slot_cap_limits(10, slot),
            true,
        )
        .unwrap();
        assert_eq!(d1.dynamic_slots(), 1);
        for cap in [1usize, 2, 8, 64] {
            assert_eq!(d1.legacy_wave_cap(cap), 1, "wave_cap {cap}");
        }
        // Legacy equal-split P=0 plans are capped by total slots as before.
        let legacy = plan_expert_cache(&cfg, F16, 5, 19 * slot, limits).unwrap();
        assert_eq!(legacy.dynamic_slots(), legacy.total_slots);
        assert_eq!(legacy.legacy_wave_cap(64), legacy.total_slots as usize);
        assert_eq!(legacy.legacy_wave_cap(4), 4);
    }

    #[test]
    fn moe_cache_stats_pinned_serde_defaults_and_roundtrip() {
        // Legacy JSON without pinned fields deserializes with None defaults.
        let legacy_json = serde_json::json!({
            "slots": 4,
            "shards": 1,
            "keys": 8,
            "resident": 1,
            "hits": 3,
            "misses": 1,
            "evictions": 0,
            "uploads": 1,
            "uploaded_bytes": 4096,
            "waves": 1,
        });
        let legacy: MoeCacheStats = serde_json::from_value(legacy_json).unwrap();
        assert_eq!(legacy.slots, 4);
        assert_eq!(legacy.hits, 3);
        assert_eq!(legacy.pinned_layers, None);
        assert_eq!(legacy.pinned_slots, None);
        let value = serde_json::to_value(&legacy).unwrap();
        assert!(value.get("pinned_layers").is_none());
        assert!(value.get("pinned_slots").is_none());

        // Partial plan stats fill pinned fields and round-trip through JSON.
        let plan = partial_p2_d2_plan();
        let mut cache = ExpertCache::new(plan);
        let _ = cache.preload_pinned().unwrap();
        let stats = cache.stats();
        assert_eq!(stats.pinned_layers, Some(2));
        assert_eq!(stats.pinned_slots, Some(8));
        let value = serde_json::to_value(&stats).unwrap();
        assert_eq!(value["pinned_layers"], 2);
        assert_eq!(value["pinned_slots"], 8);
        let round: MoeCacheStats = serde_json::from_value(value).unwrap();
        assert_eq!(round, stats);
        // Legacy/equal-split plan stats report Some(0) pinned counts.
        let cfg = pinned_test_cfg(5, 4);
        let slot = ExpertSlotLayout::new(&cfg, F16).unwrap().slot_bytes;
        let legacy_plan =
            plan_expert_cache(&cfg, F16, 5, 19 * slot, slot_cap_limits(8, slot)).unwrap();
        let legacy_stats = ExpertCache::new(legacy_plan).stats();
        assert_eq!(legacy_stats.pinned_layers, Some(0));
        assert_eq!(legacy_stats.pinned_slots, Some(0));
        let value = serde_json::to_value(&legacy_stats).unwrap();
        assert_eq!(value["pinned_layers"], 0);
        assert_eq!(value["pinned_slots"], 0);
    }
}
