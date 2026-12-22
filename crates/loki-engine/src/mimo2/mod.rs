//! CPU implementation of the MiMo-V2.6-Flash (`mimo2`) architecture.

pub mod config;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub(crate) mod host_cache;
pub mod ops;
pub mod runner;
pub mod state;

use serde::{Deserialize, Serialize};

/// Static GPU/hybrid layout summary reported in `ModelInfo.mimo2_gpu`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mimo2GpuSummary {
    /// `"gpu"` (all text layers on GPU) or `"hybrid"` (GPU prefix + CPU tail).
    pub backend: String,
    pub adapter: String,
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    /// Engine slots sharing the weights/expert cache; each slot has its own KV.
    pub slots: usize,
    /// Per-slot GPU KV bytes (f32 full rows + min(capacity, span) SWA rings).
    pub kv_bytes_gpu: usize,
    /// Total GPU KV bytes across all engine slots (`kv_bytes_gpu * slots`).
    pub kv_bytes_gpu_total: usize,
    /// Per-slot CPU-tail KV bytes for hybrid runs (0 for full GPU).
    pub kv_bytes_cpu: usize,
    pub dense_weight_bytes: u64,
    pub expert_format: String,
    pub expert_cache_slots: u32,
    pub expert_cache_slot_bytes: u64,
    pub expert_cache_bytes: u64,
    pub expert_cache_shards: u32,
    /// Host-RAM LRU cache capacity in slots (`0` disables the host tier).
    #[serde(default)]
    pub host_expert_cache_slots: u32,
    /// Host-RAM LRU cache budget bytes (`host_expert_cache_slots * slot_bytes`).
    #[serde(default)]
    pub host_expert_cache_bytes: u64,
    pub host_expert_cache_slot_bytes: u64,
    /// Effective prompt prefill chunk size in tokens (GPU batched prefill;
    /// `1` when batched prefill is unavailable or disabled by fallback).
    #[serde(default)]
    pub prefill_chunk: usize,
    pub vram_budget_mib: u64,
    pub prefetch: bool,
}

pub use config::{LayerKind, Mimo2Config, Mimo2Summary};

/// Automatic host-cache cap (32 GiB); the effective default is RAM-aware:
/// `min(this, physical RAM / 8)`, capped at 1 GiB in low-memory mode / on
/// 12 GB systems by the shared policy.
pub const DEFAULT_HOST_EXPERT_CACHE_MIB: u64 = 32_768;
/// Automatic host-cache default used when physical host RAM cannot be queried
/// (1 GiB; 512 MiB in the low-memory profile).
pub const FALLBACK_HOST_EXPERT_CACHE_MIB: u64 = 1_024;
/// Maximum accepted host-RAM routed-expert LRU budget (1 TiB).
pub const MAX_HOST_EXPERT_CACHE_MIB: u64 = 1_048_576;
/// Default prompt prefill chunk size (tokens) for batched GPU prefill.
pub const DEFAULT_MIMO2_PREFILL_CHUNK: usize = 16;
/// Low-memory profile prompt prefill chunk size (tokens).
pub const LOW_MEMORY_PREFILL_CHUNK: usize = 4;
/// Maximum supported prompt prefill chunk size.
pub const MAX_MIMO2_PREFILL_CHUNK: usize = 32;
#[cfg(feature = "gpu")]
pub use gpu::{Mimo2ExpertCacheStats, Mimo2GpuOptions, Mimo2GpuRunner, Mimo2HybridRunner};
pub use runner::Mimo2Runner;
pub use state::SlotState;
