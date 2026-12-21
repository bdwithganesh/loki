//! CPU implementation of the MiMo-V2.6-Flash (`mimo2`) architecture.

pub mod config;
#[cfg(feature = "gpu")]
pub mod gpu;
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
    pub vram_budget_mib: u64,
    pub prefetch: bool,
}

pub use config::{LayerKind, Mimo2Config, Mimo2Summary};
#[cfg(feature = "gpu")]
pub use gpu::{Mimo2ExpertCacheStats, Mimo2GpuOptions, Mimo2GpuRunner, Mimo2HybridRunner};
pub use runner::Mimo2Runner;
pub use state::SlotState;
