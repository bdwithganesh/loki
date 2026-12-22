//! MiniMax-M3.1-Flash (`minimaxm31_sakura`) architecture: CPU runner and,
//! behind the `gpu` feature, the wgpu/WGSL GPU/hybrid runner.

pub mod cache;
pub mod config;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod ops;
pub mod runner;
pub mod state;

use serde::{Deserialize, Serialize};

pub use cache::{ExpertCache, ExpertCacheStats, ExpertWeights};
pub use config::{
    MinimaxM3Config, MinimaxM3Summary, ARCH, DEFAULT_CONTEXT_CAP, DEFAULT_EXPERT_CACHE_MIB,
    MAX_EXPERT_CACHE_MIB,
};
#[cfg(feature = "gpu")]
pub use gpu::{
    plan_minimaxm3_gpu_layers, validate_minimaxm3_gpu_geometry, MinimaxM3GpuOptions,
    MinimaxM3GpuRunner, MinimaxM3GpuShared, MinimaxM3GpuStats, DEFAULT_MINIMAX_M3_VRAM_BUDGET_MIB,
};
pub use runner::{MinimaxM3Model, MinimaxM3Runner};
pub use state::SlotState;

/// Maximum accepted host-RAM routed-expert cache budget for the MiniMax-M3
/// GPU/hybrid backend (1 TiB), matching the standard MoE host cache bound.
pub const MAX_HOST_EXPERT_CACHE_MIB: u64 = 1_048_576;

/// Static GPU/hybrid layout summary reported in `ModelInfo.minimaxm3.gpu`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinimaxM3GpuSummary {
    /// `"gpu"` (all layers on GPU) or `"hybrid"` (GPU prefix + CPU tail).
    pub backend: String,
    pub adapter: String,
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    pub slots: usize,
    /// Per-slot GPU state bytes (f16 K/V + f32 indexer keys for GPU layers).
    pub kv_bytes_gpu: usize,
    /// Total GPU state bytes across all engine slots (`kv_bytes_gpu * slots`).
    pub kv_bytes_gpu_total: usize,
    /// Per-slot CPU-tail state bytes (0 for full GPU).
    pub kv_bytes_cpu: usize,
    pub dense_weight_bytes: u64,
    pub expert_format: String,
    pub expert_cache_slots: u32,
    pub expert_cache_slot_bytes: u64,
    pub expert_cache_bytes: u64,
    pub expert_cache_shards: u32,
    pub host_expert_cache_slots: u32,
    pub host_expert_cache_mib: u64,
    pub host_expert_cache_slot_bytes: u64,
    pub vram_budget_mib: u64,
    pub fast_path: String,
    pub prefill_chunk: usize,
}
