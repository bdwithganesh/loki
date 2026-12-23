//! CPU and wgpu/hybrid GPU implementation of DeepSeek-V4.1-Flash (`deepseek_v41`).
//!
//! Text path: mHC 4-stream hyper-connections, sparse compressed attention with
//! a two-level indexer and candidate blocks, 384-expert MoE (top-6) plus one
//! shared expert, and Engram n-gram table lookups at layers 1 and 14. DSpark
//! and vision tensors are mapped/validated but not executed. The `runner`
//! module is the unchanged CPU path; the `gpu` module (feature `gpu`) is the
//! explicit wgpu/WGSL hybrid runner (see docs/DEEPSEEK_V41_GPU.md).

use serde::{Deserialize, Serialize};

pub mod config;
pub mod engram;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod ops;
pub mod runner;
pub mod state;
#[cfg(test)]
mod test_fixture;
#[cfg(feature = "gpu")]
pub mod vram_cache;

pub use config::{DSparkConfig, DeepSeekV41Config, DeepSeekV41Summary};
pub use engram::{EngramCacheStats, EngramTable};
#[cfg(feature = "gpu")]
pub use gpu::{
    DeepSeekV41GpuOptions, DeepSeekV41GpuRunner, DeepSeekV41GpuShared,
    DEFAULT_DEEPSEEK_V41_VRAM_BUDGET_MIB,
};
/// True when a non-CPU wgpu adapter is available (always false when the `gpu`
/// feature is not compiled in).
#[cfg(not(feature = "gpu"))]
pub fn gpu_available() -> bool {
    false
}
#[cfg(feature = "gpu")]
pub use gpu::gpu_available;
pub use runner::DeepSeekV41Runner;
pub use state::SlotState;

/// Maximum accepted host-RAM routed-expert LRU budget (1 TiB).
pub const MAX_DEEPSEEK_V41_HOST_EXPERT_CACHE_MIB: u64 = 1_048_576;

/// Structured GPU/hybrid layout reported in `ModelInfo.deepseek_v41_gpu`
/// (always compiled so `ModelInfo` has a stable JSON shape without the `gpu`
/// feature; populated only when the wgpu runner is active).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepSeekV41GpuSummary {
    pub backend: String,
    pub adapter: String,
    pub device_type: String,
    pub api: String,
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    pub slots: usize,
    pub dense_weight_bytes: u64,
    pub dense_tensors: usize,
    pub expert_format: String,
    pub expert_slot_words: u32,
    pub expert_slot_bytes: u64,
    pub active_expert_bytes: u64,
    /// Total staged expert pool slots (active wave top-k + VRAM LRU cache).
    pub vram_expert_pool_slots: u32,
    /// Extra VRAM-resident routed-expert LRU slots beyond the active wave.
    pub vram_expert_cache_slots: u32,
    /// Size of the staged expert pool buffer in bytes.
    pub vram_expert_pool_bytes: u64,
    pub host_expert_cache_slots: u32,
    pub host_expert_cache_bytes: u64,
    pub host_expert_cache_slot_bytes: u64,
    pub host_expert_cache_enabled: bool,
    pub configured_capacity: usize,
    pub state_vram_bytes_per_slot: u64,
    pub scratch_vram_bytes_per_slot: u64,
    pub vram_budget_mib: u64,
    pub vram_fixed_bytes: u64,
    pub vram_headroom_bytes: u64,
    pub prefill_chunk: usize,
    pub engram_gather_placement: String,
    pub gpu_ops: Vec<String>,
    pub cpu_ops: Vec<String>,
}
