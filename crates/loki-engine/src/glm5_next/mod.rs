//! CPU-first support for GLM-5.3-Flash (`glm5-next`): metadata/tensor
//! validation, math kernels, recurrent/latent slot state and the CPU runner.

pub mod config;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod ops;
pub mod runner;
pub mod state;

pub use config::{Glm5NextConfig, Glm5NextGpuLayout, Glm5NextSummary, MixerKind};
/// Maximum accepted `--moe-expert-cache-mib` value (MiB) for the GPU runner.
pub const MAX_GLM5_EXPERT_CACHE_MIB: u64 = 131_072;
#[cfg(feature = "gpu")]
pub use gpu::{Glm5NextGpuOptions, Glm5NextGpuRunner, Glm5NextGpuShared, Glm5NextHybridRunner};
pub use runner::{Glm5NextCpuTailRunner, Glm5NextRunner};
pub use state::SlotState;
