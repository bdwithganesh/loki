//! CPU implementation of the MiniMax-M3.1-Flash (`minimaxm31_sakura`)
//! architecture with MSA sparse indexed attention and sigmoid-routed MoE.

pub mod config;
#[cfg(feature = "gpu")]
pub(crate) mod gpu;
pub mod ops;
pub mod runner;
pub mod state;

pub use config::{MinimaxM3Config, MinimaxM3Summary, ARCH, DEFAULT_CONTEXT_CAP};
pub use runner::{default_expert_cache_mib, ExpertCacheStats, MinimaxM3Model, MinimaxM3Runner};
pub use state::SlotState;
