//! CPU implementation of the MiniMax-M3.1-Flash (`minimaxm31_sakura`)
//! architecture with MSA sparse indexed attention and sigmoid-routed MoE.

pub mod cache;
pub mod config;
pub mod ops;
pub mod runner;
pub mod state;

pub use cache::{ExpertCache, ExpertCacheStats, ExpertWeights};
pub use config::{
    MinimaxM3Config, MinimaxM3Summary, ARCH, DEFAULT_CONTEXT_CAP, DEFAULT_EXPERT_CACHE_MIB,
};
pub use runner::{MinimaxM3Model, MinimaxM3Runner};
pub use state::SlotState;
