//! CPU-first implementation of DeepSeek-V4.1-Flash (`deepseek_v41`).
//!
//! Text path: mHC 4-stream hyper-connections, sparse compressed attention with
//! a two-level indexer and candidate blocks, 384-expert MoE (top-6) plus one
//! shared expert, and Engram n-gram table lookups at layers 1 and 14. DSpark
//! and vision tensors are mapped/validated but not executed; GPU execution is
//! deferred (CPU only).

pub mod config;
pub mod engram;
pub mod ops;
pub mod runner;
pub mod state;
#[cfg(test)]
mod test_fixture;

pub use config::{DSparkConfig, DeepSeekV41Config, DeepSeekV41Summary};
pub use engram::{EngramCacheStats, EngramTable};
pub use runner::DeepSeekV41Runner;
pub use state::SlotState;
