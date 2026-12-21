//! CPU implementation of the Qwen4-35B-A3B (`qwen4exp`) architecture.

pub mod config;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod ngram;
pub mod ops;
pub mod runner;
pub mod state;

pub use config::{MixerKind, Qwen4ExpConfig, Qwen4ExpGpuLayout, Qwen4ExpSummary};
#[cfg(feature = "gpu")]
pub use gpu::{Qwen4ExpGpuRunner, Qwen4ExpGpuShared};
pub use runner::Qwen4ExpRunner;
pub use state::SlotState;
