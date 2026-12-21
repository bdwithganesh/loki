//! CPU implementation of the Qwen4-35B-A3B (`qwen4exp`) architecture.

pub mod config;
pub mod ngram;
pub mod ops;
pub mod runner;
pub mod state;

pub use config::{MixerKind, Qwen4ExpConfig, Qwen4ExpSummary};
pub use runner::Qwen4ExpRunner;
pub use state::SlotState;
