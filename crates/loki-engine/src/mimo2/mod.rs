//! CPU implementation of the MiMo-V2.6-Flash (`mimo2`) architecture.

pub mod config;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod ops;
pub mod runner;
pub mod state;

pub use config::{LayerKind, Mimo2Config, Mimo2Summary};
#[cfg(feature = "gpu")]
pub use gpu::{Mimo2ExpertCacheStats, Mimo2GpuRunner, Mimo2GpuSummary, Mimo2HybridRunner};
pub use runner::Mimo2Runner;
pub use state::SlotState;
