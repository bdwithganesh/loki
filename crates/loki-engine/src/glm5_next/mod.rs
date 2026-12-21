//! CPU-first support for GLM-5.3-Flash (`glm5-next`): metadata/tensor
//! validation, math kernels, recurrent/latent slot state and the CPU runner.

pub mod config;
pub mod ops;
pub mod runner;
pub mod state;

pub use config::{Glm5NextConfig, Glm5NextSummary, MixerKind};
pub use runner::Glm5NextRunner;
pub use state::SlotState;
