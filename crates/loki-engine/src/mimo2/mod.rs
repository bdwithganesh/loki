//! CPU implementation of the MiMo-V2.6-Flash (`mimo2`) architecture.

pub mod config;
pub mod ops;
pub mod runner;
pub mod state;

pub use config::{LayerKind, Mimo2Config, Mimo2Summary};
pub use runner::Mimo2Runner;
pub use state::SlotState;
