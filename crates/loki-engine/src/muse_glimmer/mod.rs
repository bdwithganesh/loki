//! CPU implementation of the Muse-Glimmer (`muse-glimmer`) dense text
//! architecture (30B geometry, with tiny synthetic configurations supported
//! by the same strict contract).
//!
//! Only the text decoder is executed. Vision (`mmproj`), the DFlash2 drafter,
//! GPU/hybrid execution, paged KV, slot snapshots and persistent prompt caches
//! are deferred and rejected by the engine loader.

pub mod config;
pub mod ops;
pub mod runner;
pub mod state;

pub use config::{MuseGlimmerConfig, MuseGlimmerSummary};
pub use runner::MuseGlimmerRunner;

pub const MUSE_GLIMMER_ARCH: &str = "muse-glimmer";
