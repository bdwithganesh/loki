//! CPU and wgpu GPU/hybrid implementation of the Muse-Glimmer
//! (`muse-glimmer`) dense text architecture (30B geometry, with tiny synthetic
//! configurations supported by the same strict contract).
//!
//! `runner`/`state` implement the CPU decoder (also the CPU tail of hybrid
//! runs); `gpu` (feature `gpu`) implements the prefix-hybrid wgpu/WGSL runner.
//! Only the text decoder is executed. Vision (`mmproj`), the DFlash2 drafter,
//! batched prompt prefill, paged KV, slot snapshots and persistent prompt
//! caches are deferred and rejected by the engine loader.

pub mod config;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod ops;
pub mod runner;
pub mod state;

pub use config::{MuseGlimmerConfig, MuseGlimmerGpuSummary, MuseGlimmerSummary};
#[cfg(feature = "gpu")]
pub use gpu::{plan_layers, MuseGlimmerGpuRunner, MuseGlimmerHybridRunner};
pub use runner::MuseGlimmerRunner;

pub const MUSE_GLIMMER_ARCH: &str = "muse-glimmer";
