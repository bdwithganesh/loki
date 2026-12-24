//! Loki: a pure-Rust GGUF LLM inference engine, server and tooling.
//!
//! This facade crate re-exports the workspace crates:
//!
//! - [`loki_gguf`] (`gguf`): native GGUF v1-v3 parser and quantization kernels
//! - [`loki_tokenizer`] (`tokenizer`): BPE and SentencePiece (UGM) tokenizers
//! - [`loki_engine`] (`engine`): CPU transformer forward pass, sampling, chat
//! - [`loki_registry`] (`registry`): curated GGUF catalog and HF downloader
//! - [`loki_agent`] (`agent`): tools, skills and checks around a model
//! - [`loki_serve`] (`serve`): OpenAI / Anthropic / llama.cpp-compatible HTTP server

pub use loki_agent as agent;
pub use loki_engine as engine;
pub use loki_formats as formats;
pub use loki_gguf as gguf;
pub use loki_registry as registry;
pub use loki_serve as serve;
pub use loki_tokenizer as tokenizer;

pub use engine::{
    Engine, EngineError, EngineOptions, FinishReason, GenerateRequest, GenerationOutput,
    GenerationStats, SamplingParams, StreamEvent,
};
pub use registry::{catalog, download_model, CatalogEntryJson, ModelEntry};

/// Build version of the Loki workspace.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
