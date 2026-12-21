//! Per-slot cache state for the DeepSeek-V4.1-Flash CPU runner.
//!
//! All caches are f32 ("latent" quant-dequant values are emulated in place at
//! store time, matching the reference's fp8/fp4 activation caches).

use crate::deepseek_v41::config::DeepSeekV41Config;
use crate::deepseek_v41::ops::identity_pre_mix;

/// Partial-group compressor state for a KV-source layer (`ratio > 1`).
#[derive(Debug, Clone)]
pub struct CompressorState {
    /// `[ratio, head_dim]` per-token projected kv inputs.
    pub kv: Vec<f32>,
    /// `[ratio, head_dim]` per-token projected gate scores.
    pub score: Vec<f32>,
}

impl CompressorState {
    fn new(ratio: usize, head_dim: usize) -> Self {
        Self {
            kv: vec![0.0; ratio * head_dim],
            score: vec![0.0; ratio * head_dim],
        }
    }

    fn reset(&mut self) {
        self.kv.fill(0.0);
        self.score.fill(0.0);
    }
}

/// Everything a single sequence slot carries between tokens.
#[derive(Debug, Clone)]
pub struct SlotState {
    /// mHC pre-mix collapse weights produced by the previous layer's FFN.
    pub pre_mix: Vec<f32>,
    /// Sliding-window ring buffer per layer: `[n_layer][window][head_dim]`.
    pub window: Vec<f32>,
    /// Compressed KV cache per KV-source layer: flattened `[group][head_dim]`.
    pub compress_kv: Vec<Option<Vec<f32>>>,
    /// Indexer key cache per key-owning layer: flattened `[group][index_head_dim]`.
    pub index_k: Vec<Option<Vec<f32>>>,
    /// Compressor partial-group buffers per KV-source layer.
    pub compressor: Vec<Option<CompressorState>>,
    /// Last three compressed token ids (newest first) for Engram n-gram hashing.
    pub engram_history: [u32; 3],
}

impl SlotState {
    pub fn new(cfg: &DeepSeekV41Config, pad_compressed: u32) -> Self {
        let window = vec![
            0.0f32;
            cfg.n_layer
                .saturating_mul(cfg.window)
                .saturating_mul(cfg.head_dim)
        ];
        let mut compress_kv = Vec::with_capacity(cfg.n_layer);
        let mut index_k = Vec::with_capacity(cfg.n_layer);
        let mut compressor = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            if cfg.is_kv_source(layer) {
                compress_kv.push(Some(Vec::new()));
                let ratio = cfg.compress_ratios[layer] as usize;
                compressor.push(if ratio > 1 {
                    Some(CompressorState::new(ratio, cfg.head_dim))
                } else {
                    None
                });
            } else {
                compress_kv.push(None);
                compressor.push(None);
            }
            if cfg.owns_index_key(layer) {
                index_k.push(Some(Vec::new()));
            } else {
                index_k.push(None);
            }
        }
        Self {
            pre_mix: identity_pre_mix(cfg.hc_mult),
            window,
            compress_kv,
            index_k,
            compressor,
            engram_history: [pad_compressed; 3],
        }
    }

    pub fn reset(&mut self, cfg: &DeepSeekV41Config, pad_compressed: u32) {
        self.pre_mix = identity_pre_mix(cfg.hc_mult);
        self.window.fill(0.0);
        for cache in self.compress_kv.iter_mut().flatten() {
            cache.clear();
        }
        for cache in self.index_k.iter_mut().flatten() {
            cache.clear();
        }
        for state in self.compressor.iter_mut().flatten() {
            state.reset();
        }
        self.engram_history = [pad_compressed; 3];
    }

    /// Approximate resident bytes for the slot at `capacity` positions,
    /// including the runner's logits and scratch buffers.
    pub fn byte_size(&self, cfg: &DeepSeekV41Config, capacity: usize) -> usize {
        let f32b = std::mem::size_of::<f32>();
        let mut bytes = 0usize;
        bytes = bytes.saturating_add(
            cfg.n_layer
                .saturating_mul(cfg.window)
                .saturating_mul(cfg.head_dim)
                .saturating_mul(f32b),
        );
        for layer in 0..cfg.n_layer {
            let ratio = cfg.compress_ratios[layer] as usize;
            if cfg.is_kv_source(layer) && ratio > 0 {
                let groups = capacity / ratio + 1;
                bytes =
                    bytes.saturating_add(groups.saturating_mul(cfg.head_dim).saturating_mul(f32b));
                if ratio > 1 {
                    bytes = bytes.saturating_add(
                        2usize
                            .saturating_mul(ratio)
                            .saturating_mul(cfg.head_dim)
                            .saturating_mul(f32b),
                    );
                }
            }
            if cfg.owns_index_key(layer) && ratio > 0 {
                let groups = capacity / ratio + 1;
                bytes = bytes.saturating_add(
                    groups
                        .saturating_mul(cfg.index_head_dim)
                        .saturating_mul(f32b),
                );
            }
        }
        bytes = bytes.saturating_add(cfg.hc_mult * f32b);
        bytes = bytes.saturating_add(3 * f32b);
        bytes = bytes.saturating_add(cfg.n_vocab.saturating_mul(f32b));
        bytes = bytes.saturating_add(crate::deepseek_v41::runner::scratch_bytes(cfg));
        bytes
    }
}
