//! Per-slot recurrent, latent-cache and indexer state for the `glm5-next`
//! CPU runner.

use crate::glm5_next::config::{Glm5NextConfig, MixerKind};
use crate::keeps::{as_bytes, HostRows};

/// Recurrent state of one KDA layer.
#[derive(Debug, Clone)]
pub struct KdaLayerState {
    /// Depthwise causal convolution history for the concatenated `q|k|v`
    /// channels: one row of three previous inputs per channel, oldest first
    /// (`[3 * qkv_dim, 3]` flattened as `channel * 3 + age`).
    pub conv: Vec<f32>,
    /// Delta-rule matrix state per head: `[heads, key_dim, value_dim]` with
    /// the key dimension outer and the value dimension contiguous.
    pub ssm: Vec<f32>,
}

impl KdaLayerState {
    fn new(cfg: &Glm5NextConfig) -> Self {
        let channels = 3 * cfg.kda.qkv_dim;
        Self {
            conv: vec![0.0; channels * 3],
            ssm: vec![0.0; cfg.kda.heads * cfg.kda.head_dim * cfg.kda.head_dim],
        }
    }

    fn reset(&mut self) {
        self.conv.fill(0.0);
        self.ssm.fill(0.0);
    }
}

/// Latent and indexer cache state of one MLA layer.
#[derive(Debug, Clone)]
pub struct MlaLayerState {
    /// Compressed KV latents, `[tokens, kv_lora]` f32, appended once per token
    /// and grown lazily (never preallocated to the full context capacity).
    pub latent: Vec<f32>,
    /// Compressed indexer keys for complete token groups, `[groups, index_dim]`.
    pub idx_keys: Vec<f32>,
    /// Incomplete indexer group keys `[kpool, index_dim]`.
    pub tail_k: Vec<f32>,
    /// Incomplete indexer group gates `[kpool, index_dim]`.
    pub tail_gate: Vec<f32>,
    /// Number of tokens currently in the incomplete tail group (`< kpool`).
    pub tail_count: usize,
}

impl MlaLayerState {
    fn new(cfg: &Glm5NextConfig) -> Self {
        let tail = cfg.indexer.kpool * cfg.indexer.dim;
        Self {
            latent: Vec::new(),
            idx_keys: Vec::new(),
            tail_k: vec![0.0; tail],
            tail_gate: vec![0.0; tail],
            tail_count: 0,
        }
    }

    fn reset(&mut self) {
        self.latent.clear();
        self.idx_keys.clear();
        self.tail_k.fill(0.0);
        self.tail_gate.fill(0.0);
        self.tail_count = 0;
    }

    /// Cached token positions in this layer.
    pub fn tokens(&self, cfg: &Glm5NextConfig) -> usize {
        if cfg.mla.kv_lora == 0 {
            0
        } else {
            self.latent.len() / cfg.mla.kv_lora
        }
    }

    /// Complete compressed indexer groups.
    pub fn complete_groups(&self, cfg: &Glm5NextConfig) -> usize {
        if cfg.indexer.dim == 0 {
            0
        } else {
            self.idx_keys.len() / cfg.indexer.dim
        }
    }
}

/// All state owned by one sequence slot.
#[derive(Debug, Clone)]
pub struct SlotState {
    /// One entry per text layer: some for KDA layers, `None` for MLA layers.
    pub kda: Vec<Option<Box<KdaLayerState>>>,
    /// One entry per text layer: some for MLA layers, `None` for KDA layers.
    pub mla: Vec<Option<Box<MlaLayerState>>>,
    /// Tokens currently held by the slot, in order (used for rewind replay).
    pub tokens: Vec<u32>,
}

impl SlotState {
    pub fn new(cfg: &Glm5NextConfig) -> Self {
        Self::new_range(cfg, 0)
    }

    /// Allocate state only for layers `start_layer..cfg.text_layers` (prefix
    /// entries stay `None` with no heap allocation). Used by the hybrid CPU
    /// tail so its host RAM matches `state_bytes_at`/`Glm5NextGpuLayout`
    /// instead of duplicating the GPU-resident prefix state.
    pub fn new_range(cfg: &Glm5NextConfig, start_layer: usize) -> Self {
        let mut kda = Vec::with_capacity(cfg.text_layers);
        let mut mla = Vec::with_capacity(cfg.text_layers);
        for layer in 0..cfg.text_layers {
            if layer < start_layer {
                kda.push(None);
                mla.push(None);
                continue;
            }
            match cfg.layer_types.get(layer) {
                Some(MixerKind::Mla) => {
                    kda.push(None);
                    mla.push(Some(Box::new(MlaLayerState::new(cfg))));
                }
                _ => {
                    kda.push(Some(Box::new(KdaLayerState::new(cfg))));
                    mla.push(None);
                }
            }
        }
        Self {
            kda,
            mla,
            tokens: Vec::new(),
        }
    }

    /// What belongs to positions, for copies of the conversation.
    pub(crate) fn rows(&mut self, cfg: &Glm5NextConfig) -> Vec<HostRows<'_>> {
        self.mla
            .iter_mut()
            .flatten()
            .flat_map(|layer| {
                let layer = &mut **layer;
                let group = cfg.indexer.kpool.max(1);
                [
                    HostRows::Growing(&mut layer.latent, cfg.mla.kv_lora, 1),
                    HostRows::Growing(&mut layer.idx_keys, cfg.indexer.dim, group),
                ]
            })
            .collect()
    }

    /// The rest of the state.
    pub(crate) fn parts(&mut self) -> Vec<&mut [u8]> {
        let kda = self.kda.iter_mut().flatten().flat_map(|layer| {
            let layer = &mut **layer;
            [as_bytes(&mut layer.conv), as_bytes(&mut layer.ssm)]
        });
        let mla = self.mla.iter_mut().flatten().flat_map(|layer| {
            let layer = &mut **layer;
            [as_bytes(&mut layer.tail_k), as_bytes(&mut layer.tail_gate)]
        });
        kda.chain(mla).collect()
    }

    /// Both hold the conversation `tokens` now.
    pub(crate) fn go_on(&mut self, cfg: &Glm5NextConfig, tokens: &[u32]) {
        for layer in self.mla.iter_mut().flatten() {
            layer.tail_count = tokens.len() % cfg.indexer.kpool.max(1);
        }
        self.tokens = tokens.to_vec();
    }

    pub fn reset(&mut self) {
        for state in self.kda.iter_mut().flatten() {
            state.reset();
        }
        for state in self.mla.iter_mut().flatten() {
            state.reset();
        }
        self.tokens.clear();
    }

    /// Resident bytes of one text layer's state at `capacity` positions.
    pub fn layer_byte_size(cfg: &Glm5NextConfig, capacity: usize, layer: usize) -> usize {
        match cfg.layer_types.get(layer) {
            Some(MixerKind::Mla) => {
                let groups = capacity.div_ceil(cfg.indexer.kpool.max(1));
                capacity
                    .saturating_mul(cfg.mla.kv_lora)
                    .saturating_add(groups.saturating_mul(cfg.indexer.dim))
                    .saturating_add(
                        2usize
                            .saturating_mul(cfg.indexer.kpool)
                            .saturating_mul(cfg.indexer.dim),
                    )
                    .saturating_mul(4)
            }
            _ => {
                let conv = 3usize.saturating_mul(cfg.kda.qkv_dim).saturating_mul(3);
                let ssm = cfg
                    .kda
                    .heads
                    .saturating_mul(cfg.kda.head_dim)
                    .saturating_mul(cfg.kda.head_dim);
                conv.saturating_add(ssm).saturating_mul(4)
            }
        }
    }

    /// Resident bytes for the state at `capacity` positions.
    ///
    /// KDA layers hold fixed recurrent matrices plus convolution history; MLA
    /// layers hold `kv_lora` latent floats per position, one compressed
    /// indexer key (`index_dim / kpool` per position amortized) for complete
    /// groups and the fixed two-row incomplete group tail.
    pub fn byte_size(&self, cfg: &Glm5NextConfig, capacity: usize) -> usize {
        Self::state_bytes_at(cfg, capacity)
    }

    /// Exact resident bytes for one slot at `capacity` without allocating.
    pub fn state_bytes_at(cfg: &Glm5NextConfig, capacity: usize) -> usize {
        (0..cfg.text_layers)
            .map(|layer| Self::layer_byte_size(cfg, capacity, layer))
            .fold(0usize, |acc, v| acc.saturating_add(v))
    }

    /// Resident bytes for a layer range `start..end` at `capacity` positions.
    pub fn byte_size_range(
        cfg: &Glm5NextConfig,
        capacity: usize,
        start: usize,
        end: usize,
    ) -> usize {
        (start..end.min(cfg.text_layers))
            .map(|layer| Self::layer_byte_size(cfg, capacity, layer))
            .fold(0usize, |acc, v| acc.saturating_add(v))
    }
}
