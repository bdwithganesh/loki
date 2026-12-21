//! Per-slot recurrent and cache state for the `qwen4exp` CPU runner.

use crate::qwen4exp::config::Qwen4ExpConfig;

/// Recurrent state of one gated delta-rule layer.
#[derive(Debug, Clone)]
pub struct GdnLayerState {
    /// Depthwise causal convolution history: one row of 3 previous inputs per
    /// grouped channel, oldest first.
    pub conv: Vec<f32>,
    /// Delta-rule matrix state per value head: `[v_heads, head_dim, head_dim]`,
    /// key dimension first, value dimension contiguous.
    pub ssm: Vec<f32>,
}

impl GdnLayerState {
    fn new(cfg: &Qwen4ExpConfig) -> Self {
        let channels = cfg.gdn_conv_channels();
        let v_heads = cfg.gdn_v_heads;
        let hd = cfg.gdn_head_dim;
        Self {
            conv: vec![0.0; channels * 3],
            ssm: vec![0.0; v_heads * hd * hd],
        }
    }

    fn reset(&mut self) {
        self.conv.fill(0.0);
        self.ssm.fill(0.0);
    }
}

/// K/V cache and indexer block state of one sparse-attention layer.
#[derive(Debug, Clone)]
pub struct QsaLayerState {
    /// Key cache, `[position, kv_head, head_dim]` (f32).
    pub k: Vec<f32>,
    /// Value cache, same layout as `k`.
    pub v: Vec<f32>,
    /// Completed compressed indexer blocks: `[block, indexer_head_dim]`.
    pub pooled: Vec<f32>,
    /// Sum of raw indexer key vectors in the incomplete trailing block.
    pub tail_sum: Vec<f32>,
    /// Number of tokens accumulated in `tail_sum` (0..compress_ratio).
    pub tail_count: u8,
}

impl QsaLayerState {
    fn new(cfg: &Qwen4ExpConfig) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            pooled: Vec::new(),
            tail_sum: vec![0.0; cfg.indexer_head_dim],
            tail_count: 0,
        }
    }

    fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
        self.pooled.clear();
        self.tail_sum.fill(0.0);
        self.tail_count = 0;
    }

    pub fn positions(&self, cfg: &Qwen4ExpConfig) -> usize {
        let per_pos = cfg.kv_dim();
        if per_pos == 0 {
            0
        } else {
            self.k.len() / per_pos
        }
    }

    pub fn blocks(&self, cfg: &Qwen4ExpConfig) -> usize {
        if cfg.indexer_head_dim == 0 {
            0
        } else {
            self.pooled.len() / cfg.indexer_head_dim
        }
    }
}

/// Per-layer-embedding state at the PLE layer.
#[derive(Debug, Clone)]
pub struct PleLayerState {
    /// Dilated convolution history: one row of `3 * dilation` previous inputs
    /// per channel, oldest first.
    pub conv_history: Vec<f32>,
}

impl PleLayerState {
    fn new(cfg: &Qwen4ExpConfig) -> Self {
        let width = cfg.hc_width();
        let state_len = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
        Self {
            conv_history: vec![0.0; width * state_len],
        }
    }

    fn reset(&mut self) {
        self.conv_history.fill(0.0);
    }
}

/// All state owned by one sequence slot.
#[derive(Debug, Clone)]
pub struct SlotState {
    /// One entry per GDN text layer (indexed by text layer).
    pub gdn: Vec<Option<Box<GdnLayerState>>>,
    /// One entry per sparse-attention text layer (indexed by text layer).
    pub qsa: Vec<Option<Box<QsaLayerState>>>,
    /// PLE state at the configured PLE layer.
    pub ple: Option<Box<PleLayerState>>,
    /// Previous token ids for the n-gram hash, newest first.
    pub ngram_previous: Vec<i32>,
}

impl SlotState {
    pub fn new(cfg: &Qwen4ExpConfig) -> Self {
        let mut gdn = Vec::with_capacity(cfg.n_layer);
        let mut qsa = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            if cfg.is_qsa(layer) {
                gdn.push(None);
                qsa.push(Some(Box::new(QsaLayerState::new(cfg))));
            } else {
                gdn.push(Some(Box::new(GdnLayerState::new(cfg))));
                qsa.push(None);
            }
        }
        let ple = if cfg.ple_layers.contains(&PLE_LAYER_INDEX) {
            Some(Box::new(PleLayerState::new(cfg)))
        } else {
            None
        };
        Self {
            gdn,
            qsa,
            ple,
            ngram_previous: vec![cfg.ple_eos_token_id as i32; cfg.ngram.context_len()],
        }
    }

    pub fn reset(&mut self, cfg: &Qwen4ExpConfig) {
        for state in self.gdn.iter_mut().flatten() {
            state.reset();
        }
        for state in self.qsa.iter_mut().flatten() {
            state.reset();
        }
        if let Some(ple) = self.ple.as_mut() {
            ple.reset();
        }
        self.ngram_previous.fill(cfg.ple_eos_token_id as i32);
    }

    /// Approximate resident bytes for the state at `capacity` positions.
    pub fn byte_size(&self, cfg: &Qwen4ExpConfig, capacity: usize) -> usize {
        state_bytes(cfg, capacity)
    }
}

/// Approximate resident bytes for one slot's recurrent/attention state at
/// `capacity` positions (shared by the CPU and GPU runners' size reporting).
pub fn state_bytes(cfg: &Qwen4ExpConfig, capacity: usize) -> usize {
    let v_heads = cfg.gdn_v_heads;
    let hd = cfg.gdn_head_dim;
    let gdn_layers = cfg.gdn_layers();
    let gdn_conv_len = cfg.gdn_conv_channels() * 3;
    let gdn_ssm_len = v_heads * hd * hd;
    let mut bytes = 0usize;
    bytes = bytes.saturating_add(
        gdn_layers.saturating_mul(
            gdn_conv_len
                .saturating_mul(std::mem::size_of::<f32>())
                .saturating_add(gdn_ssm_len.saturating_mul(std::mem::size_of::<f32>())),
        ),
    );
    let kv_per_pos = cfg.kv_dim() * 2 * std::mem::size_of::<f32>();
    let pooled_per_block = cfg.indexer_head_dim * std::mem::size_of::<f32>();
    let blocks = capacity / cfg.indexer_compress_ratio + 1;
    let qsa_layers = cfg.qsa_layers();
    bytes = bytes.saturating_add(
        qsa_layers.saturating_mul(
            capacity
                .saturating_mul(kv_per_pos)
                .saturating_add(blocks.saturating_mul(pooled_per_block))
                .saturating_add(
                    cfg.indexer_head_dim
                        .saturating_mul(std::mem::size_of::<f32>()),
                ),
        ),
    );
    if cfg.ple_layers.contains(&PLE_LAYER_INDEX) {
        let width = cfg.hc_width();
        let state_len = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
        bytes = bytes.saturating_add(
            width
                .saturating_mul(state_len)
                .saturating_mul(std::mem::size_of::<f32>()),
        );
    }
    bytes
}

/// Zero-based decoder layer index carrying the PLE block (metadata `ple.layers`
/// holds the block index).
pub const PLE_LAYER_INDEX: usize = 1;

#[cfg(test)]
mod tests {
    use super::super::config::tests::synthetic_config;
    use super::*;

    #[test]
    fn slot_state_allocates_only_the_active_mixers_and_resets() {
        let cfg = synthetic_config();
        let mut state = SlotState::new(&cfg);
        assert_eq!(state.gdn.iter().flatten().count(), cfg.gdn_layers());
        assert_eq!(state.qsa.iter().flatten().count(), cfg.qsa_layers());
        assert!(state.gdn[0].is_some());
        assert!(state.gdn[3].is_none());
        assert!(state.qsa[3].is_some());
        assert!(state.ple.is_some());
        let bytes = state.byte_size(&cfg, 512);
        assert!(
            bytes > 60 * 1024 * 1024,
            "GDN state should dominate: {bytes}"
        );

        // Dirty every piece of state and reset.
        for g in state.gdn.iter_mut().flatten() {
            g.conv.fill(1.0);
            g.ssm.fill(1.0);
        }
        for q in state.qsa.iter_mut().flatten() {
            q.k.extend_from_slice(&[1.0; 512]);
            q.v.extend_from_slice(&[1.0; 512]);
            q.pooled.extend_from_slice(&[1.0; 128]);
            q.tail_sum.fill(2.0);
            q.tail_count = 3;
        }
        state.ple.as_mut().unwrap().conv_history.fill(1.0);
        state.ngram_previous[0] = 12;
        state.reset(&cfg);
        for g in state.gdn.iter().flatten() {
            assert!(g.conv.iter().all(|&v| v == 0.0));
            assert!(g.ssm.iter().all(|&v| v == 0.0));
        }
        for q in state.qsa.iter().flatten() {
            assert!(q.k.is_empty() && q.v.is_empty() && q.pooled.is_empty());
            assert_eq!(q.tail_count, 0);
            assert!(q.tail_sum.iter().all(|&v| v == 0.0));
        }
        assert!(state
            .ple
            .as_ref()
            .unwrap()
            .conv_history
            .iter()
            .all(|&v| v == 0.0));
        assert_eq!(
            state.ngram_previous,
            vec![cfg.ple_eos_token_id as i32; cfg.ngram.context_len()]
        );
    }
}
