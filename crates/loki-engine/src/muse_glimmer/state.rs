//! Per-slot KV cache state for the `muse-glimmer` CPU runner.

use crate::muse_glimmer::config::{MuseGlimmerConfig, RING_MARGIN};
use crate::EngineError;

/// KV storage for one decoder layer.
#[derive(Debug, Clone)]
pub struct LayerKv {
    /// Key ring/table `[ring_len, n_head_kv * head_dim]` (f32).
    pub k: Vec<f32>,
    /// Value ring/table, same layout as `k`.
    pub v: Vec<f32>,
    /// Sliding-window layer (`true`) or full-attention NoPE layer (`false`).
    pub sliding: bool,
    /// Number of position rows allocated: `min(capacity, window + 64)` for
    /// sliding layers, `capacity` for full-attention layers.
    pub ring_len: usize,
    /// Sliding window size for sliding layers; 0 for full-attention layers.
    pub window: usize,
}

impl LayerKv {
    fn ring_len(cfg: &MuseGlimmerConfig, layer: usize, capacity: usize) -> usize {
        if cfg.sliding[layer] {
            capacity.min(cfg.sliding_window.saturating_add(RING_MARGIN))
        } else {
            capacity
        }
    }

    fn try_new(
        cfg: &MuseGlimmerConfig,
        layer: usize,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        let sliding = cfg.sliding[layer];
        let window = if sliding { cfg.sliding_window } else { 0 };
        let ring_len = Self::ring_len(cfg, layer, capacity);
        let kv_dim = cfg.kv_dim();
        let len = ring_len.saturating_mul(kv_dim);
        let mut k = Vec::new();
        k.try_reserve_exact(len).map_err(|e| {
            EngineError::Inference(format!(
                "muse-glimmer KV cache allocation failed for {len} values per tensor: {e}; reduce --ctx-size / --max-concurrency"
            ))
        })?;
        k.resize(len, 0.0);
        let mut v = Vec::new();
        v.try_reserve_exact(len).map_err(|e| {
            EngineError::Inference(format!(
                "muse-glimmer KV cache allocation failed for {len} values per tensor: {e}; reduce --ctx-size / --max-concurrency"
            ))
        })?;
        v.resize(len, 0.0);
        Ok(Self {
            k,
            v,
            sliding,
            ring_len,
            window,
        })
    }

    /// Row index in the ring/table holding `pos`.
    #[inline]
    pub fn slot(&self, pos: usize) -> usize {
        if self.sliding {
            if self.ring_len == 0 {
                0
            } else {
                pos % self.ring_len
            }
        } else {
            pos
        }
    }
}

/// KV cache and current position of one sequence slot.
#[derive(Debug, Clone)]
pub struct SlotState {
    pub layers: Vec<LayerKv>,
    /// First decoder layer owned by this state (0 for the full CPU runner;
    /// the CPU tail of a hybrid runner owns only `layer_start..n_layer`).
    pub layer_start: usize,
    /// Next position to generate; number of tokens currently in the KV cache.
    pub pos: usize,
    /// Highest position ever written plus one since the last reset. Rewinds
    /// lower `pos` without overwriting ring rows, so retention must be judged
    /// from this high-water mark rather than from `pos`.
    pub high_water: usize,
}

impl SlotState {
    pub fn new(cfg: &MuseGlimmerConfig, capacity: usize) -> Self {
        Self::new_range(cfg, capacity, 0, cfg.n_layer)
    }

    /// Allocate state only for layers `start_layer..end_layer` (used by hybrid
    /// runners so the CPU tail owns only its own layers).
    pub fn new_range(
        cfg: &MuseGlimmerConfig,
        capacity: usize,
        start_layer: usize,
        end_layer: usize,
    ) -> Self {
        Self::try_new_range(cfg, capacity, start_layer, end_layer)
            .expect("muse-glimmer test KV state allocation")
    }

    /// Fallible per-slot KV state allocation for layers `start_layer..end_layer`.
    pub fn try_new_range(
        cfg: &MuseGlimmerConfig,
        capacity: usize,
        start_layer: usize,
        end_layer: usize,
    ) -> Result<Self, EngineError> {
        let start = start_layer.min(cfg.n_layer);
        let end = end_layer.min(cfg.n_layer).max(start);
        let count = end - start;
        let mut layers = Vec::new();
        layers.try_reserve_exact(count).map_err(|e| {
            EngineError::Inference(format!(
                "muse-glimmer KV layer table allocation failed: {e}"
            ))
        })?;
        for layer in start..end {
            layers.push(LayerKv::try_new(cfg, layer, capacity)?);
        }
        Ok(Self {
            layers,
            layer_start: start,
            pos: 0,
            high_water: 0,
        })
    }

    /// Change the number of positions that fit to `capacity`, which is not below
    /// the current one.
    pub fn resize(&mut self, cfg: &MuseGlimmerConfig, capacity: usize) -> Result<(), EngineError> {
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let old = layer.ring_len;
            let ring_len = LayerKv::ring_len(cfg, self.layer_start + i, capacity);
            // A ring of another length has not wrapped around yet, so the rows
            // stay where they are.
            let len = ring_len.saturating_mul(cfg.kv_dim());
            layer.ring_len = old.min(ring_len);
            for rows in [&mut layer.k, &mut layer.v] {
                rows.try_reserve_exact(len.saturating_sub(rows.len()))
                    .map_err(|e| EngineError::ContextMemory(e.to_string()))?;
                rows.resize(len, 0.0);
                rows.shrink_to_fit();
            }
            layer.ring_len = ring_len;
        }
        Ok(())
    }

    /// Store `k`/`v` for `(pos, layer_idx)` in the proper table/ring row.
    pub fn store(&mut self, pos: usize, layer_idx: usize, k: &[f32], v: &[f32]) {
        let local = layer_idx
            .checked_sub(self.layer_start)
            .expect("muse-glimmer layer index below state layer_start");
        let layer = &mut self.layers[local];
        let kv_dim = k.len();
        debug_assert_eq!(v.len(), kv_dim);
        debug_assert!(!layer.sliding || layer.ring_len > 0);
        if layer.sliding {
            debug_assert!(layer.ring_len > 0);
        }
        let slot = layer.slot(pos);
        let start = slot * kv_dim;
        layer.k[start..start + kv_dim].copy_from_slice(k);
        layer.v[start..start + kv_dim].copy_from_slice(v);
        let written = pos.saturating_add(1);
        if written > self.high_water {
            self.high_water = written;
        }
    }

    /// Reset the sequence position. KV rows are left in place; positions past
    /// `pos` are unreachable and later stores overwrite ring rows.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.high_water = 0;
    }

    /// Exact resident KV bytes for `capacity` positions (one slot).
    pub fn byte_size(cfg: &MuseGlimmerConfig, capacity: usize) -> usize {
        Self::byte_size_range(cfg, capacity, 0, cfg.n_layer)
    }

    /// Exact resident KV bytes for layers `start_layer..end_layer` at
    /// `capacity` positions (one slot).
    pub fn byte_size_range(
        cfg: &MuseGlimmerConfig,
        capacity: usize,
        start_layer: usize,
        end_layer: usize,
    ) -> usize {
        let kv_dim = cfg.kv_dim();
        let per_value = std::mem::size_of::<f32>();
        let start = start_layer.min(cfg.n_layer);
        let end = end_layer.min(cfg.n_layer).max(start);
        (start..end).fold(0usize, |acc, layer| {
            let ring_len = if cfg.sliding[layer] {
                capacity.min(cfg.sliding_window.saturating_add(RING_MARGIN))
            } else {
                capacity
            };
            let layer_bytes = ring_len
                .saturating_mul(kv_dim)
                .saturating_mul(2)
                .saturating_mul(per_value);
            acc.saturating_add(layer_bytes)
        })
    }

    /// Validate a rewind to `pos` without mutating the state.
    pub fn check_rewind(&self, pos: usize) -> Result<(), EngineError> {
        let current = self.pos;
        let high_water = self.high_water;
        if pos > current {
            return Err(EngineError::Inference(format!(
                "muse-glimmer rewind position {pos} exceeds current position {current}"
            )));
        }
        if pos == current || pos == 0 {
            return Ok(());
        }
        for layer in &self.layers {
            if !layer.sliding {
                continue;
            }
            let avail_start = high_water.saturating_sub(layer.ring_len);
            let need_start = pos.saturating_sub(layer.window.saturating_sub(1));
            if avail_start > need_start {
                return Err(EngineError::UnsupportedFeature(
                    "muse-glimmer rewind exceeds retained sliding window".into(),
                ));
            }
        }
        Ok(())
    }

    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        self.check_rewind(pos)?;
        let current = self.pos;
        if pos == current {
            return Ok(());
        }
        if pos == 0 {
            self.reset();
            return Ok(());
        }
        self.pos = pos;
        Ok(())
    }
}

/// Convenience accessor mirroring the runner's reported state estimate.
pub fn state_bytes_at(cfg: &MuseGlimmerConfig, capacity: usize) -> usize {
    SlotState::byte_size(cfg, capacity)
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::tiny_config;
    use super::*;

    #[test]
    fn ring_lengths_memory_estimate_and_store_wrap() {
        let cfg = tiny_config();
        let state = SlotState::new(&cfg, 16);
        // Window 4 + margin 64 > capacity 16, so the sliding ring is capacity-sized.
        for (layer, kv) in state.layers.iter().enumerate() {
            assert_eq!(kv.ring_len, 16, "layer {layer}");
            assert_eq!(kv.sliding, layer % 4 != 3);
            assert_eq!(kv.window, if kv.sliding { 4 } else { 0 });
        }
        assert_eq!(SlotState::new(&cfg, 4).layers[0].ring_len, 4);
        // Tiny window + 64 margin caps the ring at 68.
        let mut wide = cfg.clone();
        wide.sliding_window = 4;
        let state = SlotState::new(&wide, 2048);
        assert_eq!(state.layers[0].ring_len, 68);
        assert_eq!(state.layers[3].ring_len, 2048);

        let kv_dim = cfg.kv_dim();
        let want = (0..cfg.n_layer)
            .map(|l| {
                let ring = if cfg.sliding[l] { 68 } else { 2048 };
                ring * kv_dim * 2 * 4
            })
            .sum::<usize>();
        assert_eq!(SlotState::byte_size(&cfg, 2048), want);

        // Real geometry estimates: 39 sliding rings of 2112 rows, 13 full layers.
        let real = MuseGlimmerConfig {
            name: "real-geometry".into(),
            n_vocab: 202_048,
            n_embd: 6656,
            n_layer: 52,
            n_ff: 19_968,
            n_head: 32,
            n_head_kv: 2,
            head_dim: 128,
            context_length: 1_048_576,
            rms_eps: 1e-5,
            post_norm_eps: 1e-8,
            rope_theta: 500_000.0,
            rope_dim: 128,
            sliding_window: 2048,
            sliding: (0..52).map(|i| i % 4 != 3).collect(),
            logit_scale: Some(0.196_116_13),
            final_logit_softcap: Some(20.0),
            eos_token_id: Some(200_001),
            eot_token_id: Some(200_008),
            file_type: Some(30),
            source_rotary_split_half: false,
        };
        assert_eq!(real.q_dim(), 4096);
        assert_eq!(real.kv_dim(), 256);
        assert_eq!(
            SlotState::byte_size(&real, 8192),
            13 * 8192 * 2048 + 39 * 2112 * 2048
        );
        assert_eq!(
            SlotState::byte_size(&real, 131_072),
            13 * 131_072 * 2048 + 39 * 2112 * 2048
        );
        assert_eq!(
            SlotState::byte_size(&real, 1_048_576),
            13 * 1_048_576 * 2048 + 39 * 2112 * 2048
        );

        // Store wraps by ring length on sliding layers and indexes directly on full layers.
        // capacity 80 > window(4) + margin(64) => sliding ring length 68.
        let mut state = SlotState::new(&tiny_config(), 80);
        let mut kv = vec![0.0f32; kv_dim];
        for pos in 0..72 {
            for d in 0..kv_dim {
                kv[d] = pos as f32 + d as f32 * 0.01;
            }
            state.store(pos, 0, &kv, &kv);
            state.store(pos, 3, &kv, &kv);
        }
        let layer0 = &state.layers[0];
        assert_eq!(layer0.ring_len, 68);
        assert_eq!(layer0.slot(0), 0);
        assert_eq!(layer0.slot(68), 0);
        assert_eq!(layer0.slot(69), 1);
        // Last writer for ring slot 0 was position 68.
        assert_eq!(layer0.k[0], 68.0);
        assert_eq!(layer0.k[kv_dim], 69.0);
        // Full layer kept position 71 at row 71.
        let layer3 = &state.layers[3];
        assert_eq!(layer3.k[71 * kv_dim], 71.0);
        assert_eq!(layer3.k[0], 0.0);
    }

    #[test]
    fn rewind_rules_and_retention_boundaries() {
        let cfg = tiny_config(); // window=4, layers sliding except 3 and 7
                                 // capacity 8 -> ring_len = min(8, 4+64) = 8, so earliest retained position
                                 // is current - 8. Need_start = pos - 3.
        let mut state = SlotState::new(&cfg, 8);
        state.pos = 8;
        state.high_water = 8;
        // pos=3: need_start=0, avail_start=0 -> allowed.
        assert!(state.rewind(3).is_ok());
        assert_eq!(state.pos, 3);
        // pos=9 > current -> error.
        assert!(matches!(state.rewind(9), Err(EngineError::Inference(_))));
        // Rewind to 0 always allowed and resets.
        assert!(state.rewind(0).is_ok());
        assert_eq!(state.pos, 0);

        // Small capacity: ring_len = capacity. Simulate current=8 on capacity 8,
        // pos=4 needs need_start=1 while avail_start=0 -> allowed; pos=5 needs 2.
        state.pos = 8;
        assert!(state.rewind(4).is_ok());
        state.pos = 8;
        assert!(state.rewind(5).is_ok());

        // Forbidden boundary: capacity 4, window 4, current 8 => ring_len 4,
        // avail_start=4. pos=6 needs 3 < 4 => refused; pos=7 needs 4 => allowed.
        let mut small = SlotState::new(&cfg, 4);
        small.pos = 8;
        small.high_water = 8;
        let err = small.rewind(6).unwrap_err();
        assert!(matches!(err, EngineError::UnsupportedFeature(_)));
        assert_eq!(small.pos, 8, "failed rewind leaves position unchanged");
        assert!(small.rewind(7).is_ok());
        assert_eq!(small.pos, 7);
        // Same position is a no-op; 0 resets.
        assert!(small.rewind(7).is_ok());
        assert!(small.rewind(0).is_ok());
        assert_eq!(small.pos, 0);

        // Window 1: needs only the current position, so with ring 4 and
        // current 8 (avail_start 4) pos >= 4 is retained and pos < 4 refused.
        let mut w1 = cfg.clone();
        w1.sliding_window = 1;
        let mut s = SlotState::new(&w1, 4);
        s.pos = 8;
        s.high_water = 8;
        assert!(s.rewind(4).is_ok());
        s.pos = 8;
        assert!(s.rewind(3).is_err());
    }

    #[test]
    fn chained_rewind_uses_high_water_not_current_position() {
        // Tiny window 4 + margin 64 => sliding ring 68 with capacity 128.
        let cfg = tiny_config();
        let kv_dim = cfg.kv_dim();
        let mut state = SlotState::new(&cfg, 128);
        let mut kv = vec![0.0f32; kv_dim];
        // Request A writes 80 positions (high-water 80).
        for pos in 0..80 {
            kv.fill(pos as f32);
            for layer in 0..cfg.n_layer {
                state.store(pos, layer, &kv, &kv);
            }
        }
        state.pos = 80;
        assert_eq!(state.high_water, 80);
        // Request B rewinds to 78 (need_start 75, avail_start 12: allowed),
        // overwrites position 78 and ends at 79. High-water stays 80.
        assert!(state.rewind(78).is_ok());
        kv.fill(777.0);
        for layer in 0..cfg.n_layer {
            state.store(78, layer, &kv, &kv);
        }
        state.pos = 79;
        assert_eq!(state.high_water, 80);
        // Request C wants to rewind to 14. With `current = 79`, the old
        // formula allowed this (79 - 68 = 11 <= 14 - 3 = 11), but ring slot 11
        // still holds position 79 (written by A) rather than position 11.
        // The high-water mark gives 80 - 68 = 12 > 11 and refuses.
        let err = state.rewind(14).unwrap_err();
        assert!(matches!(err, EngineError::UnsupportedFeature(_)), "{err:?}");
        assert_eq!(state.pos, 79, "refused rewind leaves position unchanged");
        // Boundary: pos=15 needs position 12 which is retained (avail 12).
        assert!(state.rewind(15).is_ok());
        assert_eq!(state.pos, 15);
        assert_eq!(state.high_water, 80);
        // A reset clears both position and the high-water mark, allowing the
        // next sequence to reuse the ring from scratch.
        state.reset();
        assert_eq!(state.pos, 0);
        assert_eq!(state.high_water, 0);
        for pos in 0..20 {
            kv.fill(pos as f32);
            for layer in 0..cfg.n_layer {
                state.store(pos, layer, &kv, &kv);
            }
        }
        state.pos = 20;
        assert!(state.rewind(20).is_ok());
        assert!(state.rewind(1).is_ok());
    }
}
