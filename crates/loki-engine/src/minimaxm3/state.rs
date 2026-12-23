//! Per-slot state for the MiniMax-M3 CPU runner: f16 K/V cache plus f32
//! indexer keys, one entry per layer.

use half::f16;

use crate::minimaxm3::config::MinimaxM3Config;
use crate::EngineError;

fn checked_len(cfg: &MinimaxM3Config, capacity: usize) -> Result<usize, EngineError> {
    capacity
        .checked_mul(cfg.n_head_kv)
        .and_then(|v| v.checked_mul(cfg.head_dim))
        .ok_or_else(|| EngineError::Inference("minimaxm3 state size overflow".into()))
}

fn alloc_filled<T: Clone>(len: usize, value: T, what: &str) -> Result<Vec<T>, EngineError> {
    let mut v: Vec<T> = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        EngineError::Inference(format!(
            "minimaxm3 failed to allocate {len} elements for {what}"
        ))
    })?;
    v.resize(len, value);
    Ok(v)
}

/// Saturating f32 -> f16 conversion used for the K/V cache.
pub fn f32_to_f16_saturating(value: f32) -> f16 {
    if value.is_finite() && value.abs() > f16::MAX.to_f32() {
        if value > 0.0 {
            f16::MAX
        } else {
            f16::MIN
        }
    } else {
        f16::from_f32(value)
    }
}

/// K/V and indexer-key cache of one MSA layer.
#[derive(Debug, Clone)]
pub struct MsaLayerState {
    /// Keys: `[position][kv_head][head_dim]` stored as f16.
    pub k: Vec<f16>,
    /// Values: `[position][kv_head][head_dim]` stored as f16.
    pub v: Vec<f16>,
    /// Indexer keys: `[position][indexer_head_dim]` stored as f32.
    pub idx_k: Vec<f32>,
    pub capacity: usize,
}

impl MsaLayerState {
    pub(crate) fn new(cfg: &MinimaxM3Config, capacity: usize) -> Result<Self, EngineError> {
        let kv_len = checked_len(cfg, capacity)?;
        let idx_len = capacity
            .checked_mul(cfg.indexer_head_dim)
            .ok_or_else(|| EngineError::Inference("minimaxm3 indexer state overflow".into()))?;
        Ok(Self {
            k: alloc_filled(kv_len, f16::ZERO, "K cache")?,
            v: alloc_filled(kv_len, f16::ZERO, "V cache")?,
            idx_k: alloc_filled(idx_len, 0.0f32, "indexer key cache")?,
            capacity,
        })
    }

    /// Resize to `capacity` positions, keeping the first `kept`.
    fn resize(
        &mut self,
        cfg: &MinimaxM3Config,
        capacity: usize,
        kept: usize,
    ) -> Result<(), EngineError> {
        fn resized<T: Copy>(
            values: &mut Vec<T>,
            zero: T,
            capacity: usize,
            kept: usize,
            row: usize,
        ) -> Result<(), EngineError> {
            let mut new = alloc_filled(capacity * row, zero, "a longer context")?;
            new[..kept * row].copy_from_slice(&values[..kept * row]);
            *values = new;
            Ok(())
        }
        let row = cfg.n_head_kv * cfg.head_dim;
        // Until all of them have the new size, the smaller one counts.
        self.capacity = self.capacity.min(capacity);
        resized(&mut self.k, f16::ZERO, capacity, kept, row)?;
        resized(&mut self.v, f16::ZERO, capacity, kept, row)?;
        resized(&mut self.idx_k, 0.0, capacity, kept, cfg.indexer_head_dim)?;
        self.capacity = capacity;
        Ok(())
    }

    pub fn k_at(&self, pos: usize, kv_head: usize, cfg: &MinimaxM3Config) -> &[f16] {
        let hd = cfg.head_dim;
        let off = (pos * cfg.n_head_kv + kv_head) * hd;
        &self.k[off..off + hd]
    }

    pub fn v_at(&self, pos: usize, kv_head: usize, cfg: &MinimaxM3Config) -> &[f16] {
        let hd = cfg.head_dim;
        let off = (pos * cfg.n_head_kv + kv_head) * hd;
        &self.v[off..off + hd]
    }

    pub fn idx_k_at(&self, pos: usize, cfg: &MinimaxM3Config) -> &[f32] {
        let off = pos * cfg.indexer_head_dim;
        &self.idx_k[off..off + cfg.indexer_head_dim]
    }

    pub fn store_k(&mut self, pos: usize, kv_head: usize, values: &[f32], cfg: &MinimaxM3Config) {
        let hd = cfg.head_dim;
        let off = (pos * cfg.n_head_kv + kv_head) * hd;
        for (dst, &src) in self.k[off..off + hd].iter_mut().zip(values.iter()) {
            *dst = f32_to_f16_saturating(src);
        }
    }

    pub fn store_v(&mut self, pos: usize, kv_head: usize, values: &[f32], cfg: &MinimaxM3Config) {
        let hd = cfg.head_dim;
        let off = (pos * cfg.n_head_kv + kv_head) * hd;
        for (dst, &src) in self.v[off..off + hd].iter_mut().zip(values.iter()) {
            *dst = f32_to_f16_saturating(src);
        }
    }

    pub fn store_idx_k(&mut self, pos: usize, values: &[f32], cfg: &MinimaxM3Config) {
        let off = pos * cfg.indexer_head_dim;
        self.idx_k[off..off + cfg.indexer_head_dim].copy_from_slice(values);
    }
}

/// All state owned by one MiniMax-M3 sequence slot.
#[derive(Debug)]
pub struct SlotState {
    /// Empty if the attention runs on the GPU.
    pub layers: Vec<MsaLayerState>,
    pub pos: usize,
    /// Made for the first token.
    #[cfg(feature = "gpu")]
    pub(crate) gpu: Option<super::gpu::GpuCache>,
}

/// Exact state bytes for `capacity` positions (validated).
pub fn state_bytes(cfg: &MinimaxM3Config, capacity: usize) -> Result<usize, EngineError> {
    cfg.validate_capacity(capacity)
}

impl SlotState {
    pub fn new(cfg: &MinimaxM3Config, capacity: usize) -> Result<Self, EngineError> {
        cfg.validate_capacity(capacity)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            layers.push(MsaLayerState::new(cfg, capacity)?);
        }
        Ok(Self {
            layers,
            ..Self::without_layers()
        })
    }

    /// For the attention on the GPU.
    pub(crate) fn without_layers() -> Self {
        Self {
            layers: Vec::new(),
            pos: 0,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Resize to `capacity` positions, keeping the current sequence.
    pub fn resize(&mut self, cfg: &MinimaxM3Config, capacity: usize) -> Result<(), EngineError> {
        cfg.validate_capacity(capacity)?;
        for layer in &mut self.layers {
            layer.resize(cfg, capacity, self.pos)?;
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Rewind to `pos` (must not exceed the current position). Forward passes
    /// overwrite positions before reading them, so no replay is required.
    pub fn truncate(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Inference(format!(
                "minimaxm3 rewind position {pos} exceeds current position {}",
                self.pos
            )));
        }
        self.pos = pos;
        Ok(())
    }

    pub fn byte_size(&self, cfg: &MinimaxM3Config, capacity: usize) -> Result<usize, EngineError> {
        state_bytes(cfg, capacity)
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::synthetic_config;
    use super::*;

    #[test]
    fn slot_state_allocates_and_rewinds() {
        let cfg = synthetic_config();
        let mut state = SlotState::new(&cfg, 16).unwrap();
        assert_eq!(state.layers.len(), cfg.n_layer);
        assert_eq!(
            state.byte_size(&cfg, 16).unwrap(),
            cfg.state_bytes(16).unwrap()
        );
        // 2 layers * 16 positions * (128 f16 KV bytes + 64 f32 idx bytes)
        assert_eq!(state.byte_size(&cfg, 16).unwrap(), 16 * 384);
        for layer in &state.layers {
            assert_eq!(layer.k.len(), 16 * cfg.n_head_kv * cfg.head_dim);
            assert_eq!(layer.v.len(), 16 * cfg.n_head_kv * cfg.head_dim);
            assert_eq!(layer.idx_k.len(), 16 * cfg.indexer_head_dim);
        }
        state.layers[0].store_k(3, 1, &vec![1.5; cfg.head_dim], &cfg);
        assert_eq!(state.layers[0].k_at(3, 1, &cfg)[0], f16::from_f32(1.5));
        state.pos = 5;
        state.truncate(2).unwrap();
        assert_eq!(state.pos, 2);
        assert!(state.truncate(6).is_err());
        state.reset();
        assert_eq!(state.pos, 0);
    }

    #[test]
    fn capacity_guards_reject_zero_and_oversized_contexts() {
        let cfg = synthetic_config();
        assert!(SlotState::new(&cfg, 0).is_err());
        assert!(SlotState::new(&cfg, usize::MAX / 2).is_err());
        assert_eq!(state_bytes(&cfg, 1 << 20).unwrap(), 384 << 20);
    }

    #[test]
    fn f16_conversion_saturates() {
        assert_eq!(f32_to_f16_saturating(1.0e9), half::f16::MAX);
        assert_eq!(f32_to_f16_saturating(-1.0e9), half::f16::MIN);
        assert_eq!(f32_to_f16_saturating(0.5), half::f16::from_f32(0.5));
    }

    #[test]
    fn real_geometry_default_state_bytes() {
        let mut cfg = synthetic_config();
        cfg.n_layer = 60;
        cfg.n_head_kv = 4;
        cfg.head_dim = 128;
        cfg.indexer_head_dim = 128;
        assert_eq!(state_bytes(&cfg, 8192).unwrap(), 1_258_291_200);
    }
}
