//! Per-slot KV state for the `mimo2` CPU runner.
//!
//! Full-attention layers keep a lazily grown `[position][kv_head][dim]` f32
//! cache; sliding-window layers keep a fixed ring of `swa_span` rows.

use crate::mimo2::config::Mimo2Config;
use crate::EngineError;

fn state_overflow() -> EngineError {
    EngineError::Inference("mimo2 state size overflow".into())
}

/// KV cache of one full-attention layer.
#[derive(Debug, Clone)]
pub struct FullLayerState {
    /// Keys, `[position][kv_head][head_dim]`.
    pub k: Vec<f32>,
    /// Values, `[position][kv_head][v_head_dim]`.
    pub v: Vec<f32>,
}

impl FullLayerState {
    fn new() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
    }

    /// Number of positions currently materialized in the cache.
    pub fn positions(&self, k_stride: usize) -> usize {
        if k_stride == 0 {
            0
        } else {
            self.k.len() / k_stride
        }
    }

    /// Append/write the key and value rows for `pos`, growing lazily.
    pub fn store(&mut self, pos: usize, k_row: &[f32], v_row: &[f32]) -> Result<(), EngineError> {
        let k_need = pos
            .checked_add(1)
            .and_then(|n| n.checked_mul(k_row.len()))
            .ok_or_else(state_overflow)?;
        let v_need = pos
            .checked_add(1)
            .and_then(|n| n.checked_mul(v_row.len()))
            .ok_or_else(state_overflow)?;
        if self.k.len() < k_need {
            self.k.try_reserve(k_need - self.k.len()).map_err(|e| {
                EngineError::Inference(format!(
                    "mimo2 KV cache growth to {k_need} values failed: {e}; reduce --ctx-size / --max-concurrency"
                ))
            })?;
            self.k.resize(k_need, 0.0);
        }
        if self.v.len() < v_need {
            self.v.try_reserve(v_need - self.v.len()).map_err(|e| {
                EngineError::Inference(format!(
                    "mimo2 KV cache growth to {v_need} values failed: {e}; reduce --ctx-size / --max-concurrency"
                ))
            })?;
            self.v.resize(v_need, 0.0);
        }
        let k_off = pos * k_row.len();
        let v_off = pos * v_row.len();
        self.k[k_off..k_off + k_row.len()].copy_from_slice(k_row);
        self.v[v_off..v_off + v_row.len()].copy_from_slice(v_row);
        Ok(())
    }

    /// Key row for `pos` (length is the layer's key row stride).
    pub fn k_row(&self, pos: usize, k_stride: usize) -> &[f32] {
        let off = pos * k_stride;
        &self.k[off..off + k_stride]
    }

    /// Value row for `pos` (length is the layer's value row stride).
    pub fn v_row(&self, pos: usize, v_stride: usize) -> &[f32] {
        let off = pos * v_stride;
        &self.v[off..off + v_stride]
    }
}

/// Ring-buffer KV cache of one sliding-window layer.
#[derive(Debug, Clone)]
pub struct SwaLayerState {
    /// Keys, `[ring_row][kv_head][head_dim]`.
    pub k: Box<[f32]>,
    /// Values, `[ring_row][kv_head][v_head_dim]`.
    pub v: Box<[f32]>,
}

impl SwaLayerState {
    #[cfg(test)]
    fn new(cfg: &Mimo2Config) -> Self {
        Self::with_rows(cfg, cfg.swa_span)
    }

    #[cfg(test)]
    fn with_rows(cfg: &Mimo2Config, rows: usize) -> Self {
        Self::try_with_rows(cfg, rows).expect("mimo2 test sliding KV allocation")
    }

    fn try_with_rows(cfg: &Mimo2Config, rows: usize) -> Result<Self, EngineError> {
        let k_row = cfg.kv_swa.saturating_mul(cfg.head_dim);
        let v_row = cfg.kv_swa.saturating_mul(cfg.v_head_dim);
        let rows = rows.max(1);
        let k_len = rows.checked_mul(k_row).ok_or_else(state_overflow)?;
        let v_len = rows.checked_mul(v_row).ok_or_else(state_overflow)?;
        let mut k = Vec::new();
        k.try_reserve_exact(k_len).map_err(|e| {
            EngineError::Inference(format!(
                "mimo2 sliding KV ring allocation failed for {k_len} values: {e}; reduce --ctx-size / --max-concurrency"
            ))
        })?;
        k.resize(k_len, 0.0);
        let mut v = Vec::new();
        v.try_reserve_exact(v_len).map_err(|e| {
            EngineError::Inference(format!(
                "mimo2 sliding KV ring allocation failed for {v_len} values: {e}; reduce --ctx-size / --max-concurrency"
            ))
        })?;
        v.resize(v_len, 0.0);
        Ok(Self {
            k: k.into_boxed_slice(),
            v: v.into_boxed_slice(),
        })
    }

    fn reset(&mut self) {
        self.k.fill(0.0);
        self.v.fill(0.0);
    }

    /// Write the key/value rows of `pos` into its ring slot.
    pub fn store(&mut self, pos: usize, span: usize, k_row: &[f32], v_row: &[f32]) {
        debug_assert!(span > 0);
        let slot = pos % span;
        let k_off = slot * k_row.len();
        let v_off = slot * v_row.len();
        self.k[k_off..k_off + k_row.len()].copy_from_slice(k_row);
        self.v[v_off..v_off + v_row.len()].copy_from_slice(v_row);
    }

    /// Key row stored for logical position `pos`.
    pub fn k_row(&self, pos: usize, span: usize, k_stride: usize) -> &[f32] {
        let slot = pos % span;
        let off = slot * k_stride;
        &self.k[off..off + k_stride]
    }

    /// Value row stored for logical position `pos`.
    pub fn v_row(&self, pos: usize, span: usize, v_stride: usize) -> &[f32] {
        let slot = pos % span;
        let off = slot * v_stride;
        &self.v[off..off + v_stride]
    }
}

/// All KV state owned by one sequence slot (text layers only).
///
/// Vectors are indexed by text layer (`0..text_layers`); NextN blocks are not
/// allocated because the CPU runner does not execute them.
#[derive(Debug, Clone)]
pub struct SlotState {
    pub full: Vec<Option<FullLayerState>>,
    pub swa: Vec<Option<SwaLayerState>>,
}

impl SlotState {
    pub fn new(cfg: &Mimo2Config) -> Self {
        Self::try_with_capacity_rows(cfg, cfg.swa_span).expect("mimo2 test KV state allocation")
    }

    /// Allocate each sliding ring with `min(capacity, swa_span)` rows (the
    /// exact-resident formula reported by [`Self::byte_size`]). When
    /// `capacity < swa_span` only positions `< capacity` are ever stored, so
    /// the `pos % swa_span` ring index always lands inside the shorter ring.
    pub fn new_for_capacity(cfg: &Mimo2Config, capacity: usize) -> Self {
        Self::try_new_for_capacity(cfg, capacity).expect("mimo2 test KV state allocation")
    }

    /// Fallible per-slot state allocation for `capacity` positions.
    pub fn try_new_for_capacity(cfg: &Mimo2Config, capacity: usize) -> Result<Self, EngineError> {
        Self::try_with_capacity_rows(cfg, capacity.min(cfg.swa_span))
    }

    fn try_with_capacity_rows(cfg: &Mimo2Config, swa_rows: usize) -> Result<Self, EngineError> {
        let mut full = Vec::new();
        full.try_reserve_exact(cfg.text_layers).map_err(|e| {
            EngineError::Inference(format!("mimo2 KV layer table allocation failed: {e}"))
        })?;
        let mut swa = Vec::new();
        swa.try_reserve_exact(cfg.text_layers).map_err(|e| {
            EngineError::Inference(format!("mimo2 KV layer table allocation failed: {e}"))
        })?;
        for layer in 0..cfg.text_layers {
            if cfg.is_swa(layer) {
                full.push(None);
                swa.push(Some(SwaLayerState::try_with_rows(cfg, swa_rows)?));
            } else {
                full.push(Some(FullLayerState::new()));
                swa.push(None);
            }
        }
        Ok(Self { full, swa })
    }

    /// Fit the sliding rings to `capacity` positions, which is not below the
    /// current one. A ring of another length has not wrapped around yet, so its
    /// rows stay where they are; the full layers grow with the sequence.
    pub fn resize(&mut self, cfg: &Mimo2Config, capacity: usize) {
        let rows = capacity.min(cfg.swa_span).max(1);
        for ring in self.swa.iter_mut().flatten() {
            for (values, row) in [
                (&mut ring.k, cfg.kv_swa * cfg.head_dim),
                (&mut ring.v, cfg.kv_swa * cfg.v_head_dim),
            ] {
                if values.len() != rows * row {
                    let mut resized = std::mem::take(values).into_vec();
                    resized.resize(rows * row, 0.0);
                    *values = resized.into_boxed_slice();
                }
            }
        }
    }

    pub fn reset(&mut self) {
        for state in self.full.iter_mut().flatten() {
            state.reset();
        }
        for state in self.swa.iter_mut().flatten() {
            state.reset();
        }
    }

    pub fn full_layer_count(&self) -> usize {
        self.full.iter().flatten().count()
    }

    pub fn swa_layer_count(&self) -> usize {
        self.swa.iter().flatten().count()
    }

    /// Exact resident bytes for the state at `capacity` positions.
    ///
    /// Full layers reserve `capacity` rows; sliding layers reserve
    /// `min(capacity, swa_span)` rows.
    pub fn byte_size(&self, cfg: &Mimo2Config, capacity: usize) -> usize {
        Self::byte_size_from_layer(self, cfg, capacity, 0)
    }

    /// Exact resident bytes for layers `start_layer..cfg.text_layers`.
    pub fn byte_size_from_layer(
        &self,
        cfg: &Mimo2Config,
        capacity: usize,
        start_layer: usize,
    ) -> usize {
        let start = start_layer.min(cfg.text_layers);
        let full_layers = self.full[start..].iter().flatten().count();
        let swa_layers = self.swa[start..].iter().flatten().count();
        state_layers_bytes(cfg, capacity, full_layers, swa_layers)
    }
}

/// Exact resident bytes for `full_layers` full-attention layers and
/// `swa_layers` sliding-window layers at `capacity` positions (no allocation).
pub fn state_layers_bytes(
    cfg: &Mimo2Config,
    capacity: usize,
    full_layers: usize,
    swa_layers: usize,
) -> usize {
    let full_row = cfg
        .kv_full
        .saturating_mul(cfg.head_dim.saturating_add(cfg.v_head_dim))
        .saturating_mul(std::mem::size_of::<f32>());
    let swa_row = cfg
        .kv_swa
        .saturating_mul(cfg.head_dim.saturating_add(cfg.v_head_dim))
        .saturating_mul(std::mem::size_of::<f32>());
    let full_bytes = full_layers
        .checked_mul(capacity)
        .and_then(|v| v.checked_mul(full_row))
        .unwrap_or(usize::MAX);
    let swa_positions = capacity.min(cfg.swa_span);
    let swa_bytes = swa_layers
        .checked_mul(swa_positions)
        .and_then(|v| v.checked_mul(swa_row))
        .unwrap_or(usize::MAX);
    full_bytes.saturating_add(swa_bytes)
}

/// Exact resident bytes for one slot's text-layer state at `capacity`
/// positions without allocating the state.
pub fn state_bytes_for(cfg: &Mimo2Config, capacity: usize) -> usize {
    state_bytes_from_layer(cfg, capacity, 0)
}

/// Exact resident bytes for text layers `start_layer..cfg.text_layers` at
/// `capacity` positions without allocating the state (hybrid CPU tail).
pub fn state_bytes_from_layer(cfg: &Mimo2Config, capacity: usize, start_layer: usize) -> usize {
    let start = start_layer.min(cfg.text_layers);
    let mut full_layers = 0usize;
    let mut swa_layers = 0usize;
    for layer in start..cfg.text_layers {
        if cfg.is_swa(layer) {
            swa_layers += 1;
        } else {
            full_layers += 1;
        }
    }
    state_layers_bytes(cfg, capacity, full_layers, swa_layers)
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::synthetic_tiny_config;
    use super::*;

    #[test]
    fn slot_state_allocates_text_layers_only_and_matches_byte_formula() {
        let cfg = synthetic_tiny_config();
        let state = SlotState::new(&cfg);
        // Tiny geometry: layer 0 full, layer 1 sliding.
        assert_eq!(state.full_layer_count(), 1);
        assert_eq!(state.swa_layer_count(), 1);
        assert!(state.full[0].is_some() && state.swa[0].is_none());
        assert!(state.full[1].is_none() && state.swa[1].is_some());

        // 1 full layer: kv_full=1 * (16+8) * 4B = 96 B per position.
        // 1 SWA layer: kv_swa=2 * (16+8) * 4B = 192 B per row, span 5 (960 B).
        let cap = 8usize;
        let want = cap * 96 + cfg.swa_span * 192;
        assert_eq!(state.byte_size(&cfg, cap), want);
        // Capacity below the span limits the ring rows.
        assert_eq!(state.byte_size(&cfg, 3), 3 * 96 + 3 * 192);
        // The ring allocation exists from construction (fixed size).
        let ring = state.swa[1].as_ref().unwrap();
        assert_eq!(ring.k.len(), cfg.swa_span * cfg.kv_swa * cfg.head_dim);
        assert_eq!(ring.v.len(), cfg.swa_span * cfg.kv_swa * cfg.v_head_dim);
    }

    #[test]
    fn full_state_grows_lazily_and_rewrite_overwrites() {
        let mut st = FullLayerState::new();
        let krow = [1.0f32, 2.0, 3.0];
        let vrow = [4.0f32, 5.0];
        for pos in 0..3 {
            st.store(pos, &krow, &vrow).unwrap();
        }
        assert_eq!(st.positions(3), 3);
        assert_eq!(st.k_row(1, 3), &krow);
        assert_eq!(st.v_row(2, 2), &vrow);
        st.store(1, &[9.0, 9.0, 9.0], &[8.0, 8.0]).unwrap();
        assert_eq!(st.k_row(1, 3), &[9.0, 9.0, 9.0]);
        assert_eq!(st.k_row(2, 3), &krow);
        st.reset();
        assert_eq!(st.positions(3), 0);
        assert!(st.k.is_empty() && st.v.is_empty());
    }

    #[test]
    fn slot_state_capacity_shorter_than_window_allocates_exact_rows() {
        let cfg = synthetic_tiny_config();
        let state = SlotState::new_for_capacity(&cfg, 3);
        // One full layer lazy cache (0 resident rows yet) + one 3-row ring.
        let ring = state.swa[1].as_ref().unwrap();
        assert_eq!(ring.k.len(), 3 * cfg.kv_swa * cfg.head_dim);
        assert_eq!(ring.v.len(), 3 * cfg.kv_swa * cfg.v_head_dim);
        assert_eq!(
            state.byte_size(&cfg, 3),
            3 * 96 + 3 * 192,
            "accounting must match the actual 3-row ring allocation"
        );
        // At capacity >= span the full 5-row ring is allocated.
        let state = SlotState::new_for_capacity(&cfg, 8);
        let ring = state.swa[1].as_ref().unwrap();
        assert_eq!(ring.k.len(), cfg.swa_span * cfg.kv_swa * cfg.head_dim);
        assert_eq!(state.byte_size(&cfg, 8), 8 * 96 + cfg.swa_span * 192);
    }

    #[test]
    fn swa_ring_wraps_and_reads_logical_positions_by_modulo() {
        let cfg = synthetic_tiny_config();
        let mut st = SwaLayerState::new(&cfg);
        let span = cfg.swa_span;
        assert_eq!(span, 5);
        let k_stride = 3usize;
        let v_stride = 2usize;
        // Write 8 logical positions; positions 0..=2 are overwritten by 5..=7.
        for pos in 0..8usize {
            let krow: Vec<f32> = (0..k_stride)
                .map(|d| pos as f32 * 10.0 + d as f32)
                .collect();
            let vrow: Vec<f32> = (0..v_stride).map(|d| -(pos as f32) - d as f32).collect();
            st.store(pos, span, &krow, &vrow);
        }
        // The last `span` logical positions survive in their ring slots.
        for pos in 3..8usize {
            let want_k: Vec<f32> = (0..k_stride)
                .map(|d| pos as f32 * 10.0 + d as f32)
                .collect();
            let want_v: Vec<f32> = (0..v_stride).map(|d| -(pos as f32) - d as f32).collect();
            assert_eq!(st.k_row(pos, span, k_stride), want_k.as_slice());
            assert_eq!(st.v_row(pos, span, v_stride), want_v.as_slice());
        }
        // Logical position 0 now aliases position 5 in the ring.
        assert_eq!(st.k_row(0, span, k_stride), st.k_row(5, span, k_stride));
        st.reset();
        assert!(st.k.iter().all(|&v| v == 0.0));
        assert!(st.v.iter().all(|&v| v == 0.0));
    }
}
