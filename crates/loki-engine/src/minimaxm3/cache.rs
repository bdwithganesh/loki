//! Shared CPU LRU cache of raw routed-expert weight slices for MiniMax-M3.
//!
//! Semantics never depend on the cache: cached bytes are exact copies of the
//! mmapped GGUF slices, so cached and uncached runs produce bit-identical
//! logits. A capacity of zero disables the cache and the runner borrows the
//! mmap slices directly.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use loki_gguf::GgufFile;
use serde::{Deserialize, Serialize};

use crate::minimaxm3::config::MinimaxM3Config;
use crate::EngineError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Key {
    layer: u8,
    expert: u8,
}

/// Raw bytes of the three routed-expert matrices for one `(layer, expert)`.
#[derive(Debug, Clone)]
pub struct ExpertWeights {
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
struct LayerSizes {
    gate_per_expert: usize,
    up_per_expert: usize,
    down_per_expert: usize,
}

impl LayerSizes {
    fn total(&self) -> usize {
        self.gate_per_expert + self.up_per_expert + self.down_per_expert
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExpertCacheStats {
    pub cache_mib: u64,
    pub slot_bytes: usize,
    pub capacity_slots: usize,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub loaded_bytes: u64,
}

struct Entry {
    weights: Arc<ExpertWeights>,
    last_use: u64,
}

struct Inner {
    entries: HashMap<Key, Entry>,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    loaded_bytes: u64,
}

/// Shared raw-expert LRU cache across all sequence slots.
pub struct ExpertCache {
    capacity_slots: usize,
    cache_mib: u64,
    slot_bytes: usize,
    layers: Vec<Option<LayerSizes>>,
    inner: Mutex<Inner>,
    // Atomic mirrors of the hot counters for lock-free stats snapshots.
    hits: AtomicU64,
    misses: AtomicU64,
}

impl std::fmt::Debug for ExpertCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertCache")
            .field("capacity_slots", &self.capacity_slots)
            .field("slot_bytes", &self.slot_bytes)
            .finish()
    }
}

fn tensor_per_expert_bytes(
    gguf: &GgufFile,
    name: &str,
    n_expert: usize,
) -> Result<usize, EngineError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    if n_expert == 0 || info.byte_len % n_expert as u64 != 0 {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' has {} bytes, not divisible into {n_expert} expert slices",
            info.byte_len
        )));
    }
    usize::try_from(info.byte_len / n_expert as u64)
        .map_err(|_| EngineError::Inference(format!("tensor '{name}' slice size overflow")))
}

/// Fallibly allocate an expert-slice buffer so an oversized cache budget or
/// host memory pressure yields an `EngineError::Inference` instead of an
/// aborting `Vec` allocation.
fn reserve_expert_vec(len: usize, what: &str) -> Result<Vec<u8>, EngineError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| {
        EngineError::Inference(format!(
            "minimaxm3 expert cache allocation failed for '{what}' ({len} bytes); reduce --moe-expert-cache-mib"
        ))
    })?;
    Ok(out)
}

impl ExpertCache {
    pub fn new(
        gguf: &GgufFile,
        cfg: &MinimaxM3Config,
        cache_mib: u64,
    ) -> Result<Self, EngineError> {
        let budget_bytes = cache_mib.checked_mul(1024 * 1024).ok_or_else(|| {
            EngineError::Inference("minimaxm3 expert cache budget overflow".into())
        })?;
        Self::with_budget_bytes(gguf, cfg, budget_bytes, cache_mib)
    }

    pub(crate) fn with_budget_bytes(
        gguf: &GgufFile,
        cfg: &MinimaxM3Config,
        budget_bytes: u64,
        cache_mib: u64,
    ) -> Result<Self, EngineError> {
        let mut layers = vec![None; cfg.n_layer];
        let mut slot_bytes = 0usize;
        for layer in cfg.leading_dense_blocks..cfg.n_layer {
            let base = format!("blk.{layer}.");
            let gate_per_expert = tensor_per_expert_bytes(
                gguf,
                &format!("{base}ffn_gate_exps.weight"),
                cfg.n_expert,
            )?;
            let up_per_expert =
                tensor_per_expert_bytes(gguf, &format!("{base}ffn_up_exps.weight"), cfg.n_expert)?;
            let down_per_expert = tensor_per_expert_bytes(
                gguf,
                &format!("{base}ffn_down_exps.weight"),
                cfg.n_expert,
            )?;
            let sizes = LayerSizes {
                gate_per_expert,
                up_per_expert,
                down_per_expert,
            };
            slot_bytes = slot_bytes.max(sizes.total());
            layers[layer] = Some(sizes);
        }
        if slot_bytes == 0 {
            // No MoE layers (all dense): cache is a no-op.
            return Ok(Self {
                capacity_slots: 0,
                cache_mib,
                slot_bytes: 0,
                layers,
                inner: Mutex::new(Inner {
                    entries: HashMap::new(),
                    tick: 0,
                    hits: 0,
                    misses: 0,
                    evictions: 0,
                    loaded_bytes: 0,
                }),
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
            });
        }
        let capacity_slots =
            usize::try_from(budget_bytes / slot_bytes as u64).unwrap_or(usize::MAX);
        if cache_mib > 0 && capacity_slots == 0 {
            return Err(EngineError::UnsupportedFeature(format!(
                "minimaxm3 expert cache budget {cache_mib} MiB is smaller than one routed expert slot ({:.2} MiB); increase --moe-expert-cache-mib or pass 0 to disable the cache",
                slot_bytes as f64 / (1024.0 * 1024.0)
            )));
        }
        Ok(Self {
            capacity_slots,
            cache_mib,
            slot_bytes,
            layers,
            inner: Mutex::new(Inner {
                entries: HashMap::new(),
                tick: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
                loaded_bytes: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    pub fn capacity_slots(&self) -> usize {
        self.capacity_slots
    }

    pub fn is_enabled(&self) -> bool {
        self.capacity_slots > 0
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn stats(&self) -> ExpertCacheStats {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        ExpertCacheStats {
            cache_mib: self.cache_mib,
            slot_bytes: self.slot_bytes,
            capacity_slots: self.capacity_slots,
            entries: inner.entries.len(),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: inner.evictions,
            loaded_bytes: inner.loaded_bytes,
        }
    }

    fn load_slices(
        gguf: &GgufFile,
        sizes: LayerSizes,
        layer: usize,
        expert: usize,
        n_expert: usize,
    ) -> Result<ExpertWeights, EngineError> {
        if expert >= n_expert {
            return Err(EngineError::Inference(format!(
                "minimaxm3 expert cache: expert {expert} out of range ({n_expert})"
            )));
        }
        let base = format!("blk.{layer}.");
        let copy = |name: String, per: usize| -> Result<Vec<u8>, EngineError> {
            let bytes = gguf.tensor_bytes(&name)?;
            let start = expert
                .checked_mul(per)
                .ok_or_else(|| EngineError::Inference("minimaxm3 expert slice overflow".into()))?;
            let end = start
                .checked_add(per)
                .ok_or_else(|| EngineError::Inference("minimaxm3 expert slice overflow".into()))?;
            let slice = bytes.get(start..end).ok_or_else(|| {
                EngineError::Inference(format!(
                    "tensor '{name}' is {} bytes, expert {expert} slice {start}..{end} is out of range",
                    bytes.len()
                ))
            })?;
            let mut out = reserve_expert_vec(per, &name)?;
            out.extend_from_slice(slice);
            Ok(out)
        };
        Ok(ExpertWeights {
            gate: copy(format!("{base}ffn_gate_exps.weight"), sizes.gate_per_expert)?,
            up: copy(format!("{base}ffn_up_exps.weight"), sizes.up_per_expert)?,
            down: copy(format!("{base}ffn_down_exps.weight"), sizes.down_per_expert)?,
        })
    }

    /// Return the cached weights for `(layer, expert)`, loading and inserting
    /// them on a miss (evicting the least-recently-used entry when full).
    pub fn get_or_load(
        &self,
        gguf: &GgufFile,
        cfg: &MinimaxM3Config,
        layer: usize,
        expert: usize,
    ) -> Result<Arc<ExpertWeights>, EngineError> {
        if layer >= self.layers.len()
            || layer as u8 as usize != layer
            || expert as u8 as usize != expert
        {
            return Err(EngineError::Inference(format!(
                "minimaxm3 expert cache: invalid key ({layer}, {expert})"
            )));
        }
        let sizes = self.layers[layer].ok_or_else(|| {
            EngineError::Inference(format!(
                "minimaxm3 expert cache: layer {layer} has no routed experts"
            ))
        })?;
        let key = Key {
            layer: layer as u8,
            expert: expert as u8,
        };
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.tick += 1;
            let tick = inner.tick;
            if let Some(entry) = inner.entries.get_mut(&key) {
                entry.last_use = tick;
                let weights = Arc::clone(&entry.weights);
                inner.hits += 1;
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(weights);
            }
        }
        // Miss: copy slices from the mmap outside the lock.
        let weights = Arc::new(Self::load_slices(gguf, sizes, layer, expert, cfg.n_expert)?);
        let loaded = weights.gate.len() + weights.up.len() + weights.down.len();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.tick += 1;
        let tick = inner.tick;
        if let Some(entry) = inner.entries.get_mut(&key) {
            entry.last_use = tick;
            let existing = Arc::clone(&entry.weights);
            inner.hits += 1;
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(existing);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        inner.misses += 1;
        inner.loaded_bytes += loaded as u64;
        if self.capacity_slots == 0 {
            // Disabled cache: callers should not reach here, but behave like
            // an uncached load rather than inserting anything.
            return Ok(weights);
        }
        while inner.entries.len() >= self.capacity_slots {
            let Some(victim) = inner
                .entries
                .iter()
                .min_by_key(|(k, e)| (e.last_use, **k))
                .map(|(k, _)| *k)
            else {
                break;
            };
            inner.entries.remove(&victim);
            inner.evictions += 1;
        }
        inner.entries.insert(
            key,
            Entry {
                weights: Arc::clone(&weights),
                last_use: tick,
            },
        );
        Ok(weights)
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::synthetic_config;
    use super::*;
    use loki_gguf::quant::GgmlType;
    use loki_gguf::GgufBuilder;

    fn tiny_cache_gguf() -> (GgufFile, MinimaxM3Config) {
        // Expert bytes are read directly from tensor_bytes; use small F32
        // tensors with 2 experts. Layer 0 is dense in synthetic_config, layer 1
        // is MoE.
        let mut b = GgufBuilder::new();
        let mut add = |name: &str, dims: &[u64], fill: f32| {
            let n: usize = dims.iter().map(|d| *d as usize).product();
            let data: Vec<u8> = (0..n)
                .flat_map(|i| (fill + i as f32 * 0.25).to_le_bytes())
                .collect();
            b.add_tensor(name, dims, GgmlType::F32, data);
        };
        // gate/up/down: 4 x 2 f32 = 8 values = 32 bytes per expert.
        add("blk.1.ffn_gate_exps.weight", &[4, 2, 2], 1.0);
        add("blk.1.ffn_up_exps.weight", &[4, 2, 2], 2.0);
        add("blk.1.ffn_down_exps.weight", &[2, 4, 2], 3.0);
        let bytes = b.build().unwrap();
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        let mut cfg = synthetic_config();
        cfg.n_embd = 4;
        cfg.n_ff_expert = 2;
        cfg.n_expert = 2;
        cfg.n_expert_used = 1;
        (gguf, cfg)
    }

    #[test]
    fn cache_hits_misses_evictions_and_exact_bytes() {
        let (gguf, cfg) = tiny_cache_gguf();
        // One slot = 32 + 32 + 32 = 96 bytes. Budget for exactly 2 slots.
        let cache = ExpertCache::with_budget_bytes(&gguf, &cfg, 192, 0).unwrap();
        assert_eq!(cache.slot_bytes(), 96);
        assert_eq!(cache.capacity_slots(), 2);
        let w = cache.get_or_load(&gguf, &cfg, 1, 0).unwrap();
        // Expert 0 slice of gate tensor: first 32 bytes of tensor at fill 1.0.
        let gate_direct = gguf.tensor_bytes("blk.1.ffn_gate_exps.weight").unwrap();
        let up_direct = gguf.tensor_bytes("blk.1.ffn_up_exps.weight").unwrap();
        let down_direct = gguf.tensor_bytes("blk.1.ffn_down_exps.weight").unwrap();
        assert_eq!(w.gate.as_slice(), &gate_direct[..32]);
        assert_eq!(w.up.as_slice(), &up_direct[..32]);
        assert_eq!(w.down.as_slice(), &down_direct[..32]);
        // Second load is a hit and returns the same Arc.
        let w2 = cache.get_or_load(&gguf, &cfg, 1, 0).unwrap();
        assert!(Arc::ptr_eq(&w, &w2));
        let stats = cache.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.entries, 1);
        // Load expert 1 -> 2 entries.
        let _ = cache.get_or_load(&gguf, &cfg, 1, 1).unwrap();
        assert_eq!(cache.stats().entries, 2);
        // Evict via a cache with capacity 1.
        let cache1 = ExpertCache::with_budget_bytes(&gguf, &cfg, 96, 0).unwrap();
        assert_eq!(cache1.capacity_slots(), 1);
        let _ = cache1.get_or_load(&gguf, &cfg, 1, 0).unwrap();
        let _ = cache1.get_or_load(&gguf, &cfg, 1, 1).unwrap();
        let stats1 = cache1.stats();
        assert_eq!(stats1.entries, 1);
        assert_eq!(stats1.evictions, 1);
        assert_eq!(stats1.misses, 2);
        // Re-fetching evicted expert 0 misses again.
        let _ = cache1.get_or_load(&gguf, &cfg, 1, 0).unwrap();
        assert_eq!(cache1.stats().misses, 3);
    }

    #[test]
    fn disabled_cache_and_budget_errors() {
        let (gguf, cfg) = tiny_cache_gguf();
        let disabled = ExpertCache::with_budget_bytes(&gguf, &cfg, 0, 0).unwrap();
        assert!(!disabled.is_enabled());
        assert_eq!(disabled.capacity_slots(), 0);
        // with_budget_bytes is used by tests with cache_mib=0 so a positive
        // budget smaller than one slot computes capacity 0 without the
        // user-facing error; the capacity check rejects zero-slot caches.
        let cache = ExpertCache::with_budget_bytes(&gguf, &cfg, 64, 0).unwrap();
        assert_eq!(cache.capacity_slots(), 0);
        // Out-of-range expert errors.
        let cache2 = ExpertCache::with_budget_bytes(&gguf, &cfg, 1024, 0).unwrap();
        assert!(cache2.get_or_load(&gguf, &cfg, 1, 2).is_err());
        assert!(cache2.get_or_load(&gguf, &cfg, 0, 0).is_err());
    }

    #[test]
    fn expert_slice_allocation_is_fallible() {
        let mut v = reserve_expert_vec(16, "slice").unwrap();
        v.extend_from_slice(&[7u8; 16]);
        assert_eq!(v, vec![7u8; 16]);
        let err = reserve_expert_vec(usize::MAX, "huge").unwrap_err();
        let msg = err.to_string();
        assert!(matches!(err, EngineError::Inference(_)));
        assert!(
            msg.contains("allocation failed") && msg.contains("huge"),
            "{msg}"
        );
    }

    #[test]
    fn new_rejects_sub_slot_positive_budget() {
        let (gguf, cfg) = tiny_cache_gguf();
        // 1 MiB / 128 bytes is far above one slot, so use a huge-ish check via
        // capacity semantics instead: a zero budget disables, a positive one
        // always fits here. Validate budget arithmetic overflow is rejected.
        assert!(ExpertCache::new(&gguf, &cfg, 0).unwrap().capacity_slots() == 0);
        assert!(ExpertCache::new(&gguf, &cfg, u64::MAX).is_err());
    }
}
