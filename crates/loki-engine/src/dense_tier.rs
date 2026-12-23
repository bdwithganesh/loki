//! Explicit byte-budgeted host-RAM LRU tier for dense transformer weight
//! matrices.
//!
//! Dense `gpu+ram` / `cpu+disk` runs can pin selected dense weight tensors in
//! a bounded host-RAM cache instead of relying solely on the mmap/OS page
//! cache. [`DenseHostTier`] wraps [`HostCache`] with:
//!
//! * exact raw tensor bytes copied fallibly (`try_alloc_packed`) from the
//!   mmap-backed GGUF tensor, so cached matvecs are bit-identical to the mmap
//!   path;
//! * a byte budget with LRU eviction; tensors larger than the whole budget are
//!   returned as "uncached" so the caller reads them straight from the mmap
//!   (no copy, no permanent allocation);
//! * thread-safe sharing across engine slots (`Arc<DenseHostTier>`);
//! * `prefetch_tensors` for explicitly pre-populating layers/tensors ahead of
//!   compute (synchronous; the dense path currently uses lazy first-use LRU
//!   fills and keeps mmap demand paging as the implicit prefetch floor).
//!
//! The tier holds only when explicitly enabled (for example dense `gpu+ram`
//! with `--ram-budget-mib`, or `--low-memory` automatic defaults); default
//! dense runs keep using mmap/OS page cache unchanged.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::host_cache::{try_alloc_packed, HostBytes, HostCache};
use crate::EngineError;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DenseTierStats {
    pub enabled: bool,
    pub budget_bytes: u64,
    pub used_bytes: u64,
    pub entries: u64,
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
    pub loaded_bytes: u64,
    pub bypassed_oversize: u64,
    pub bypassed_disabled: u64,
    pub prefetch_calls: u64,
    pub prefetch_bytes: u64,
}

/// Byte-budgeted host-RAM LRU cache for dense weight tensors.
pub struct DenseHostTier {
    cache: HostCache,
    keys: Mutex<HashMap<String, u64>>,
    next_key: AtomicU64,
    bypassed_disabled: AtomicU64,
    bypassed_oversize: AtomicU64,
    prefetch_calls: AtomicU64,
    prefetch_bytes: AtomicU64,
}

impl std::fmt::Debug for DenseHostTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        f.debug_struct("DenseHostTier")
            .field("budget_bytes", &stats.budget_bytes)
            .field("used_bytes", &stats.used_bytes)
            .field("entries", &stats.entries)
            .finish()
    }
}

impl DenseHostTier {
    /// Create a dense host tier with a byte budget (`0` disables caching).
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            cache: HostCache::new(budget_bytes),
            keys: Mutex::new(HashMap::new()),
            next_key: AtomicU64::new(1),
            bypassed_disabled: AtomicU64::new(0),
            bypassed_oversize: AtomicU64::new(0),
            prefetch_calls: AtomicU64::new(0),
            prefetch_bytes: AtomicU64::new(0),
        }
    }

    pub fn budget_bytes(&self) -> u64 {
        self.cache.budget_bytes()
    }

    pub fn is_enabled(&self) -> bool {
        self.cache.is_enabled()
    }

    fn key_for(&self, name: &str) -> u64 {
        let mut keys = self.keys.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(&key) = keys.get(name) {
            return key;
        }
        let key = self.next_key.fetch_add(1, Ordering::Relaxed);
        keys.insert(name.to_string(), key);
        key
    }

    /// Look up (or fallibly copy into) the cached exact bytes for tensor
    /// `name` from the mmap source `src`.
    ///
    /// Returns `Ok(None)` when the tier is disabled or the tensor is larger
    /// than the whole budget; callers should then read directly from `src`.
    pub fn get_or_copy(&self, name: &str, src: &[u8]) -> Result<Option<HostBytes>, EngineError> {
        if !self.is_enabled() {
            self.bypassed_disabled.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        let key = self.key_for(name);
        if let Some(hit) = self.cache.get(key) {
            return Ok(Some(hit));
        }
        if src.len() as u64 > self.cache.budget_bytes() {
            self.bypassed_oversize.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        let mut buf = try_alloc_packed(src.len(), &format!("dense weight tensor '{name}'"))
            .map_err(|e| EngineError::Inference(e.to_string()))?;
        buf.extend_from_slice(src);
        let shared: HostBytes = Arc::new(buf);
        self.cache
            .insert_shared(key, Arc::clone(&shared))
            .map_err(|e| EngineError::Inference(e.to_string()))?;
        Ok(Some(shared))
    }

    /// Pre-populate the cache with a batch of `(name, source_bytes)` tensors
    /// (for example one dense layer). Returns the number of bytes newly
    /// copied into the cache (already-resident tensors, disabled caches and
    /// oversize tensors are not counted).
    pub fn prefetch_tensors<'a, I>(&self, tensors: I) -> Result<u64, EngineError>
    where
        I: IntoIterator<Item = (&'a str, &'a [u8])>,
    {
        let mut loaded = 0u64;
        for (name, src) in tensors {
            self.prefetch_calls.fetch_add(1, Ordering::Relaxed);
            self.prefetch_bytes
                .fetch_add(src.len() as u64, Ordering::Relaxed);
            if !self.is_enabled() {
                self.bypassed_disabled.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let key = self.key_for(name);
            if self.cache.contains(key) {
                continue;
            }
            if src.len() as u64 > self.cache.budget_bytes() {
                self.bypassed_oversize.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let mut buf = try_alloc_packed(src.len(), &format!("dense weight tensor '{name}'"))
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            buf.extend_from_slice(src);
            let len = buf.len() as u64;
            let shared: HostBytes = Arc::new(buf);
            let outcome = self
                .cache
                .insert_shared(key, shared)
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            if matches!(
                outcome,
                crate::host_cache::InsertOutcome::Stored { resident: true, .. }
            ) {
                loaded = loaded.saturating_add(len);
            }
        }
        Ok(loaded)
    }

    pub fn stats(&self) -> DenseTierStats {
        let host = self.cache.stats();
        DenseTierStats {
            enabled: host.budget_bytes > 0,
            budget_bytes: host.budget_bytes,
            used_bytes: host.used_bytes,
            entries: host.entries,
            hits: host.hits,
            misses: host.misses,
            inserts: host.inserts,
            evictions: host.evictions,
            evicted_bytes: host.evicted_bytes,
            loaded_bytes: host.loaded_bytes,
            bypassed_oversize: host
                .bypassed_oversize
                .saturating_add(self.bypassed_oversize.load(Ordering::Relaxed)),
            bypassed_disabled: host
                .bypassed_disabled
                .saturating_add(self.bypassed_disabled.load(Ordering::Relaxed)),
            prefetch_calls: self.prefetch_calls.load(Ordering::Relaxed),
            prefetch_bytes: self.prefetch_bytes.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(tag: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| tag.wrapping_add((i.wrapping_mul(37) % 251) as u8))
            .collect()
    }

    #[test]
    fn dense_tier_is_byte_exact_and_hits_after_first_load() {
        let tier = DenseHostTier::new(1024);
        let src = bytes(7, 300);
        let first = tier
            .get_or_copy("blk.0.attn_q.weight", &src)
            .unwrap()
            .unwrap();
        assert_eq!(first.as_slice(), src.as_slice());
        let second = tier
            .get_or_copy("blk.0.attn_q.weight", &[0xFF; 300])
            .unwrap()
            .unwrap();
        assert_eq!(
            second.as_slice(),
            src.as_slice(),
            "cache hit must not recopy"
        );
        let st = tier.stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 1);
        assert_eq!(st.entries, 1);
        assert_eq!(st.used_bytes, 300);
        assert!(st.enabled);
    }

    #[test]
    fn dense_tier_bounds_lru_evictions_and_bypasses_oversize_or_disabled() {
        let tier = DenseHostTier::new(16);
        let a = bytes(1, 8);
        let b = bytes(2, 8);
        let c = bytes(3, 8);
        assert!(tier.get_or_copy("a", &a).unwrap().is_some());
        assert!(tier.get_or_copy("b", &b).unwrap().is_some());
        // Touch a so b becomes LRU.
        assert!(tier.get_or_copy("a", &a).unwrap().is_some());
        assert!(tier.get_or_copy("c", &c).unwrap().is_some());
        let st = tier.stats();
        assert_eq!(st.entries, 2);
        assert_eq!(st.used_bytes, 16);
        assert_eq!(st.evictions, 1);
        // Cache lookup still works for the two survivors; b reloads from src.
        assert_eq!(
            tier.get_or_copy("a", &[]).unwrap().unwrap().as_slice(),
            &a[..]
        );
        assert_eq!(
            tier.get_or_copy("b", &b).unwrap().unwrap().as_slice(),
            &b[..]
        );
        // Oversize tensor is not copied or cached.
        let big = bytes(4, 32);
        assert!(tier.get_or_copy("big", &big).unwrap().is_none());
        let st = tier.stats();
        assert!(st.bypassed_oversize >= 1);
        assert_eq!(st.used_bytes, 16);
        // Disabled tier always yields None and counts the bypass.
        let disabled = DenseHostTier::new(0);
        assert!(!disabled.is_enabled());
        assert!(disabled.get_or_copy("a", &a).unwrap().is_none());
        assert_eq!(disabled.stats().bypassed_disabled, 1);
    }

    #[test]
    fn dense_tier_prefetch_populates_and_shared_threads_stay_bounded() {
        let tier = DenseHostTier::new(8 * 128);
        let names = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"];
        let srcs: Vec<Vec<u8>> = (0..8).map(|i| bytes(i, 128)).collect();
        let loaded = tier
            .prefetch_tensors(
                names
                    .iter()
                    .zip(srcs.iter())
                    .map(|(n, s)| (*n, s.as_slice())),
            )
            .unwrap();
        assert_eq!(loaded, 8 * 128);
        let st = tier.stats();
        assert_eq!(st.entries, 8);
        assert_eq!(st.prefetch_calls, 8);
        assert_eq!(st.prefetch_bytes, 8 * 128);
        // Second prefetch touches hits without growing the cache.
        let before = tier.stats();
        let loaded2 = tier
            .prefetch_tensors(
                names
                    .iter()
                    .zip(srcs.iter())
                    .map(|(n, s)| (*n, s.as_slice())),
            )
            .unwrap();
        assert_eq!(loaded2, 0);
        assert!(tier.stats().hits >= before.hits);
        // Concurrent readers/writers on a smaller budget stay bounded and
        // byte-exact.
        let bounded = Arc::new(DenseHostTier::new(4 * 128));
        let mut handles = Vec::new();
        for t in 0..8usize {
            let tier = Arc::clone(&bounded);
            handles.push(std::thread::spawn(move || {
                for i in 0..64usize {
                    let idx = (t + i) % 8;
                    let src = bytes(idx as u8, 128);
                    let got = tier
                        .get_or_copy(names[idx], &src)
                        .unwrap()
                        .expect("fits budget");
                    assert_eq!(got.as_slice(), src.as_slice());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let st = bounded.stats();
        assert!(st.used_bytes <= st.budget_bytes);
        assert!(st.entries <= 4);
    }

    #[test]
    fn dense_tier_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DenseHostTier>();
        assert_send_sync::<DenseTierStats>();
    }
}
