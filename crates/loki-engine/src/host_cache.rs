//! Generic, reusable host-RAM LRU tier for packed weights / routed experts.
//!
//! [`HostCache`] is a byte-budgeted, fallible LRU cache over opaque packed byte
//! buffers keyed by a `u64` key (for example a flattened MoE expert key
//! `layer * n_expert + expert`, or a dense weight-slab key). It is:
//!
//! * **fallible**: capacity/budget math is checked, and callers allocate packed
//!   buffers with [`try_reserve_exact`](Vec::try_reserve_exact) before calling
//!   [`HostCache::insert`];
//! * **byte-budgeted**: inserting evicts least-recently-used entries until the
//!   new entry fits, and oversized entries are bypassed (never cached) and
//!   counted;
//! * **thread-safe**: a single cache can be shared across all engine slots via
//!   `Arc`; concurrent misses may load duplicates outside the lock, and the
//!   insert double-check keeps one canonical copy per key;
//! * **cache-invariant**: cached bytes are exact copies of the source bytes, so
//!   callers that copy from the cache never alter numerical results.
//!
//! [`HostSlabPool`] complements the cache with fallibly allocated, 4 KiB-aligned
//! staging slabs that can be checked out and recycled (e.g. for overlapped
//! reads or pinned host staging). It is independent of the cache so callers can
//! use either primitive alone.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use loki_io::AlignedBuffer;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const HOST_MIB: u64 = 1024 * 1024;

/// Packed bytes returned by [`HostCache`]; cheap to clone and shared across slots.
pub type HostBytes = Arc<Vec<u8>>;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum HostCacheError {
    #[error("host cache budget {0} MiB overflows a 64-bit byte count")]
    BudgetOverflow(u64),
    #[error("host cache allocation failed for {what} ({bytes} bytes)")]
    AllocationFailed { what: String, bytes: usize },
    #[error(
        "host cache budget {budget_bytes} bytes is smaller than one entry ({entry_bytes} bytes)"
    )]
    BudgetTooSmall { budget_bytes: u64, entry_bytes: u64 },
    #[error("staging slab size {slab_bytes} bytes must be a positive multiple of 4096")]
    InvalidSlabSize { slab_bytes: usize },
    #[error("staging slab pool requires at least one slot (got {slots})")]
    InvalidSlabCount { slots: usize },
}

/// Convert a MiB budget to bytes with overflow checking.
pub fn host_budget_bytes_from_mib(mib: u64) -> Result<u64, HostCacheError> {
    mib.checked_mul(HOST_MIB)
        .ok_or(HostCacheError::BudgetOverflow(mib))
}

/// Fallibly allocate a raw packed buffer of `len` bytes.
pub fn try_alloc_packed(len: usize, what: &str) -> Result<Vec<u8>, HostCacheError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| HostCacheError::AllocationFailed {
            what: what.to_string(),
            bytes: len,
        })?;
    Ok(out)
}

/// Fallibly copy `src` into a packed buffer.
pub fn try_pack_bytes(src: &[u8], what: &str) -> Result<Vec<u8>, HostCacheError> {
    let mut out = try_alloc_packed(src.len(), what)?;
    out.extend_from_slice(src);
    Ok(out)
}

/// Result of a successful load through the cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InsertOutcome {
    /// Entry is resident (or was bypassed because the cache is disabled or the
    /// entry exceeds the whole budget). `resident == false` means bypassed.
    Stored { resident: bool, evicted: u64 },
}

/// Snapshot of host-cache counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostCacheStats {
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
}

struct Entry {
    bytes: HostBytes,
    tick: u64,
}

struct Inner {
    entries: HashMap<u64, Entry>,
    /// Recency index: tick -> key (oldest first).
    order: BTreeMap<u64, u64>,
    tick: u64,
    stats: HostCacheStats,
}

/// Byte-budgeted thread-safe LRU cache for packed host bytes.
///
/// When `recycle_buffers > 0`, evicted entry buffers whose `Arc` is no longer
/// shared are retained in a small bounded free list so callers can reuse their
/// capacity for the next packed entry without re-faulting fresh pages.
pub struct HostCache {
    budget_bytes: u64,
    recycle_buffers: usize,
    recycled: Mutex<Vec<Vec<u8>>>,
    inner: Mutex<Inner>,
}

impl std::fmt::Debug for HostCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        f.debug_struct("HostCache")
            .field("budget_bytes", &self.budget_bytes)
            .field("used_bytes", &stats.used_bytes)
            .field("entries", &stats.entries)
            .finish()
    }
}

impl HostCache {
    /// Create a cache with a byte budget (`0` disables caching; every insert is
    /// bypassed and counted).
    pub fn new(budget_bytes: u64) -> Self {
        Self::with_recycle(budget_bytes, 0)
    }

    /// Like [`HostCache::new`] but also retains up to `recycle_buffers` evicted
    /// packed buffers for reuse through [`HostCache::take_buffer`].
    pub fn with_recycle(budget_bytes: u64, recycle_buffers: usize) -> Self {
        Self {
            budget_bytes,
            recycle_buffers,
            recycled: Mutex::new(Vec::new()),
            inner: Mutex::new(Inner {
                entries: HashMap::new(),
                order: BTreeMap::new(),
                tick: 0,
                stats: HostCacheStats {
                    budget_bytes,
                    ..HostCacheStats::default()
                },
            }),
        }
    }

    /// Create a cache from a MiB budget (checked for overflow).
    pub fn with_mib(mib: u64) -> Result<Self, HostCacheError> {
        Ok(Self::new(host_budget_bytes_from_mib(mib)?))
    }

    /// Take a cleared recycled buffer with at least `len` bytes of capacity,
    /// if one is available. The buffer is meant to be filled with
    /// `extend_from_slice` up to `len` bytes and inserted back into the cache.
    pub fn take_buffer(&self, len: usize) -> Option<Vec<u8>> {
        if self.recycle_buffers == 0 || len == 0 {
            return None;
        }
        let mut pool = self.recycled.lock().unwrap_or_else(|p| p.into_inner());
        let idx = pool.iter().position(|v| v.capacity() >= len)?;
        let mut v = pool.swap_remove(idx);
        drop(pool);
        v.clear();
        Some(v)
    }

    fn recycle_bytes(&self, bytes: HostBytes) {
        if self.recycle_buffers == 0 {
            return;
        }
        if let Ok(mut v) = Arc::try_unwrap(bytes) {
            v.clear();
            let mut pool = self.recycled.lock().unwrap_or_else(|p| p.into_inner());
            if pool.len() < self.recycle_buffers {
                pool.push(v);
            }
        }
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn is_enabled(&self) -> bool {
        self.budget_bytes > 0
    }

    /// Number of whole `entry_bytes` entries the budget can hold (saturating).
    pub fn capacity_slots(&self, entry_bytes: u64) -> u64 {
        if entry_bytes == 0 {
            return 0;
        }
        self.budget_bytes / entry_bytes
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Look up `key`, updating recency on a hit.
    pub fn get(&self, key: u64) -> Option<HostBytes> {
        let mut inner = self.lock();
        let tick = inner.tick.wrapping_add(1);
        let (bytes, old_tick) = match inner.entries.get_mut(&key) {
            Some(entry) => {
                let old_tick = entry.tick;
                entry.tick = tick;
                (Arc::clone(&entry.bytes), old_tick)
            }
            None => {
                inner.stats.misses += 1;
                return None;
            }
        };
        inner.stats.hits += 1;
        inner.tick = tick;
        inner.order.remove(&old_tick);
        inner.order.insert(tick, key);
        Some(bytes)
    }

    /// Look up `key` without changing recency or hit/miss counters.
    pub fn peek(&self, key: u64) -> Option<HostBytes> {
        let inner = self.lock();
        inner.entries.get(&key).map(|e| Arc::clone(&e.bytes))
    }

    /// True if `key` is resident.
    pub fn contains(&self, key: u64) -> bool {
        self.lock().entries.contains_key(&key)
    }

    /// Insert `bytes` under `key`, evicting LRU entries as needed.
    ///
    /// * A disabled cache or an entry larger than the whole budget is bypassed
    ///   (`resident == false`) and counted; the entry is **not** returned here,
    ///   callers hold their own `Arc` in that case.
    /// * Replacing an existing key updates its value and recency without
    ///   counting an eviction.
    pub fn insert(&self, key: u64, bytes: Vec<u8>) -> Result<InsertOutcome, HostCacheError> {
        self.insert_shared(key, Arc::new(bytes))
    }

    /// Insert an already shared packed buffer without copying it. On bypass
    /// (disabled cache or oversize entry) the caller still owns `packed`.
    pub fn insert_shared(
        &self,
        key: u64,
        packed: HostBytes,
    ) -> Result<InsertOutcome, HostCacheError> {
        let len = packed.len() as u64;
        let mut dropped: Vec<HostBytes> = Vec::new();
        let outcome = {
            let mut inner = self.lock();
            if self.budget_bytes == 0 {
                inner.stats.bypassed_disabled += 1;
                return Ok(InsertOutcome::Stored {
                    resident: false,
                    evicted: 0,
                });
            }
            if len > self.budget_bytes {
                inner.stats.bypassed_oversize += 1;
                return Ok(InsertOutcome::Stored {
                    resident: false,
                    evicted: 0,
                });
            }
            let mut evicted = 0u64;
            // Replace an existing key first (frees its old budget).
            if let Some(old) = inner.entries.remove(&key) {
                inner.order.remove(&old.tick);
                inner.stats.used_bytes = inner
                    .stats
                    .used_bytes
                    .saturating_sub(old.bytes.len() as u64);
                dropped.push(old.bytes);
            }
            while inner.stats.used_bytes.saturating_add(len) > self.budget_bytes {
                let Some((&old_tick, &victim)) = inner.order.iter().next() else {
                    break;
                };
                inner.order.remove(&old_tick);
                if let Some(old) = inner.entries.remove(&victim) {
                    let old_len = old.bytes.len() as u64;
                    inner.stats.used_bytes = inner.stats.used_bytes.saturating_sub(old_len);
                    inner.stats.evictions += 1;
                    inner.stats.evicted_bytes = inner.stats.evicted_bytes.saturating_add(old_len);
                    evicted += 1;
                    dropped.push(old.bytes);
                }
            }
            let tick = inner.tick.wrapping_add(1);
            inner.tick = tick;
            inner.order.insert(tick, key);
            inner.stats.used_bytes = inner.stats.used_bytes.saturating_add(len);
            inner.stats.inserts += 1;
            inner.stats.loaded_bytes = inner.stats.loaded_bytes.saturating_add(len);
            inner.entries.insert(
                key,
                Entry {
                    bytes: packed,
                    tick,
                },
            );
            InsertOutcome::Stored {
                resident: true,
                evicted,
            }
        };
        for bytes in dropped {
            self.recycle_bytes(bytes);
        }
        Ok(outcome)
    }

    /// Return `key` from the cache, or run `loader` outside the lock and insert
    /// the result. Concurrent misses for the same key may both call `loader`;
    /// the second insert replaces the first (one canonical copy remains).
    pub fn get_or_load<E, F>(&self, key: u64, loader: F) -> Result<HostBytes, GetOrLoadError<E>>
    where
        E: std::fmt::Display,
        F: FnOnce() -> Result<Vec<u8>, E>,
    {
        if let Some(hit) = self.get(key) {
            return Ok(hit);
        }
        let bytes = loader().map_err(GetOrLoadError::Load)?;
        let packed = Arc::new(bytes);
        let len = packed.len() as u64;
        let want_cache = self.budget_bytes > 0 && len <= self.budget_bytes;
        if !want_cache {
            // Count bypass exactly once without moving the bytes.
            let mut inner = self.lock();
            if self.budget_bytes == 0 {
                inner.stats.bypassed_disabled += 1;
            } else {
                inner.stats.bypassed_oversize += 1;
            }
            return Ok(packed);
        }
        // Insert a shared handle and return our own handle even if another
        // thread evicts the entry before we return.
        self.insert_shared(key, Arc::clone(&packed))
            .map_err(GetOrLoadError::Cache)?;
        Ok(packed)
    }

    /// Remove one entry; returns true when it was present.
    pub fn remove(&self, key: u64) -> bool {
        let mut dropped: Vec<HostBytes> = Vec::new();
        let removed = {
            let mut inner = self.lock();
            if let Some(old) = inner.entries.remove(&key) {
                inner.order.remove(&old.tick);
                inner.stats.used_bytes = inner
                    .stats
                    .used_bytes
                    .saturating_sub(old.bytes.len() as u64);
                dropped.push(old.bytes);
                true
            } else {
                false
            }
        };
        for bytes in dropped {
            self.recycle_bytes(bytes);
        }
        removed
    }

    /// Drop every resident entry (counters are preserved; `used_bytes` -> 0).
    pub fn clear(&self) {
        let mut dropped: Vec<HostBytes> = Vec::new();
        {
            let mut inner = self.lock();
            dropped.extend(inner.entries.drain().map(|(_, e)| e.bytes));
            inner.order.clear();
            inner.stats.used_bytes = 0;
        }
        for bytes in dropped {
            self.recycle_bytes(bytes);
        }
    }

    pub fn stats(&self) -> HostCacheStats {
        let inner = self.lock();
        let mut stats = inner.stats;
        stats.budget_bytes = self.budget_bytes;
        stats.entries = inner.entries.len() as u64;
        stats
    }
}

/// Error from [`HostCache::get_or_load`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GetOrLoadError<E: std::fmt::Display> {
    #[error("load failed: {0}")]
    Load(E),
    #[error(transparent)]
    Cache(#[from] HostCacheError),
}

/// Guard returned by [`HostSlabPool::checkout`]; dropping it returns the slab
/// to its pool.
pub struct StagingSlab {
    pool: Arc<SlabPoolInner>,
    buffer: Option<AlignedBuffer>,
}

impl StagingSlab {
    pub fn as_slice(&self) -> &[u8] {
        self.buffer.as_ref().map(|b| b.as_slice()).unwrap_or(&[])
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buffer
            .as_mut()
            .map(|b| b.as_mut_slice())
            .unwrap_or(&mut [])
    }

    pub fn len(&self) -> usize {
        self.buffer.as_ref().map(|b| b.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl std::fmt::Debug for StagingSlab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StagingSlab")
            .field("len", &self.len())
            .finish()
    }
}

impl Drop for StagingSlab {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let mut free = self.pool.free.lock().unwrap_or_else(|p| p.into_inner());
            free.push(buffer);
            self.pool.returns.fetch_add(1, Ordering::Relaxed);
            self.pool.returned.fetch_add(1, Ordering::Relaxed);
            self.pool.available.notify_one();
        }
    }
}

struct SlabPoolInner {
    free: Mutex<Vec<AlignedBuffer>>,
    available: std::sync::Condvar,
    allocations: AtomicU64,
    returns: AtomicU64,
    returned: AtomicU64,
    reuses: AtomicU64,
}

/// Snapshot of staging-slab pool counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlabPoolStats {
    pub slots: u64,
    pub slab_bytes: u64,
    pub total_bytes: u64,
    pub free: u64,
    pub checked_out: u64,
    /// Total checkout operations (`reuses` is the subset that re-issued a
    /// previously returned slab).
    pub allocations: u64,
    /// Number of slab drops that returned a buffer to the pool.
    pub returns: u64,
    /// Number of checkout operations that re-issued a previously returned
    /// slab (counted when the slab is handed out, not when it is dropped).
    pub reuses: u64,
}

/// Fallibly preallocated pool of aligned host staging slabs.
///
/// Every slab is allocated up front with [`AlignedBuffer::try_new_blocks`] so
/// an over-sized budget fails cleanly at construction rather than aborting
/// during inference.
///
/// Experimental reusable primitive: wiring this pool into the production
/// dense/disk staging paths is deferred (the prefetch ring currently manages
/// its own bounded aligned buffer pool; see `docs/OFFLOADING.md`).
pub struct HostSlabPool {
    inner: Arc<SlabPoolInner>,
    slots: usize,
    slab_bytes: usize,
}

impl HostSlabPool {
    /// Allocate `slots` aligned slabs of `slab_bytes` bytes each (must be a
    /// positive multiple of 4096).
    pub fn new(slots: usize, slab_bytes: usize) -> Result<Self, HostCacheError> {
        if slots == 0 {
            return Err(HostCacheError::InvalidSlabCount { slots });
        }
        if slab_bytes == 0 || slab_bytes % 4096 != 0 {
            return Err(HostCacheError::InvalidSlabSize { slab_bytes });
        }
        let blocks = slab_bytes / 4096;
        let mut free = Vec::new();
        free.try_reserve_exact(slots)
            .map_err(|_| HostCacheError::AllocationFailed {
                what: "staging slab pool".to_string(),
                bytes: slab_bytes.saturating_mul(slots),
            })?;
        for i in 0..slots {
            let buffer = AlignedBuffer::try_new_blocks(blocks).map_err(|_| {
                HostCacheError::AllocationFailed {
                    what: format!("staging slab {i}"),
                    bytes: slab_bytes,
                }
            })?;
            free.push(buffer);
        }
        Ok(Self {
            inner: Arc::new(SlabPoolInner {
                free: Mutex::new(free),
                available: std::sync::Condvar::new(),
                allocations: AtomicU64::new(0),
                returns: AtomicU64::new(0),
                returned: AtomicU64::new(0),
                reuses: AtomicU64::new(0),
            }),
            slots,
            slab_bytes,
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    /// Check out a slab, blocking until one is recycled if all are in use.
    pub fn checkout(&self) -> StagingSlab {
        let mut free = self.inner.free.lock().unwrap_or_else(|p| p.into_inner());
        while free.is_empty() {
            free = self
                .inner
                .available
                .wait(free)
                .unwrap_or_else(|p| p.into_inner());
        }
        let buffer = free.pop().expect("free list checked non-empty");
        self.note_checkout();
        StagingSlab {
            pool: Arc::clone(&self.inner),
            buffer: Some(buffer),
        }
    }

    /// Try to check out a slab without blocking.
    pub fn try_checkout(&self) -> Option<StagingSlab> {
        let mut free = self.inner.free.lock().unwrap_or_else(|p| p.into_inner());
        let buffer = free.pop()?;
        self.note_checkout();
        Some(StagingSlab {
            pool: Arc::clone(&self.inner),
            buffer: Some(buffer),
        })
    }

    fn note_checkout(&self) {
        self.inner.allocations.fetch_add(1, Ordering::Relaxed);
        // A checkout born from a previously returned slab is a reuse; count
        // it when re-issued rather than when dropped.
        let mut current = self.inner.returned.load(Ordering::Relaxed);
        loop {
            if current == 0 {
                break;
            }
            match self.inner.returned.compare_exchange_weak(
                current,
                current - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.inner.reuses.fetch_add(1, Ordering::Relaxed);
                    break;
                }
                Err(actual) => current = actual,
            }
        }
    }

    pub fn stats(&self) -> SlabPoolStats {
        let free = self.inner.free.lock().unwrap_or_else(|p| p.into_inner());
        let free_n = free.len() as u64;
        SlabPoolStats {
            slots: self.slots as u64,
            slab_bytes: self.slab_bytes as u64,
            total_bytes: self.slots as u64 * self.slab_bytes as u64,
            free: free_n,
            checked_out: self.slots as u64 - free_n,
            allocations: self.inner.allocations.load(Ordering::Relaxed),
            returns: self.inner.returns.load(Ordering::Relaxed),
            reuses: self.inner.reuses.load(Ordering::Relaxed),
        }
    }
}

impl std::fmt::Debug for HostSlabPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostSlabPool")
            .field("slots", &self.slots)
            .field("slab_bytes", &self.slab_bytes)
            .finish()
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
    fn lru_evicts_least_recently_used_and_tracks_bytes() {
        let cache = HostCache::new(12);
        assert!(cache
            .insert(1, bytes(1, 4))
            .unwrap()
            .eq(&InsertOutcome::Stored {
                resident: true,
                evicted: 0
            }));
        cache.insert(2, bytes(2, 4)).unwrap();
        cache.insert(3, bytes(3, 4)).unwrap();
        let st = cache.stats();
        assert_eq!(st.used_bytes, 12);
        assert_eq!(st.entries, 3);
        // Touch key 1 so key 2 becomes LRU.
        assert!(cache.get(1).is_some());
        let out = cache.insert(4, bytes(4, 4)).unwrap();
        assert_eq!(
            out,
            InsertOutcome::Stored {
                resident: true,
                evicted: 1
            }
        );
        assert!(cache.contains(1));
        assert!(!cache.contains(2));
        assert!(cache.contains(3));
        assert!(cache.contains(4));
        let st = cache.stats();
        assert_eq!(st.used_bytes, 12);
        assert_eq!(st.evictions, 1);
        assert_eq!(st.evicted_bytes, 4);
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 0);
        assert!(cache.get(99).is_none());
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(st.loaded_bytes, 16);
    }

    #[test]
    fn variadic_entries_evict_until_new_entry_fits() {
        let cache = HostCache::new(16);
        cache.insert(1, bytes(1, 4)).unwrap();
        cache.insert(2, bytes(2, 4)).unwrap();
        cache.insert(3, bytes(3, 4)).unwrap();
        // 12 used; a 10-byte entry needs evicting at least two 4-byte entries.
        let out = cache.insert(4, bytes(4, 10)).unwrap();
        assert_eq!(
            out,
            InsertOutcome::Stored {
                resident: true,
                evicted: 2
            }
        );
        assert!(cache.contains(3));
        assert!(cache.contains(4));
        assert!(!cache.contains(1));
        assert!(!cache.contains(2));
        assert_eq!(cache.stats().used_bytes, 14);
    }

    #[test]
    fn replacing_existing_key_does_not_count_eviction() {
        let cache = HostCache::new(8);
        cache.insert(7, bytes(1, 4)).unwrap();
        let out = cache.insert(7, bytes(2, 4)).unwrap();
        assert_eq!(
            out,
            InsertOutcome::Stored {
                resident: true,
                evicted: 0
            }
        );
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().used_bytes, 4);
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.get(7).unwrap().as_slice(), bytes(2, 4).as_slice());
    }

    #[test]
    fn oversize_and_disabled_entries_are_bypassed_and_counted() {
        let cache = HostCache::new(8);
        let out = cache.insert(1, bytes(1, 9)).unwrap();
        assert_eq!(
            out,
            InsertOutcome::Stored {
                resident: false,
                evicted: 0
            }
        );
        assert!(!cache.contains(1));
        assert_eq!(cache.stats().bypassed_oversize, 1);
        assert_eq!(cache.stats().used_bytes, 0);

        let disabled = HostCache::new(0);
        let out = disabled.insert(1, bytes(1, 1)).unwrap();
        assert_eq!(
            out,
            InsertOutcome::Stored {
                resident: false,
                evicted: 0
            }
        );
        assert_eq!(disabled.stats().bypassed_disabled, 1);
        assert!(disabled.get(1).is_none());
    }

    #[test]
    fn get_or_load_is_byte_exact_with_and_without_cache() {
        let source = bytes(9, 64);
        let cache = HostCache::new(256);
        let a = cache
            .get_or_load::<String, _>(42, || Ok(source.clone()))
            .unwrap();
        let b = cache
            .get_or_load::<String, _>(42, || panic!("loader must not run on hit"))
            .unwrap();
        assert_eq!(a.as_slice(), source.as_slice());
        assert_eq!(b.as_slice(), source.as_slice());
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 1);

        // Disabled cache still returns the exact loaded bytes.
        let disabled = HostCache::new(0);
        let c = disabled
            .get_or_load::<String, _>(42, || Ok(source.clone()))
            .unwrap();
        assert_eq!(c.as_slice(), source.as_slice());
        assert_eq!(disabled.stats().bypassed_disabled, 1);
    }

    #[test]
    fn get_or_load_propagates_loader_errors_without_caching() {
        let cache = HostCache::new(64);
        let err = cache.get_or_load::<String, _>(1, || Err("disk gone".to_string()));
        assert!(matches!(err, Err(GetOrLoadError::Load(ref m)) if m == "disk gone"));
        assert!(!cache.contains(1));
        assert_eq!(cache.stats().entries, 0);
    }

    #[test]
    fn shared_cache_across_threads_is_thread_safe_and_bounded() {
        let cache = Arc::new(HostCache::new(4 * 1024));
        let mut handles = Vec::new();
        for t in 0..8u64 {
            let c = Arc::clone(&cache);
            handles.push(std::thread::spawn(move || {
                for i in 0..200u64 {
                    let key = (t * 200 + i) % 64;
                    let src = bytes(key as u8, 128);
                    let got = c.get_or_load::<String, _>(key, || Ok(src.clone())).unwrap();
                    assert_eq!(got.as_slice(), src.as_slice());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let st = cache.stats();
        assert!(st.used_bytes <= st.budget_bytes);
        assert!(st.entries <= 32, "entries {} exceed budget", st.entries);
        assert_eq!(
            cache.capacity_slots(128),
            32,
            "budget should hold exactly 32 slots"
        );
        let resident: u64 = (0..64u64).filter(|&k| cache.contains(k)).count() as u64;
        assert_eq!(resident, st.entries);
    }

    #[test]
    fn clear_and_remove_release_bytes() {
        let cache = HostCache::new(32);
        cache.insert(1, bytes(1, 8)).unwrap();
        cache.insert(2, bytes(2, 8)).unwrap();
        assert!(cache.remove(1));
        assert!(!cache.remove(1));
        assert_eq!(cache.stats().used_bytes, 8);
        cache.clear();
        let st = cache.stats();
        assert_eq!(st.used_bytes, 0);
        assert_eq!(st.entries, 0);
        assert_eq!(st.loaded_bytes, 16);
    }

    #[test]
    fn budget_mib_overflow_is_reported() {
        let err = HostCache::with_mib(u64::MAX).unwrap_err();
        assert!(matches!(err, HostCacheError::BudgetOverflow(_)));
        assert_eq!(host_budget_bytes_from_mib(2).unwrap(), 2 * HOST_MIB);
    }

    #[test]
    fn fallible_packed_helpers_allocate_and_preserve_bytes() {
        let src = bytes(5, 33);
        let packed = try_pack_bytes(&src, "test").unwrap();
        assert_eq!(packed, src);
        assert_eq!(try_alloc_packed(0, "empty").unwrap().len(), 0);
    }

    #[test]
    fn slab_pool_allocates_fallibly_and_recycles_aligned_slabs() {
        let pool = HostSlabPool::new(2, 8192).unwrap();
        assert_eq!(pool.slots(), 2);
        assert_eq!(pool.slab_bytes(), 8192);
        let st = pool.stats();
        assert_eq!(st.free, 2);
        assert_eq!(st.checked_out, 0);
        let mut a = pool.checkout();
        let b = pool.try_checkout().unwrap();
        assert!(pool.try_checkout().is_none());
        assert_eq!(pool.stats().checked_out, 2);
        a.as_mut_slice()[..4].copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(&a.as_slice()[..4], &[1, 2, 3, 4]);
        assert_eq!(b.len(), 8192);
        drop(a);
        let c = pool.try_checkout().unwrap();
        assert_eq!(pool.stats().free, 0);
        assert_eq!(pool.stats().reuses, 1);
        drop(c);
        drop(b);
        assert_eq!(pool.stats().free, 2);
        assert_eq!(pool.stats().allocations, 3);
        // Invalid sizes / counts are rejected cleanly.
        assert!(matches!(
            HostSlabPool::new(1, 100),
            Err(HostCacheError::InvalidSlabSize { .. })
        ));
        assert!(matches!(
            HostSlabPool::new(0, 4096),
            Err(HostCacheError::InvalidSlabCount { .. })
        ));
    }

    #[test]
    fn host_cache_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<HostCache>();
        assert_send_sync::<HostSlabPool>();
        assert_send_sync::<StagingSlab>();
    }

    #[test]
    fn recycles_evicted_buffers_only_when_unshared() {
        let cache = HostCache::with_recycle(8, 2);
        cache.insert(1, vec![0u8; 4]).unwrap();
        cache.insert(2, vec![1u8; 4]).unwrap();
        // Evicts key 1; the dropped entry is retained for reuse.
        cache.insert(3, vec![2u8; 4]).unwrap();
        let mut reused = cache.take_buffer(4).expect("recycled buffer");
        assert_eq!(reused.len(), 0);
        assert!(reused.capacity() >= 4);
        reused.extend_from_slice(&[7u8; 4]);

        // A shared evicted entry is not pulled out from under a live handle.
        let held = cache.get(2).unwrap();
        let _ = cache.get(3).unwrap();
        cache.insert(4, vec![3u8; 4]).unwrap();
        assert!(cache.take_buffer(4).is_none());
        drop(held);
        // The default constructor does not retain evicted buffers.
        let plain = HostCache::new(4);
        plain.insert(1, vec![0u8; 4]).unwrap();
        plain.insert(2, vec![1u8; 4]).unwrap();
        assert!(plain.take_buffer(4).is_none());
    }
}
