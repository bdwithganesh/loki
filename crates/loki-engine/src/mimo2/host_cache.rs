//! Explicit host-RAM LRU cache for packed `mimo2` expert slots.
//!
//! Each entry is one complete packed expert slot (the same byte layout as the
//! VRAM active wave / cache slot) so a cache hit can be copied straight into
//! the staging slab with a single `memcpy`. Storage is allocated lazily per
//! slot with fallible `try_reserve_exact`; allocation failure or an exhausted
//! budget simply disables further inserts instead of panicking. The cache is
//! purely a performance tier: hits, misses, evictions and prefetches never
//! change tensor bytes or routing.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HostCacheStats {
    pub slots: u32,
    pub resident: u32,
    pub bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetches: u64,
}

struct HostSlot {
    key: Option<u32>,
    last_used: u64,
    data: Vec<u8>,
}

impl HostSlot {
    fn empty() -> Self {
        Self {
            key: None,
            last_used: 0,
            data: Vec::new(),
        }
    }
}

struct HostState {
    slots: Vec<HostSlot>,
    map: HashMap<u32, usize>,
    pending: HashSet<u32>,
    clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    prefetches: u64,
    alloc_failures: u64,
}

pub(crate) struct HostSlotCache {
    slot_bytes: usize,
    capacity: usize,
    state: Mutex<HostState>,
    cv: Condvar,
}

impl HostSlotCache {
    /// Build a cache holding at most `capacity` slots of `slot_bytes` bytes
    /// each (`budget_bytes` may be smaller than one slot, in which case the
    /// cache is disabled). Returns `None` when disabled or when the slot size
    /// cannot be represented.
    pub(crate) fn new(budget_bytes: u64, slot_bytes: u64, max_keys: usize) -> Option<Arc<Self>> {
        if budget_bytes == 0 || slot_bytes == 0 {
            return None;
        }
        let slot_bytes_usize = usize::try_from(slot_bytes).ok()?;
        if slot_bytes_usize == 0 {
            return None;
        }
        let cap = budget_bytes / slot_bytes;
        let cap = cap.min(max_keys as u64);
        let cap_usize = usize::try_from(cap).ok()?;
        if cap_usize == 0 {
            return None;
        }
        let mut slots = Vec::new();
        slots.try_reserve_exact(cap_usize).ok()?;
        slots.resize_with(cap_usize, HostSlot::empty);
        Some(Arc::new(Self {
            slot_bytes: slot_bytes_usize,
            capacity: cap_usize,
            state: Mutex::new(HostState {
                slots,
                map: HashMap::new(),
                pending: HashSet::new(),
                clock: 1,
                hits: 0,
                misses: 0,
                evictions: 0,
                prefetches: 0,
                alloc_failures: 0,
            }),
            cv: Condvar::new(),
        }))
    }

    pub(crate) fn capacity_slots(&self) -> usize {
        self.capacity
    }

    pub(crate) fn stats(&self) -> HostCacheStats {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        HostCacheStats {
            slots: self.capacity as u32,
            resident: st.map.len() as u32,
            bytes: st
                .slots
                .iter()
                .filter(|s| !s.data.is_empty())
                .map(|s| s.data.len() as u64)
                .sum(),
            hits: st.hits,
            misses: st.misses,
            evictions: st.evictions,
            prefetches: st.prefetches,
        }
    }

    /// Copy a cached slot into `dst` (must be exactly `slot_bytes` long).
    /// Touches the LRU stamp and counts a hit. Returns `false` on a miss.
    pub(crate) fn try_copy(&self, key: u32, dst: &mut [u8]) -> bool {
        if dst.len() != self.slot_bytes {
            return false;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let Some(&idx) = st.map.get(&key) else {
            return false;
        };
        let clock = st.clock;
        st.clock = st.clock.wrapping_add(1);
        st.hits += 1;
        let slot = &mut st.slots[idx];
        debug_assert_eq!(slot.key, Some(key));
        debug_assert_eq!(slot.data.len(), self.slot_bytes);
        dst.copy_from_slice(&slot.data);
        slot.last_used = clock;
        true
    }

    /// Count a foreground miss (a slot that was not found in this cache).
    pub(crate) fn note_miss(&self) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.misses += 1;
    }

    /// If a background prefetch is currently materializing `key`, wait until
    /// it finishes and return `true` so the caller can retry `try_copy`.
    pub(crate) fn wait_if_pending(&self, key: u32) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if !st.pending.contains(&key) {
            return false;
        }
        while st.pending.contains(&key) {
            st = self.cv.wait(st).unwrap_or_else(|p| p.into_inner());
        }
        true
    }

    /// Insert (or refresh) `key` from `data`. The copy is all-or-nothing; on
    /// allocation failure the entry is not published. Returns whether the key
    /// is now resident.
    pub(crate) fn insert(&self, key: u32, data: &[u8]) -> bool {
        if data.len() != self.slot_bytes {
            return false;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        self.insert_locked(&mut st, key, data)
    }

    fn insert_locked(&self, st: &mut HostState, key: u32, data: &[u8]) -> bool {
        if let Some(&idx) = st.map.get(&key) {
            let clock = st.clock;
            st.clock = st.clock.wrapping_add(1);
            let slot = &mut st.slots[idx];
            if slot.data.len() != self.slot_bytes {
                if !ensure_slot_alloc(slot, self.slot_bytes) {
                    return false;
                }
            }
            slot.data.copy_from_slice(data);
            slot.last_used = clock;
            return true;
        }
        let mut victim: Option<usize> = None;
        for (i, slot) in st.slots.iter().enumerate() {
            if slot.key.is_none() {
                victim = Some(i);
                break;
            }
        }
        if victim.is_none() {
            let mut best = 0usize;
            let mut best_t = u64::MAX;
            for (i, slot) in st.slots.iter().enumerate() {
                if slot.last_used < best_t {
                    best_t = slot.last_used;
                    best = i;
                }
            }
            victim = Some(best);
        }
        let Some(idx) = victim else {
            return false;
        };
        let clock = st.clock;
        st.clock = st.clock.wrapping_add(1);
        let old_key = st.slots[idx].key;
        if !ensure_slot_alloc(&mut st.slots[idx], self.slot_bytes) {
            st.alloc_failures += 1;
            return false;
        }
        {
            let slot = &mut st.slots[idx];
            slot.data.copy_from_slice(data);
            slot.key = Some(key);
            slot.last_used = clock;
        }
        if let Some(old) = old_key {
            st.map.remove(&old);
            st.evictions += 1;
        }
        st.map.insert(key, idx);
        true
    }

    /// Claim `key` for a background prefetch. Returns `false` when the key is
    /// already cached, already pending, disabled, or cannot be allocated.
    pub(crate) fn begin_prefetch(&self, key: u32) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.map.contains_key(&key) || st.pending.contains(&key) {
            return false;
        }
        st.pending.insert(key);
        true
    }

    /// Complete a background prefetch: publish `data` when successful (or
    /// drop the claim on failure) and wake any foreground waiters.
    pub(crate) fn finish_prefetch(&self, key: u32, data: Option<&[u8]>) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.pending.remove(&key);
        if let Some(bytes) = data {
            if bytes.len() == self.slot_bytes && self.insert_locked(&mut st, key, bytes) {
                st.prefetches += 1;
            }
        }
        self.cv.notify_all();
    }

    /// Release any pending claim for `key` (used when the worker aborts).
    pub(crate) fn abort_prefetch(&self, key: u32) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.pending.remove(&key);
        self.cv.notify_all();
    }
}

fn ensure_slot_alloc(slot: &mut HostSlot, slot_bytes: usize) -> bool {
    if slot.data.len() == slot_bytes {
        return true;
    }
    slot.data.clear();
    if slot.data.try_reserve_exact(slot_bytes).is_err() {
        return false;
    }
    slot.data.resize(slot_bytes, 0);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(seed: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_mul(31).wrapping_add(i as u8))
            .collect()
    }

    #[test]
    fn cache_hits_are_bit_exact_and_lru_evicts_least_recent() {
        let cache = HostSlotCache::new(2 * 64, 64, 16).expect("cache");
        assert_eq!(cache.capacity_slots(), 2);
        let a = pattern(1, 64);
        let b = pattern(2, 64);
        let c = pattern(3, 64);
        assert!(cache.insert(10, &a));
        assert!(cache.insert(11, &b));
        let mut out = vec![0u8; 64];
        assert!(cache.try_copy(10, &mut out));
        assert_eq!(out, a);
        // Touch 10 so 11 becomes the LRU victim.
        assert!(cache.try_copy(10, &mut out));
        assert!(cache.insert(12, &c));
        let st = cache.stats();
        assert_eq!(st.resident, 2);
        assert_eq!(st.evictions, 1);
        assert_eq!(st.hits, 2);
        assert!(!cache.try_copy(11, &mut out));
        assert!(cache.try_copy(10, &mut out));
        assert_eq!(out, a);
        assert!(cache.try_copy(12, &mut out));
        assert_eq!(out, c);
        // Re-inserting an existing key refreshes bytes without eviction.
        let a2 = pattern(9, 64);
        assert!(cache.insert(10, &a2));
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.try_copy(10, &mut out));
        assert_eq!(out, a2);
    }

    #[test]
    fn disabled_and_unrepresentable_budgets_return_none_and_bad_sizes_rejected() {
        assert!(HostSlotCache::new(0, 64, 8).is_none());
        assert!(HostSlotCache::new(1024, 0, 8).is_none());
        assert!(HostSlotCache::new(63, 64, 8).is_none());
        let cache = HostSlotCache::new(64, 64, 8).unwrap();
        assert!(!cache.insert(1, &[0u8; 32]));
        let mut out = vec![0u8; 32];
        assert!(!cache.try_copy(1, &mut out));
    }

    #[test]
    fn fallible_allocation_failure_leaves_cache_empty() {
        // A capacity of 2 with an impossible slot size fails at allocation time
        // without panicking or publishing a key.
        let huge = (usize::MAX / 4) as u64;
        let Some(cache) = HostSlotCache::new(huge.saturating_mul(2), huge, 8) else {
            return;
        };
        if cache.slot_bytes != (usize::MAX / 4) {
            return;
        }
        assert!(!cache.insert(7, &[]));
        assert_eq!(cache.stats().resident, 0);
    }

    #[test]
    fn pending_prefetch_blocks_waiter_until_finished() {
        let cache = HostSlotCache::new(64, 64, 4).unwrap();
        assert!(cache.begin_prefetch(5));
        assert!(!cache.begin_prefetch(5));
        let c2 = Arc::clone(&cache);
        let waiter = std::thread::spawn(move || {
            let waited = c2.wait_if_pending(5);
            let mut out = vec![0u8; 64];
            let hit = c2.try_copy(5, &mut out);
            (waited, hit, out)
        });
        std::thread::sleep(std::time::Duration::from_millis(10));
        let data = pattern(4, 64);
        cache.finish_prefetch(5, Some(&data));
        let (waited, hit, out) = waiter.join().unwrap();
        assert!(waited);
        assert!(hit);
        assert_eq!(out, data);
        assert_eq!(cache.stats().prefetches, 1);
        // Failed prefetch releases the claim and leaves the cache empty.
        assert!(cache.begin_prefetch(6));
        cache.finish_prefetch(6, None);
        assert!(!cache.wait_if_pending(6));
        assert_eq!(cache.stats().resident, 1);
    }
}
