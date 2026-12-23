//! VRAM-resident routed-expert LRU bookkeeping for the wgpu/hybrid
//! `deepseek_v41` backend.
//!
//! The GPU expert kernels address a slot by its index in the staged expert
//! pool (`route` array in the ids buffer), so a cached expert keeps its slot
//! and is reused directly without any host-to-device upload. This module only
//! tracks key -> slot residency and deterministic LRU eviction; it owns no
//! wgpu types so it can be unit-tested without an adapter.

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramCacheStats {
    pub capacity_slots: u32,
    pub resident: u32,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub uploads: u64,
}

pub(crate) struct VramSlotLru {
    slot_keys: Vec<Option<u32>>,
    last_used: Vec<u64>,
    map: HashMap<u32, usize>,
    clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    uploads: u64,
}

impl VramSlotLru {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            slot_keys: vec![None; capacity],
            last_used: vec![0; capacity],
            map: HashMap::new(),
            clock: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            uploads: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.slot_keys.len()
    }

    pub(crate) fn stats(&self) -> VramCacheStats {
        VramCacheStats {
            capacity_slots: self.slot_keys.len() as u32,
            resident: self.map.len() as u32,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            uploads: self.uploads,
        }
    }

    /// Look up `key` and touch it on a hit. A miss is counted so callers can
    /// distinguish a real upload from a resident-slot reuse.
    pub(crate) fn lookup(&mut self, key: u32) -> Option<usize> {
        if let Some(&slot) = self.map.get(&key) {
            self.clock = self.clock.wrapping_add(1);
            self.last_used[slot] = self.clock;
            self.hits += 1;
            Some(slot)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Assign a slot to `key`: reuse its existing slot, take a free slot, or
    /// evict the least-recently-used slot. Returns `(slot, evicted_key)`.
    pub(crate) fn insert(&mut self, key: u32) -> (usize, Option<u32>) {
        if self.slot_keys.is_empty() {
            return (0, None);
        }
        if let Some(&slot) = self.map.get(&key) {
            self.clock = self.clock.wrapping_add(1);
            self.last_used[slot] = self.clock;
            return (slot, None);
        }
        let mut victim = None;
        for (i, k) in self.slot_keys.iter().enumerate() {
            if k.is_none() {
                victim = Some(i);
                break;
            }
        }
        if victim.is_none() {
            let mut best = 0usize;
            let mut best_t = u64::MAX;
            for (i, &t) in self.last_used.iter().enumerate() {
                if t < best_t {
                    best_t = t;
                    best = i;
                }
            }
            victim = Some(best);
        }
        let Some(slot) = victim else {
            // A zero-capacity cache has no slot to hand out; callers always
            // size the pool to at least the active top-k.
            return (0, None);
        };
        let evicted = self.slot_keys[slot];
        if let Some(old) = evicted {
            self.map.remove(&old);
            self.evictions += 1;
        }
        self.clock = self.clock.wrapping_add(1);
        self.slot_keys[slot] = Some(key);
        self.last_used[slot] = self.clock;
        self.map.insert(key, slot);
        self.uploads += 1;
        (slot, evicted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_reuses_slots_and_evicts_least_recently_used() {
        let mut lru = VramSlotLru::new(3);
        assert_eq!(lru.lookup(10), None);
        let (s10, ev) = lru.insert(10);
        assert_eq!((s10, ev), (0, None));
        let (s11, _) = lru.insert(11);
        let (s12, _) = lru.insert(12);
        assert_eq!((s11, s12), (1, 2));
        // Touch 10 and 12 after 11 was inserted, so 11 becomes the LRU victim.
        assert_eq!(lru.lookup(10), Some(0));
        assert_eq!(lru.lookup(12), Some(2));
        let (s13, evicted) = lru.insert(13);
        assert_eq!((s13, evicted), (1, Some(11)));
        assert_eq!(lru.lookup(11), None);
        assert_eq!(lru.lookup(10), Some(0));
        // Re-inserting a resident key must not evict anything.
        let (again, ev) = lru.insert(10);
        assert_eq!((again, ev), (0, None));
        let st = lru.stats();
        assert_eq!(st.capacity_slots, 3);
        assert_eq!(st.resident, 3);
        assert_eq!(st.uploads, 4);
        assert_eq!(st.evictions, 1);
        assert_eq!(st.hits, 3);
        assert_eq!(st.misses, 2);
    }

    #[test]
    fn full_wave_of_hits_never_evicts_wave_slots() {
        // Capacity equals the active top-k: a mixed hit/miss wave must only
        // evict slots that were not touched by this wave.
        let mut lru = VramSlotLru::new(4);
        for k in 0..4u32 {
            lru.insert(100 + k);
        }
        let mut wave_hits = Vec::new();
        for k in 0..3u32 {
            let slot = lru.lookup(100 + k).expect("resident hit");
            wave_hits.push((100 + k, slot));
        }
        let mut wave_miss = Vec::new();
        for k in 0..1u32 {
            let (slot, evicted) = lru.insert(200 + k);
            wave_miss.push((200 + k, slot, evicted));
        }
        for (key, slot) in wave_hits {
            assert_eq!(lru.lookup(key), Some(slot));
        }
        let (_, miss_slot, evicted) = wave_miss[0];
        assert!(evicted.is_some(), "miss must evict the untouched slot");
        assert_eq!(lru.lookup(200), Some(miss_slot));
        assert_eq!(lru.stats().resident, 4);
        assert_eq!(lru.stats().evictions, 1);
    }

    #[test]
    fn zero_capacity_does_not_panic_or_evict() {
        let mut lru = VramSlotLru::new(0);
        assert_eq!(lru.capacity(), 0);
        assert_eq!(lru.lookup(1), None);
        // Inserting into an empty pool is a caller bug; keep it memory-safe.
        let (slot, evicted) = lru.insert(1);
        assert_eq!((slot, evicted), (0, None));
        assert_eq!(lru.stats().uploads, 0);
    }
}
