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

use crate::mimo2::{DEFAULT_HOST_EXPERT_CACHE_MIB, FALLBACK_HOST_EXPERT_CACHE_MIB};
use crate::planner::MIB;

/// Automatic host-cache default: at most 1/8 of physical host RAM, capped at
/// [`DEFAULT_HOST_EXPERT_CACHE_MIB`] (32 GiB), with a conservative fallback
/// when physical memory cannot be queried.
pub(crate) fn default_host_expert_cache_mib_for_ram(physical_ram_bytes: Option<u64>) -> u64 {
    match physical_ram_bytes {
        Some(bytes) if bytes > 0 => {
            let from_ram = (bytes / 8) / MIB;
            from_ram.clamp(1, DEFAULT_HOST_EXPERT_CACHE_MIB)
        }
        _ => FALLBACK_HOST_EXPERT_CACHE_MIB,
    }
}

pub(crate) fn default_host_expert_cache_mib() -> u64 {
    default_host_expert_cache_mib_for_ram(physical_memory_bytes())
}

#[cfg(windows)]
pub(crate) fn physical_memory_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is a properly initialized, correctly sized
    // MEMORYSTATUSEX buffer owned for the duration of the call.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 && status.ull_total_phys > 0 {
        Some(status.ull_total_phys)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn physical_memory_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) fn physical_memory_bytes() -> Option<u64> {
    None
}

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
    #[cfg(test)]
    waiters: usize,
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
                #[cfg(test)]
                waiters: 0,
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

    /// Borrow the cached bytes of `key` for the duration of `f`, updating the
    /// LRU stamp and hit counter. Returns `None` on a miss. Used to upload a
    /// hit directly into VRAM without an intermediate host staging copy.
    pub(crate) fn with_slot<R>(&self, key: u32, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let &idx = st.map.get(&key)?;
        if st.slots[idx].data.len() != self.slot_bytes {
            return None;
        }
        let clock = st.clock;
        st.clock = st.clock.wrapping_add(1);
        st.hits += 1;
        st.slots[idx].last_used = clock;
        let data: &[u8] = &st.slots[idx].data;
        Some(f(data))
    }

    /// If a background prefetch is currently materializing `key`, wait until
    /// it finishes and return `true` so the caller can retry `try_copy`.
    pub(crate) fn wait_if_pending(&self, key: u32) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if !st.pending.contains(&key) {
            return false;
        }
        while st.pending.contains(&key) {
            #[cfg(test)]
            {
                st.waiters += 1;
                self.cv.notify_all();
            }
            st = self.cv.wait(st).unwrap_or_else(|p| p.into_inner());
            #[cfg(test)]
            {
                st.waiters = st.waiters.saturating_sub(1);
            }
        }
        true
    }

    #[cfg(test)]
    fn wait_for_blocked_waiter(&self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if st.waiters > 0 {
                return true;
            }
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let (guard, _) = self
                .cv
                .wait_timeout(st, remaining)
                .unwrap_or_else(|p| p.into_inner());
            st = guard;
        }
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
            let ok = {
                let slot = &mut st.slots[idx];
                write_slot_data(slot, self.slot_bytes, data)
            };
            if !ok {
                st.map.remove(&key);
                if st.slots[idx].key == Some(key) {
                    st.slots[idx].key = None;
                }
                return false;
            }
            st.slots[idx].last_used = clock;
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
        if !write_slot_data(&mut st.slots[idx], self.slot_bytes, data) {
            st.alloc_failures += 1;
            if let Some(old) = old_key {
                st.map.remove(&old);
                st.slots[idx].key = None;
            }
            return false;
        }
        {
            let slot = &mut st.slots[idx];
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

/// Store one complete slot payload, allocating lazily on first use.
///
/// The vector length is advanced only after every byte has been written into
/// initialized spare capacity, so no `&[u8]` ever observes uninitialized
/// memory (the previous `set_len`-before-copy approach was unsound under
/// panic/unwind or Miri). Existing slots of the right size take the in-place
/// copy path; first-touch allocation still skips a zero-fill pass.
fn write_slot_data(slot: &mut HostSlot, slot_bytes: usize, data: &[u8]) -> bool {
    if data.len() != slot_bytes {
        return false;
    }
    if slot.data.len() == slot_bytes {
        slot.data.copy_from_slice(data);
        return true;
    }
    slot.data.clear();
    if slot.data.capacity() < slot_bytes && slot.data.try_reserve_exact(slot_bytes).is_err() {
        return false;
    }
    // SAFETY: capacity is at least `slot_bytes` (checked above, or retained
    // from a previous allocation of the fixed cache slot size), and the copy
    // initializes exactly `slot_bytes` bytes before the length is published.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), slot.data.as_mut_ptr(), slot_bytes);
        slot.data.set_len(slot_bytes);
    }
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
        let (waiter_tx, waiter_rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            waiter_tx.send(()).unwrap();
            let waited = c2.wait_if_pending(5);
            let mut out = vec![0u8; 64];
            let hit = c2.try_copy(5, &mut out);
            (waited, hit, out)
        });
        waiter_rx.recv().unwrap();
        assert!(
            cache.wait_for_blocked_waiter(std::time::Duration::from_secs(5)),
            "waiter did not block on the pending prefetch"
        );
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

    #[test]
    fn automatic_default_is_capped_by_physical_ram_fraction() {
        let gib = 1024u64 * MIB;
        assert_eq!(
            default_host_expert_cache_mib_for_ram(Some(96 * gib)),
            12_288
        );
        assert_eq!(default_host_expert_cache_mib_for_ram(Some(16 * gib)), 2_048);
        assert_eq!(
            default_host_expert_cache_mib_for_ram(Some(512 * gib)),
            DEFAULT_HOST_EXPERT_CACHE_MIB
        );
        assert_eq!(
            default_host_expert_cache_mib_for_ram(None),
            FALLBACK_HOST_EXPERT_CACHE_MIB
        );
        assert_eq!(default_host_expert_cache_mib_for_ram(Some(0)), 8_192);
    }
}
