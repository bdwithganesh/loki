// Single-workgroup GPU LRU directory update (MFlashKV PureLRU-style semantics).
//
// State layout and invariants shared with `gpu_lru.rs`:
//   * `order[0..occupancy]` is a permutation of the occupied physical slots in LRU..MRU order;
//     `order[occupancy..capacity]` is unused.
//   * Occupied slots are exactly `0..occupancy`, and `slot_keys[s]` holds the key stored in slot
//     `s`. Keys are arbitrary `u32` values: no sentinel is reserved, emptiness is represented by
//     `occupancy` alone (valid slots are `slot < occupancy`).
//   * `count_buf[0]` is a device-side key count (clamped to `params.max_batch`). The host updates
//     it with `queue.write_buffer`, the replay equivalent of updating CUDA graph inputs.
//
// One invocation of this kernel processes all `count` keys in input order with a single
// workgroup of 256 threads and a single dispatch:
//   1. threads scan `order` in parallel for a hit (packing position and slot into one atomicMin);
//   2. every thread derives the same hit/miss/evict decision from the reduced hit record;
//   3. the recency window [lo, hi) is shifted left by one in two phases (load to registers,
//      barrier, store) so no thread can observe a partially shifted array;
//   4. thread 0 writes the new MRU entry, the slot key, and the per-key result record.
// Each key costs a constant number of barriers, independent of the batch size.
//
// Synchronization: `order`, `slot_keys`, `results` and `occupancy_buf` are storage buffers shared
// by all 256 invocations across loop iterations, while `sh_hit` is workgroup memory. Every
// cross-invocation hand-off therefore pairs `workgroupBarrier()` (execution + workgroup-memory
// ordering for the atomic hit record) with `storageBarrier()` (storage-memory visibility for the
// storage-buffer reads/writes), matching the convention used by the md_* kernels.

struct Params {
    capacity: u32,
    max_batch: u32,
    _pad0: u32,
    _pad1: u32,
};

struct AccessResult {
    slot: u32,
    missed: u32,
    evicted_valid: u32,
    evicted_key: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read> count_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> slot_keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> order: array<u32>;
@group(0) @binding(5) var<storage, read_write> occupancy_buf: array<u32>;
@group(0) @binding(6) var<storage, read_write> results: array<AccessResult>;

const WG: u32 = 256u;
// MAX_LRU_CAPACITY (4096) / WG: each thread holds at most 16 shifted entries in registers.
const MAX_PER_THREAD: u32 = 16u;
const NOT_FOUND: u32 = 0xFFFFFFFFu;

var<workgroup> sh_hit: atomic<u32>;

@compute @workgroup_size(256)
fn lru_access(@builtin(local_invocation_index) tid: u32) {
    let cap = params.capacity;
    let count = min(count_buf[0], params.max_batch);
    // Every thread keeps an identical copy of the occupancy; only thread 0 persists it.
    var occ = occupancy_buf[0];

    for (var idx = 0u; idx < count; idx = idx + 1u) {
        let key = keys[idx];

        if (tid == 0u) {
            atomicStore(&sh_hit, NOT_FOUND);
        }
        workgroupBarrier();
        storageBarrier();

        // Parallel hit lookup over recency positions: position p holds slot order[p].
        // Pack (p, slot) as p * cap + slot so the unique matching position is the minimum.
        // Pool keys are distinct (input keys within one call are distinct), so at most one
        // thread matches.
        var p = tid;
        loop {
            if (p >= occ) {
                break;
            }
            let s = order[p];
            if (slot_keys[s] == key) {
                atomicMin(&sh_hit, p * cap + s);
            }
            p = p + WG;
        }
        workgroupBarrier();
        storageBarrier();

        let packed = atomicLoad(&sh_hit);
        let hit = packed != NOT_FOUND;
        var lo = 0u;
        var hi = 0u;
        var slot = 0u;
        var evicted_valid = 0u;
        var evicted_key = 0u;

        if (hit) {
            // Hit: keep the slot in place, move it to MRU by shifting order[p+1..occ] left.
            let hp = packed / cap;
            let hs = packed % cap;
            lo = hp;
            hi = occ;
            slot = hs;
        } else if (occ < cap) {
            // Miss with a free slot: fresh slot `occ` becomes MRU, nothing is evicted.
            slot = occ;
            lo = occ;
            hi = occ + 1u;
            occ = occ + 1u;
        } else {
            // Miss on a full pool: evict LRU slot order[0] and reuse it as the new MRU.
            slot = order[0];
            evicted_valid = 1u;
            evicted_key = slot_keys[slot];
            lo = 0u;
            hi = cap;
        }

        // Phase 1: load order[j + 1] for j in [lo, hi - 1) into per-thread registers.
        var tmp = array<u32, MAX_PER_THREAD>();
        var n_local = 0u;
        var j = lo + tid;
        loop {
            if (j + 1u >= hi) {
                break;
            }
            tmp[n_local] = order[j + 1u];
            n_local = n_local + 1u;
            j = j + WG;
        }
        workgroupBarrier();
        storageBarrier();

        // Phase 2: store the shifted values. `hi - 1` lies outside the shifted range, so
        // thread 0 writes it together with the slot key and the result record.
        var q = lo + tid;
        for (var t = 0u; t < n_local; t = t + 1u) {
            order[q] = tmp[t];
            q = q + WG;
        }
        if (tid == 0u) {
            order[hi - 1u] = slot;
            slot_keys[slot] = key;
            var res = AccessResult();
            res.slot = slot;
            res.missed = select(0u, 1u, !hit);
            res.evicted_valid = evicted_valid;
            res.evicted_key = evicted_key;
            results[idx] = res;
        }
        workgroupBarrier();
        storageBarrier();
    }

    if (tid == 0u) {
        occupancy_buf[0] = occ;
    }
}
