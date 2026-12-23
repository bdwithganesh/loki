// GPU-managed routed-expert cache for Qwen4 (`qwen4exp`).
//
// Every expert lives in a host-visible buffer (`HOST`, system RAM read over
// PCIe) and each layer owns a fixed number of VRAM slots (`CACHE`). After the
// router, `expert_resolve` maps the selected experts to slots with per-layer LRU
// replacement. No CPU round trip is needed, so a whole token is recorded without
// waiting for the GPU.
//
// Two ways lead from host to VRAM. An expert that at most `direct` ranks want is
// marked in the slot table, and the expert kernels of these ranks copy it, row
// group by row group, before they use it: the other experts compute during the
// transfer. An expert for more ranks is listed for `expert_fetch`, which copies
// it once before the expert kernels start.
//
// META layout per layer, from word P.meta_off:
//   [0]                          use counter, incremented per resolve
//   [1 .. 1 + n_expert]          expert -> slot + 1 (0 = not resident)
//   [.. + n_slots]               slot -> expert + 1 (0 = empty)
//   [.. + n_slots]               slot -> use counter of the last use
// `n_slots` must be at least the number of distinct experts per resolve, so a
// slot used by the current resolve is never evicted.

struct CacheParams {
    n_expert: u32,
    n_slots: u32,
    // Ranks in this resolve (top_k * tokens) and ranks per token.
    ranks: u32,
    top_k: u32,
    meta_off: u32,
    // Scratch word offsets: router output [tokens, top_k + 1] with a
    // non-finite flag per token, per-rank slot table (slot, plus expert + 1 in
    // the upper half if the expert kernels copy it), fetch list (count, then
    // (expert, slot) pairs), counters
    // [fault, hits, misses, fetched vec4s (low word), (high word)].
    route_off: u32,
    slot_off: u32,
    fetch_off: u32,
    stats_off: u32,
    // Vec4s per slot.
    slot_vecs: u32,
    // Ranks up to which the expert kernels copy a missing expert themselves.
    direct: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> P: CacheParams;
@group(0) @binding(1) var<storage, read_write> S: array<u32>;
@group(0) @binding(2) var<storage, read_write> META: array<u32>;
@group(0) @binding(3) var<storage, read_write> HOST: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> CACHE: array<vec4<u32>>;

var<workgroup> missing: atomic<u32>;
var<workgroup> first: atomic<u32>;
var<workgroup> wanted: atomic<u32>;
var<workgroup> oldest: atomic<u32>;
var<workgroup> victim: atomic<u32>;
var<workgroup> entry: u32;
var<workgroup> fetched: u32;
var<workgroup> listed: u32;

// One lane per rank, so at most 256 ranks.
@compute @workgroup_size(256)
fn expert_resolve(@builtin(local_invocation_index) tid: u32) {
    let slot_of = P.meta_off + 1u;
    let expert_of = slot_of + P.n_expert;
    let used = expert_of + P.n_slots;
    if (tid == 0u) {
        META[P.meta_off] = META[P.meta_off] + 1u;
        atomicStore(&missing, 0u);
        atomicStore(&wanted, 0u);
        fetched = 0u;
        listed = 0u;
    }
    storageBarrier();
    workgroupBarrier();
    let now = META[P.meta_off];

    // Residents first, so that no eviction below can take their slots.
    var expert: u32 = 0u;
    var absent = false;
    if (tid < P.ranks) {
        expert = S[P.route_off + (tid / P.top_k) * (P.top_k + 1u) + tid % P.top_k];
        let slot = META[slot_of + expert];
        absent = slot == 0u;
        if (absent) {
            atomicAdd(&missing, 1u);
        } else {
            S[P.slot_off + tid] = slot - 1u;
            META[used + slot - 1u] = now;
        }
    }
    storageBarrier();
    workgroupBarrier();
    let n_missing = atomicLoad(&missing);

    // Each turn places the missing expert of the lowest rank.
    for (var placed: u32 = 0u; placed < n_missing; placed = placed + atomicLoad(&wanted)) {
        workgroupBarrier();
        if (tid == 0u) {
            atomicStore(&first, 0xffffffffu);
            atomicStore(&wanted, 0u);
            atomicStore(&oldest, 0xffffffffu);
            atomicStore(&victim, 0xffffffffu);
        }
        workgroupBarrier();
        if (absent) {
            atomicMin(&first, (tid << 16u) | expert);
        }
        for (var s: u32 = tid; s < P.n_slots; s = s + 256u) {
            atomicMin(&oldest, META[used + s]);
        }
        workgroupBarrier();
        let next = atomicLoad(&first) & 0xffffu;
        let mine = absent && expert == next;
        if (mine) {
            atomicAdd(&wanted, 1u);
        }
        let stamp = atomicLoad(&oldest);
        for (var s: u32 = tid; s < P.n_slots; s = s + 256u) {
            if (META[used + s] == stamp) {
                atomicMin(&victim, s);
            }
        }
        workgroupBarrier();
        if (tid == 0u) {
            let s = atomicLoad(&victim);
            let evicted = META[expert_of + s];
            if (evicted != 0u) {
                META[slot_of + evicted - 1u] = 0u;
            }
            META[expert_of + s] = next + 1u;
            META[slot_of + next] = s + 1u;
            META[used + s] = now;
            if (atomicLoad(&wanted) <= P.direct) {
                entry = s | ((next + 1u) << 16u);
            } else {
                entry = s;
                S[P.fetch_off + 1u + listed * 2u] = next;
                S[P.fetch_off + 2u + listed * 2u] = s;
                listed = listed + 1u;
            }
            fetched = fetched + 1u;
        }
        storageBarrier();
        workgroupBarrier();
        if (mine) {
            S[P.slot_off + tid] = entry;
            absent = false;
        }
    }
    if (tid == 0u) {
        S[P.fetch_off] = listed;
        for (var t: u32 = 0u; t * P.top_k < P.ranks; t = t + 1u) {
            S[P.stats_off] = S[P.stats_off] | S[P.route_off + t * (P.top_k + 1u) + P.top_k];
        }
        S[P.stats_off + 1u] = S[P.stats_off + 1u] + P.ranks - fetched;
        S[P.stats_off + 2u] = S[P.stats_off + 2u] + fetched;
        let vecs = S[P.stats_off + 3u];
        S[P.stats_off + 3u] = vecs + fetched * P.slot_vecs;
        if (S[P.stats_off + 3u] < vecs) {
            S[P.stats_off + 4u] = S[P.stats_off + 4u] + 1u;
        }
    }
}

// Grid = (slot_vecs / FETCH_VECS, ranks); ranks beyond the fetch list return at
// once, which costs less than the pipeline stall of an indirect dispatch.
const FETCH_VECS: u32 = 4096u;

@compute @workgroup_size(256)
fn expert_fetch(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if (wg.y >= S[P.fetch_off]) {
        return;
    }
    let expert = S[P.fetch_off + 1u + wg.y * 2u];
    let slot = S[P.fetch_off + 2u + wg.y * 2u];
    let end = min((wg.x + 1u) * FETCH_VECS, P.slot_vecs);
    for (var i: u32 = wg.x * FETCH_VECS + lane; i < end; i = i + 256u) {
        CACHE[slot * P.slot_vecs + i] = HOST[expert * P.slot_vecs + i];
    }
}
