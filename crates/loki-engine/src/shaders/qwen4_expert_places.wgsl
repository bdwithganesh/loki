// Slots of the GPU-managed expert cache for the tokens of a long pass, see
// `qwen4_expert_cache.wgsl` for the table in META. There may be more ranks than
// `expert_resolve` has invocations and more experts than slots:
//
// - `expert_sort` sorts the ranks of a layer (an expert of a token each) by expert.
// - `expert_place` finds slots for as many of the experts as possible and lists the work
//   on them. `expert_fetch` and the kernels for the experts follow. If there are fewer
//   slots than experts, this repeats for those that are left. The experts with the most
//   tokens come last, so that they are the ones that stay.
//
// The last use of a slot also tells for how many tokens it was (up to 255), so that the
// next passes, long or short, first give up the experts that few of these tokens needed.

struct PlaceParams {
    n_expert: u32,
    n_slots: u32,
    ranks: u32,
    top_k: u32,
    // First word of the layer in META.
    table: u32,
    // First words in S: routes (`top_k` experts of a token and a fault flag), ranks in
    // the order of their experts, three words per expert (tokens; first rank; whether it
    // had its turn: all of the first, then all of the second), items and experts to
    // fetch, both after their number. First word of the counters in STATS.
    routes: u32,
    order: u32,
    experts: u32,
    items: u32,
    fetch: u32,
    stats: u32,
    slot_vecs: u32,
    // Whether the kernels copy an expert with a single item themselves.
    direct: u32,
    // Whether experts of the same pass have had their turn.
    again: u32,
    _p1: vec2<u32>,
};

@group(0) @binding(0) var<uniform> P: PlaceParams;
@group(0) @binding(1) var<storage, read_write> S: array<u32>;
@group(0) @binding(2) var<storage, read_write> META: array<u32>;
@group(0) @binding(3) var<storage, read_write> STATS: array<u32>;

const ITEM_TOKENS: u32 = 16u;
// How far a pass sets the clock of a layer.
const TICKS: u32 = 256u;

var<workgroup> tally: array<atomic<u32>, 256>;
var<workgroup> next: array<atomic<u32>, 256>;
var<workgroup> fault: atomic<u32>;

fn expert_of_rank(rank: u32) -> u32 {
    return S[P.routes + rank / P.top_k * (P.top_k + 1u) + rank % P.top_k];
}

// One invocation per expert and for every 256th rank.
@compute @workgroup_size(256)
fn expert_sort(@builtin(local_invocation_index) tid: u32) {
    atomicStore(&tally[tid], 0u);
    if (tid == 0u) {
        atomicStore(&fault, 0u);
    }
    workgroupBarrier();
    for (var rank: u32 = tid; rank < P.ranks; rank = rank + 256u) {
        atomicAdd(&tally[expert_of_rank(rank)], 1u);
        if (rank % P.top_k == 0u) {
            atomicOr(&fault, S[P.routes + rank / P.top_k * (P.top_k + 1u) + P.top_k]);
        }
    }
    workgroupBarrier();
    var first: u32 = 0u;
    for (var e: u32 = 0u; e < tid; e = e + 1u) {
        first = first + atomicLoad(&tally[e]);
    }
    atomicStore(&next[tid], first);
    if (tid < P.n_expert) {
        S[P.experts + tid] = atomicLoad(&tally[tid]);
        S[P.experts + P.n_expert + tid] = first;
        S[P.experts + 2u * P.n_expert + tid] = 0u;
    }
    if (tid == 0u) {
        STATS[P.stats] = STATS[P.stats] | atomicLoad(&fault);
        STATS[P.stats + 1u] = STATS[P.stats + 1u] + P.ranks;
    }
    workgroupBarrier();
    for (var rank: u32 = tid; rank < P.ranks; rank = rank + 256u) {
        S[P.order + atomicAdd(&next[expert_of_rank(rank)], 1u)] = rank;
    }
}

// Tokens of experts that need a slot.
var<workgroup> lacking: array<u32, 256>;
// Last use of the slots.
var<workgroup> last_use: array<u32, 256>;
// Slots that may be taken, the first ones first.
var<workgroup> takeable: array<u32, 256>;
var<workgroup> n_takeable: atomic<u32>;
// Items of an expert, whether it has to be fetched before, and whether it got a slot.
var<workgroup> n_items: array<u32, 256>;
var<workgroup> listed: array<u32, 256>;
var<workgroup> placed: array<u32, 256>;

@compute @workgroup_size(256)
fn expert_place(@builtin(local_invocation_index) tid: u32) {
    let slot_of = P.table + 1u;
    let expert_in = slot_of + P.n_expert;
    let used = expert_in + P.n_slots;
    if (tid == 0u) {
        if (P.again == 0u) {
            META[P.table] = META[P.table] + TICKS;
        }
        atomicStore(&n_takeable, 0u);
    }
    storageBarrier();
    workgroupBarrier();
    let now = META[P.table] - (TICKS - 1u);

    // Experts that are there keep their slot. After the first time, none are.
    var tokens: u32 = 0u;
    var slot: u32 = 0u;
    if (tid < P.n_expert && S[P.experts + 2u * P.n_expert + tid] == 0u) {
        tokens = S[P.experts + tid];
        if (tokens > 0u) {
            slot = META[slot_of + tid];
            if (slot != 0u) {
                META[used + slot - 1u] = now + min(tokens, TICKS - 1u);
            }
        }
    }
    let absent = tokens > 0u && slot == 0u;
    lacking[tid] = select(0u, tokens, absent);
    storageBarrier();
    workgroupBarrier();

    // The others take the slots that were not used for the longest time.
    if (tid < P.n_slots) {
        last_use[tid] = META[used + tid];
    }
    workgroupBarrier();
    if (tid < P.n_slots && (last_use[tid] < now || P.again != 0u)) {
        atomicAdd(&n_takeable, 1u);
        let mine = last_use[tid];
        var before: u32 = 0u;
        for (var s: u32 = 0u; s < P.n_slots; s = s + 1u) {
            before = before + u32(last_use[s] < mine || (last_use[s] == mine && s < tid));
        }
        takeable[before] = tid;
    }
    workgroupBarrier();
    var before: u32 = 0u;
    if (absent) {
        for (var e: u32 = 0u; e < 256u; e = e + 1u) {
            let first = lacking[e] < tokens || (lacking[e] == tokens && e < tid);
            before = before + u32(lacking[e] > 0u && first);
        }
    }
    let gets_slot = absent && before < atomicLoad(&n_takeable);
    let has_turn = slot != 0u || gets_slot;
    let items = select(0u, (tokens + ITEM_TOKENS - 1u) / ITEM_TOKENS, has_turn);
    var place = slot - 1u;
    var fetches = false;
    if (gets_slot) {
        place = takeable[before];
        let evicted = META[expert_in + place];
        if (evicted != 0u) {
            META[slot_of + evicted - 1u] = 0u;
        }
        META[expert_in + place] = tid + 1u;
        META[slot_of + tid] = place + 1u;
        META[used + place] = now + min(tokens, TICKS - 1u);
        fetches = P.direct == 0u || items > 1u;
        if (!fetches) {
            place = place | ((tid + 1u) << 16u);
        }
    }
    n_items[tid] = items;
    listed[tid] = u32(fetches);
    placed[tid] = u32(gets_slot);
    workgroupBarrier();

    var first_item: u32 = 0u;
    var first_fetch: u32 = 0u;
    var fetched: u32 = 0u;
    for (var e: u32 = 0u; e < tid; e = e + 1u) {
        first_item = first_item + n_items[e];
        first_fetch = first_fetch + listed[e];
        fetched = fetched + placed[e];
    }
    if (has_turn) {
        S[P.experts + 2u * P.n_expert + tid] = 1u;
        let first_rank = S[P.experts + P.n_expert + tid];
        for (var i: u32 = 0u; i < items; i = i + 1u) {
            let at = P.items + 1u + 3u * (first_item + i);
            S[at] = place;
            S[at + 1u] = first_rank + ITEM_TOKENS * i;
            S[at + 2u] = min(ITEM_TOKENS, tokens - ITEM_TOKENS * i);
        }
    }
    if (fetches) {
        S[P.fetch + 1u + 2u * first_fetch] = tid;
        S[P.fetch + 2u + 2u * first_fetch] = place;
    }
    if (tid == 255u) {
        fetched = fetched + placed[tid];
        S[P.items] = first_item + n_items[tid];
        S[P.fetch] = first_fetch + listed[tid];
        STATS[P.stats + 1u] = STATS[P.stats + 1u] - fetched;
        STATS[P.stats + 2u] = STATS[P.stats + 2u] + fetched;
        let vecs = STATS[P.stats + 3u];
        STATS[P.stats + 3u] = vecs + fetched * P.slot_vecs;
        if (STATS[P.stats + 3u] < vecs) {
            STATS[P.stats + 4u] = STATS[P.stats + 4u] + 1u;
        }
    }
}
