// The routed experts of a Qwen4 layer for all tokens of a long pass. `many.rs` puts the
// products of `gemm.wgsl` before this and makes a copy for every kind of weights.
//
// `expert_place` (`qwen4_expert_cache.wgsl`) divides the tokens of an expert into items
// of up to 16. A workgroup computes some rows of the expert for an item. If it is the
// only item of an expert that is not in video memory yet, its workgroups copy the rows
// that they need, so that the others can compute in the meantime.

struct ItemParams {
    rows: u32,
    cols: u32,
    // First words of the matrices in the slot of an expert, and words per slot.
    first: u32,
    second: u32,
    slot_words: u32,
    // Vec4s of four rows.
    quad_vecs: u32,
    // First words of the inputs and results, the distances between those of two tokens,
    // and between those of two experts of a token.
    x: u32,
    x_step: u32,
    x_inner: u32,
    y: u32,
    y_step: u32,
    y_inner: u32,
    top_k: u32,
    // First words of the ranks in the order of their experts, and of the items.
    order: u32,
    items: u32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> P: ItemParams;
@group(0) @binding(1) var<storage, read_write> B0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> S: array<u32>;
@group(0) @binding(5) var<storage, read_write> HOST: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> TABLES: array<u32>;

// Slot (with 1 + expert in the upper half, if it has to be copied), first rank in the
// order, and tokens.
var<private> item: vec3<u32>;
var<private> gates: array<vec4<f32>, TOKENS>;

fn rank_of(t: u32) -> u32 {
    return S[P.order + item.y + t];
}

fn input_rank(t: u32) -> u32 {
    let rank = rank_of(t);
    return (P.x + rank / P.top_k * P.x_step + rank % P.top_k * P.x_inner) >> 2u;
}

fn output_rank(t: u32) -> u32 {
    let rank = rank_of(t);
    return (P.y + rank / P.top_k * P.y_step + rank % P.top_k * P.y_inner) >> 2u;
}

// Copy the rows of this workgroup of the matrix at word `matrix`. Reads over PCIe take
// long, so an invocation has four in flight; the last ones may repeat.
fn copy_rows(matrix: u32, first_quad: u32, lane: u32) {
    let quads = min(QUADS, (P.rows >> 2u) - first_quad);
    let vecs = quads * P.quad_vecs;
    let at = (matrix >> 2u) + first_quad * P.quad_vecs;
    let src = ((item.x >> 16u) - 1u) * (P.slot_words >> 2u) + at;
    let dst = (item.x & 0xffffu) * (P.slot_words >> 2u) + at;
    for (var i: u32 = lane; i < vecs; i = i + 4u * LANES) {
        let i1 = min(i + LANES, vecs - 1u);
        let i2 = min(i + 2u * LANES, vecs - 1u);
        let i3 = min(i + 3u * LANES, vecs - 1u);
        let v0 = HOST[src + i];
        let v1 = HOST[src + i1];
        let v2 = HOST[src + i2];
        let v3 = HOST[src + i3];
        B0[dst + i] = v0;
        B0[dst + i1] = v1;
        B0[dst + i2] = v2;
        B0[dst + i3] = v3;
    }
}

fn get_item(index: u32) {
    let at = P.items + 1u + 3u * index;
    item = vec3<u32>(S[at], S[at + 1u], S[at + 2u]);
}

// Grid: (rows / (4 QUADS), items).
@compute @workgroup_size(LANES)
fn many_gate_up(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if (wg.y >= S[P.items]) {
        return;
    }
    get_item(wg.y);
    let first_quad = wg.x * QUADS;
    if (item.x > 0xffffu) {
        copy_rows(P.first, first_quad, lane);
        copy_rows(P.second, first_quad, lane);
    }
    storageBarrier();
    workgroupBarrier();
    let slot = (item.x & 0xffffu) * P.slot_words;
    product_gate(lane, first_quad, 0u, slot + P.first, P.cols);
    gates = total;
    product_up(lane, first_quad, 0u, slot + P.second, P.cols);
    let q = first_quad + lane;
    if (lane >= QUADS || q * 4u >= P.rows) {
        return;
    }
    for (var t: u32 = 0u; t < item.z; t = t + 1u) {
        let g = gates[t];
        Y[output_rank(t) + q] = g / (vec4<f32>(1.0) + exp(-g)) * total[t];
    }
}

@compute @workgroup_size(LANES)
fn many_down(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if (wg.y >= S[P.items]) {
        return;
    }
    get_item(wg.y);
    let first_quad = wg.x * QUADS;
    if (item.x > 0xffffu) {
        copy_rows(P.first, first_quad, lane);
    }
    storageBarrier();
    workgroupBarrier();
    let slot = (item.x & 0xffffu) * P.slot_words;
    product_down(lane, first_quad, 0u, slot + P.first, P.cols);
    let q = first_quad + lane;
    if (lane >= QUADS || q * 4u >= P.rows) {
        return;
    }
    for (var t: u32 = 0u; t < item.z; t = t + 1u) {
        Y[output_rank(t) + q] = total[t];
    }
}
