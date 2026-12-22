// Deterministic GPU router selection for mimo2. One invocation per token
// computes sigmoid(logits), ranks by score + bias with lower-index tie-break,
// keeps top-k, emits selected indices in ascending order and stores the
// unbiased normalized scores in the same ascending order (matching the CPU
// reference `moe_route`).

struct RouteParams {
    n_expert: u32,
    top_k: u32,
    bias_off: u32,
    router_off: u32,
    n_tokens: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> aux: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_weights: array<f32>;
@group(0) @binding(4) var<uniform> p: RouteParams;

const MAX_TOPK: u32 = 256u;

// IEEE-754 total order key matching Rust's `f32::total_cmp` (including NaN
// payloads and signed zeroes): flipping the low 31 bits of negative values
// maps ascending numeric order plus canonical NaN ordering to signed i32.
fn total_order_key(x: f32) -> i32 {
    let bits = bitcast<u32>(x);
    let flip = select(0u, 0x7fffffffu, (bits & 0x80000000u) != 0u);
    return bitcast<i32>(bits ^ flip);
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let token = gid.x;
    if (token >= p.n_tokens) {
        return;
    }
    let k = min(p.top_k, MAX_TOPK);
    let n = p.n_expert;
    let logits_base = p.router_off + token * n;
    var sel_ids: array<u32, 256>;
    var sel_scores: array<f32, 256>;
    for (var slot: u32 = 0u; slot < k; slot = slot + 1u) {
        var found = false;
        var best_idx: u32 = 0u;
        var best_key: i32 = 0;
        var best_score: f32 = 0.0;
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            var used = false;
            for (var s: u32 = 0u; s < slot; s = s + 1u) {
                if (sel_ids[s] == i) {
                    used = true;
                }
            }
            if (used) {
                continue;
            }
            let x = act[logits_base + i];
            let score = 1.0 / (1.0 + exp(-x));
            let val = score + aux[p.bias_off + i];
            let key = total_order_key(val);
            if (!found || key > best_key || (key == best_key && i < best_idx)) {
                found = true;
                best_idx = i;
                best_key = key;
                best_score = score;
            }
        }
        sel_ids[slot] = best_idx;
        sel_scores[slot] = best_score;
    }
    // Insertion sort ascending by expert index (deterministic accumulation
    // order for the normalization and the combine kernel).
    for (var i: u32 = 1u; i < k; i = i + 1u) {
        let key_id = sel_ids[i];
        let key_score = sel_scores[i];
        var j = i;
        loop {
            if (j == 0u) {
                break;
            }
            if (sel_ids[j - 1u] <= key_id) {
                break;
            }
            sel_ids[j] = sel_ids[j - 1u];
            sel_scores[j] = sel_scores[j - 1u];
            j = j - 1u;
        }
        sel_ids[j] = key_id;
        sel_scores[j] = key_score;
    }
    var denom: f32 = 0.0;
    for (var s: u32 = 0u; s < k; s = s + 1u) {
        denom = denom + sel_scores[s];
    }
    denom = denom + 1e-20;
    let out_base = token * p.top_k;
    for (var s: u32 = 0u; s < k; s = s + 1u) {
        out_ids[out_base + s] = sel_ids[s];
        out_weights[out_base + s] = sel_scores[s] / denom;
    }
}
