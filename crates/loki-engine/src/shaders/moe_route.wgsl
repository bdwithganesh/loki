// Device-side MoE router (Phase 2B-2): one workgroup (256 threads) per token.
//
// Numeric contract: applies the same non-finite semantics and deterministic
// lower-index tie-break as host `moe.rs` (`route_logits`), but the GPU `exp`
// and shared-memory summation order differ from the host sequence, so routing
// weights are not bit-identical to host routing (expert selection is equal
// except ULP ties; fast-path results are deterministic and bit-identical for a
// fixed device/shape). Writes the 4-section route buffer:
//   [experts (layer-local id) | pair_of (identity) | weights bits | token_ids]
// All sections are indexed by pair = token * topk + rank.

struct RouteParams {
    n_expert: u32,
    topk: u32,
    tokens: u32,
    router_off: u32,
    cap: u32,
    experts_off: u32,
    pair_of_off: u32,
    weights_off: u32,
    token_ids_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
    _p6: u32,
};

@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read_write> route: array<u32>;
@group(0) @binding(2) var<uniform> p: RouteParams;

const MAX_EXPERT: u32 = 512u;
const MAX_TOPK: u32 = 64u;

var<workgroup> probs: array<f32, 512>;
var<workgroup> used: array<u32, 512>;
var<workgroup> chosen_idx: array<u32, 64>;
var<workgroup> chosen_w: array<f32, 64>;
// Scratch reductions (256 lanes).
var<workgroup> sh_f32: array<f32, 256>;
var<workgroup> sh_f32b: array<f32, 256>;
var<workgroup> sh_u32: array<u32, 256>;
var<workgroup> sh_u32b: array<u32, 256>;
var<workgroup> renorm: array<f32, 1>;

fn neg_inf() -> f32 {
    return bitcast<f32>(0xff800000u);
}

fn pos_inf() -> f32 {
    return bitcast<f32>(0x7f800000u);
}

fn is_nan_f32(v: f32) -> bool {
    // Bit-level NaN test (does not depend on shader float-compare NaN rules).
    return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

fn is_pos_inf_f32(v: f32) -> bool {
    return bitcast<u32>(v) == 0x7f800000u;
}

fn is_neg_inf_f32(v: f32) -> bool {
    return bitcast<u32>(v) == 0xff800000u;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let tok = wgid.x;
    if (tok >= p.tokens) {
        return;
    }
    let lid = lid3.x;
    let n = min(p.n_expert, MAX_EXPERT);
    let topk = min(p.topk, min(n, MAX_TOPK));
    let router_base = p.router_off + tok * p.n_expert;

    // Pass 1: per-lane NaN/+inf/finite-max statistics over strided experts.
    var local_nan: u32 = 0u;
    var local_inf: u32 = 0u;
    var local_max: f32 = neg_inf();
    var i: u32 = lid;
    loop {
        if (i >= n) {
            break;
        }
        let v = act[router_base + i];
        if (is_nan_f32(v)) {
            local_nan = 1u;
        } else if (is_pos_inf_f32(v)) {
            local_inf = local_inf + 1u;
        } else if (!is_neg_inf_f32(v) && v > local_max) {
            local_max = v;
        }
        i = i + 256u;
    }
    sh_u32[lid] = local_nan;
    sh_u32b[lid] = local_inf;
    sh_f32[lid] = local_max;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            sh_u32[lid] = sh_u32[lid] | sh_u32[lid + stride];
            sh_u32b[lid] = sh_u32b[lid] + sh_u32b[lid + stride];
            sh_f32[lid] = max(sh_f32[lid], sh_f32[lid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let has_nan = sh_u32[0] != 0u;
    let pos_inf_count = sh_u32b[0];
    let max_v = sh_f32[0];

    // Pass 2: softmax probabilities with host-identical non-finite rules.
    // Also clear `used` for the selection pass.
    i = lid;
    loop {
        if (i >= MAX_EXPERT) {
            break;
        }
        used[i] = 0u;
        i = i + 256u;
    }
    var local_sum: f32 = 0.0;
    if (!has_nan && pos_inf_count == 0u && !is_neg_inf_f32(max_v)) {
        i = lid;
        loop {
            if (i >= n) {
                break;
            }
            let v = act[router_base + i];
            var e: f32 = 0.0;
            if (!is_neg_inf_f32(v)) {
                e = exp(v - max_v);
            }
            probs[i] = e;
            local_sum = local_sum + e;
            i = i + 256u;
        }
        sh_f32[lid] = local_sum;
        workgroupBarrier();
        stride = 128u;
        loop {
            if (stride == 0u) {
                break;
            }
            if (lid < stride) {
                sh_f32[lid] = sh_f32[lid] + sh_f32[lid + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        let sum = sh_f32[0];
        let inv = select(0.0, 1.0 / sum, sum > 0.0);
        i = lid;
        loop {
            if (i >= n) {
                break;
            }
            probs[i] = probs[i] * inv;
            i = i + 256u;
        }
    } else {
        i = lid;
        loop {
            if (i >= n) {
                break;
            }
            var pr: f32 = 0.0;
            if (has_nan) {
                // NaN row is zeroed before softmax -> uniform over all experts.
                pr = 1.0 / f32(max(n, 1u));
            } else if (pos_inf_count > 0u) {
                let v = act[router_base + i];
                if (is_pos_inf_f32(v)) {
                    pr = 1.0 / f32(pos_inf_count);
                }
            }
            // All -inf (max_v == -inf) leaves probs zero.
            probs[i] = pr;
            i = i + 256u;
        }
    }
    workgroupBarrier();

    // Ranked top-k selection: strided scan per lane + deterministic shared
    // reduction (probability descending, lower expert index on ties).
    var k: u32 = 0u;
    loop {
        if (k >= topk) {
            break;
        }
        var best_w: f32 = -1.0;
        var best_i: u32 = 0xffffffffu;
        i = lid;
        loop {
            if (i >= n) {
                break;
            }
            if (used[i] == 0u) {
                let w = probs[i];
                if (w > best_w || (w == best_w && i < best_i)) {
                    best_w = w;
                    best_i = i;
                }
            }
            i = i + 256u;
        }
        sh_f32[lid] = best_w;
        sh_u32[lid] = best_i;
        workgroupBarrier();
        stride = 128u;
        loop {
            if (stride == 0u) {
                break;
            }
            if (lid < stride) {
                let aw = sh_f32[lid];
                let ai = sh_u32[lid];
                let bw = sh_f32[lid + stride];
                let bi = sh_u32[lid + stride];
                if (bw > aw || (bw == aw && bi < ai)) {
                    sh_f32[lid] = bw;
                    sh_u32[lid] = bi;
                }
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (lid == 0u) {
            let ci = sh_u32[0];
            chosen_idx[k] = ci;
            chosen_w[k] = sh_f32[0];
            used[ci] = 1u;
        }
        workgroupBarrier();
        k = k + 1u;
    }

    if (lid == 0u) {
        var sum: f32 = 0.0;
        k = 0u;
        loop {
            if (k >= topk) {
                break;
            }
            sum = sum + chosen_w[k];
            k = k + 1u;
        }
        renorm[0] = select(1.0, 1.0 / sum, sum > 0.0);
    }
    workgroupBarrier();
    let inv_sum = renorm[0];
    var rank: u32 = lid;
    loop {
        if (rank >= topk) {
            break;
        }
        let pair = tok * topk + rank;
        let expert = chosen_idx[rank];
        let w = chosen_w[rank] * inv_sum;
        route[p.experts_off + pair] = expert;
        route[p.pair_of_off + pair] = pair;
        route[p.weights_off + pair] = bitcast<u32>(w);
        route[p.token_ids_off + pair] = tok;
        rank = rank + 256u;
    }
}
