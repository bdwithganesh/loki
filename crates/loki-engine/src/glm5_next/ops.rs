//! CPU math kernels for the GLM-5.3-Flash (`glm5-next`) architecture.
//!
//! All kernels operate on f32 activations and match the reference PyTorch
//! modules' float32 arithmetic.

use crate::math_ops::{
    l2norm_inplace, sigmoid, silu, softmax_inplace, top_k_indices, top_k_indices_ascending,
};

/// Number of mHC residual streams implemented by the kernels.
pub const HC_STREAMS: usize = 4;
/// Number of mHC projection outputs (`pre`, `post`, `comb` flattened).
pub const HC_PROJ: usize = (2 + HC_STREAMS) * HC_STREAMS;

/// Planned mHC routing for one collapse/combine step.
#[derive(Debug, Clone, PartialEq)]
pub struct HcPlan {
    /// Collapse weights `[stream]` (`sigmoid(...) + eps`).
    pub pre: [f32; HC_STREAMS],
    /// Output expansion weights `[stream]` (`2 * sigmoid(...)`).
    pub post: [f32; HC_STREAMS],
    /// Residual mixing matrix `comb[row][column]` where column indexes the
    /// output stream (`new[s] = post[s]*out + sum_j comb[j][s]*residual[j]`).
    pub comb: [[f32; HC_STREAMS]; HC_STREAMS],
}

/// Plan mHC gates and the Sinkhorn-normalized residual mixing matrix.
///
/// `proj` is the 24-value projection (`pre_w[4] | post_w[4] | comb_w[16]`),
/// `base` the learned biases in the same split and `scale` the three scales
/// (`pre_scale`, `post_scale`, `comb_scale`).
pub fn hc_plan(proj: &[f32], base: &[f32], scale: &[f32], eps: f32, iters: usize) -> HcPlan {
    assert_eq!(proj.len(), HC_PROJ);
    assert_eq!(base.len(), HC_PROJ);
    assert_eq!(scale.len(), 3);
    let mut plan = HcPlan {
        pre: [0.0; HC_STREAMS],
        post: [0.0; HC_STREAMS],
        comb: [[0.0; HC_STREAMS]; HC_STREAMS],
    };
    for s in 0..HC_STREAMS {
        plan.pre[s] = sigmoid(proj[s] * scale[0] + base[s]) + eps;
        plan.post[s] = 2.0 * sigmoid(proj[HC_STREAMS + s] * scale[1] + base[HC_STREAMS + s]);
    }
    // Row-wise softmax over the last (column) dimension, then add eps.
    for r in 0..HC_STREAMS {
        let mut row = [0.0f32; HC_STREAMS];
        for (c, value) in row.iter_mut().enumerate() {
            let idx = 2 * HC_STREAMS + r * HC_STREAMS + c;
            *value = proj[idx] * scale[2] + base[idx];
        }
        softmax_inplace(&mut row);
        for (c, value) in row.iter().enumerate() {
            plan.comb[r][c] = *value + eps;
        }
    }
    // Sinkhorn-Knopp: one initial column pass, then (iters - 1) row/column
    // passes in that order.
    let column_normalize = |comb: &mut [[f32; HC_STREAMS]; HC_STREAMS]| {
        for c in 0..HC_STREAMS {
            let mut sum = 0.0f32;
            for r in 0..HC_STREAMS {
                sum += comb[r][c];
            }
            let denom = sum + eps;
            for r in 0..HC_STREAMS {
                comb[r][c] /= denom;
            }
        }
    };
    let row_normalize = |comb: &mut [[f32; HC_STREAMS]; HC_STREAMS]| {
        for r in 0..HC_STREAMS {
            let mut sum = 0.0f32;
            for c in 0..HC_STREAMS {
                sum += comb[r][c];
            }
            let denom = sum + eps;
            for c in 0..HC_STREAMS {
                comb[r][c] /= denom;
            }
        }
    };
    column_normalize(&mut plan.comb);
    for _ in 0..iters.saturating_sub(1) {
        row_normalize(&mut plan.comb);
        column_normalize(&mut plan.comb);
    }
    plan
}

/// Unweighted RMS normalization over the whole slice (`x / sqrt(mean(x^2)+eps)`).
pub fn rms_norm_unweighted(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v * inv;
    }
}

/// Collapse the residual streams: `out[d] = sum_s pre[s] * stack[s, d]`.
pub fn hc_collapse(stack: &[f32], pre: &[f32; HC_STREAMS], hidden: usize, out: &mut [f32]) {
    assert_eq!(stack.len(), HC_STREAMS * hidden);
    assert_eq!(out.len(), hidden);
    for (d, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for s in 0..HC_STREAMS {
            acc += pre[s] * stack[s * hidden + d];
        }
        *o = acc;
    }
}

/// Combine a block output with the mixed residual streams in place:
/// `new_stack[s, d] = post[s] * block_out[d] + sum_j comb[j][s] * stack[j, d]`.
pub fn hc_combine(
    stack: &mut [f32],
    block_out: &[f32],
    post: &[f32; HC_STREAMS],
    comb: &[[f32; HC_STREAMS]; HC_STREAMS],
    hidden: usize,
) {
    assert_eq!(stack.len(), HC_STREAMS * hidden);
    assert_eq!(block_out.len(), hidden);
    for d in 0..hidden {
        let mut residual = [0.0f32; HC_STREAMS];
        for (s, r) in residual.iter_mut().enumerate() {
            *r = stack[s * hidden + d];
        }
        let y = block_out[d];
        for s in 0..HC_STREAMS {
            let mut acc = post[s] * y;
            for (j, &rj) in residual.iter().enumerate() {
                acc += comb[j][s] * rj;
            }
            stack[s * hidden + d] = acc;
        }
    }
}

/// SwiGLU with the reference's asymmetric clamp:
/// gate is clamped only above (`min(gate, limit)`), up is clamped to
/// `[-limit, limit]`, then `out = silu(gate) * up`.
pub fn swiglu_clamped(gate: &[f32], up: &[f32], limit: f32, out: &mut [f32]) {
    assert_eq!(gate.len(), up.len());
    assert_eq!(out.len(), gate.len());
    for i in 0..gate.len() {
        let g = gate[i].min(limit);
        let u = up[i].clamp(-limit, limit);
        out[i] = silu(g) * u;
    }
}

/// KDA forget gate per head and key dimension:
/// `g[h, d] = lower_bound * sigmoid((-ssm_a_neg[h]) * (f[h, d] + dt_bias[h, d]))`.
///
/// `ssm_a_neg` stores the checkpoint's negative decay rate (`-exp(A_log)`).
pub fn kda_decay(ssm_a_neg: &[f32], f: &[f32], dt_bias: &[f32], lower_bound: f32, out: &mut [f32]) {
    let heads = ssm_a_neg.len();
    assert!(heads > 0);
    assert_eq!(f.len() % heads, 0);
    assert_eq!(dt_bias.len(), f.len());
    assert_eq!(out.len(), f.len());
    let dim = f.len() / heads;
    for h in 0..heads {
        let decay_rate = -ssm_a_neg[h];
        let base = h * dim;
        for d in 0..dim {
            let idx = base + d;
            out[idx] = lower_bound * sigmoid(decay_rate * (f[idx] + dt_bias[idx]));
        }
    }
}

/// One KDA recurrence step for all heads.
///
/// `q` (`[heads, dim]`) is already L2-normalized and scaled by
/// `1/sqrt(dim)`; `k` and `v` are `[heads, dim]`; `g` (log decay per key
/// dimension) and `beta` are `[heads]` and `[heads, dim]` respectively. The
/// state is `[heads, key_dim, value_dim]` with key dimension outer (row) and
/// value dimension contiguous, updated in place; `out` is `[heads, dim]`.
#[allow(clippy::too_many_arguments)]
pub fn kda_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    heads: usize,
    dim: usize,
) {
    assert_eq!(q.len(), heads * dim);
    assert_eq!(k.len(), heads * dim);
    assert_eq!(v.len(), heads * dim);
    assert_eq!(g.len(), heads * dim);
    assert_eq!(beta.len(), heads);
    assert_eq!(state.len(), heads * dim * dim);
    assert_eq!(out.len(), heads * dim);
    let mut mem = vec![0.0f32; dim];
    for h in 0..heads {
        let qh = &q[h * dim..(h + 1) * dim];
        let kh = &k[h * dim..(h + 1) * dim];
        let vh = &v[h * dim..(h + 1) * dim];
        let gh = &g[h * dim..(h + 1) * dim];
        let bh = beta[h];
        let s = &mut state[h * dim * dim..(h + 1) * dim * dim];
        mem.fill(0.0);
        for d in 0..dim {
            let decay = gh[d].exp();
            let kd = kh[d];
            let row = &mut s[d * dim..(d + 1) * dim];
            for (m, value) in mem.iter_mut().zip(row.iter_mut()) {
                *value *= decay;
                *m += *value * kd;
            }
        }
        for (m, &vh_i) in mem.iter_mut().zip(vh.iter()) {
            *m = (vh_i - *m) * bh;
        }
        for d in 0..dim {
            let kd = kh[d];
            let row = &mut s[d * dim..(d + 1) * dim];
            for (value, &delta) in row.iter_mut().zip(mem.iter()) {
                *value += kd * delta;
            }
        }
        let oh = &mut out[h * dim..(h + 1) * dim];
        oh.fill(0.0);
        for d in 0..dim {
            let qd = qh[d];
            let row = &s[d * dim..(d + 1) * dim];
            for (o, &value) in oh.iter_mut().zip(row.iter()) {
                *o += value * qd;
            }
        }
    }
}

/// Per-head RMSNorm with a direct gain followed by `sigmoid(gate)`.
pub fn kda_gated_norm(
    core: &[f32],
    gate: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
    heads: usize,
    dim: usize,
) {
    assert_eq!(core.len(), heads * dim);
    assert_eq!(gate.len(), heads * dim);
    assert_eq!(weight.len(), dim);
    assert_eq!(out.len(), heads * dim);
    for h in 0..heads {
        let x = &core[h * dim..(h + 1) * dim];
        let z = &gate[h * dim..(h + 1) * dim];
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        let dst = &mut out[h * dim..(h + 1) * dim];
        for d in 0..dim {
            dst[d] = x[d] * inv * weight[d] * sigmoid(z[d]);
        }
    }
}

/// LayerNorm over the last dimension with learned weight and bias.
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(weight.len(), n);
    assert_eq!(bias.len(), n);
    assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let mut sum = 0.0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum / n as f32;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
}

/// Compress `kpool` consecutive indexer keys into one group key using a
/// per-dimension softmax over positions of `gates + ape`.
///
/// All inputs are `[kpool, dim]` row-major; `out` is `[dim]`.
pub fn indexer_compress(
    keys: &[f32],
    gates: &[f32],
    ape: &[f32],
    kpool: usize,
    dim: usize,
    out: &mut [f32],
) {
    assert_eq!(keys.len(), kpool * dim);
    assert_eq!(gates.len(), kpool * dim);
    assert_eq!(ape.len(), kpool * dim);
    assert_eq!(out.len(), dim);
    let mut w = vec![0.0f32; kpool];
    for d in 0..dim {
        let mut max = f32::NEG_INFINITY;
        for j in 0..kpool {
            let logit = gates[j * dim + d] + ape[j * dim + d];
            w[j] = logit;
            if logit > max {
                max = logit;
            }
        }
        let mut sum = 0.0f32;
        for value in w.iter_mut() {
            let e = (*value - max).exp();
            *value = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let mut acc = 0.0f32;
        for j in 0..kpool {
            acc += (w[j] * inv) * keys[j * dim + d];
        }
        out[d] = acc;
    }
}

/// Indexer group scores:
/// `out[g] = sum_h weights[h] * relu((q[h] . idx_keys[g]) / sqrt(dim))`.
pub fn indexer_scores(
    q: &[f32],
    idx_keys: &[f32],
    weights: &[f32],
    heads: usize,
    dim: usize,
    out: &mut [f32],
) {
    let groups = if dim == 0 { 0 } else { idx_keys.len() / dim };
    assert_eq!(q.len(), heads * dim);
    assert_eq!(weights.len(), heads);
    assert_eq!(out.len(), groups);
    let scale = 1.0 / (dim as f32).sqrt();
    for (g, score) in out.iter_mut().enumerate() {
        let key = &idx_keys[g * dim..(g + 1) * dim];
        let mut acc = 0.0f32;
        for h in 0..heads {
            let qh = &q[h * dim..(h + 1) * dim];
            let mut dot = 0.0f32;
            for d in 0..dim {
                dot += qh[d] * key[d];
            }
            acc += weights[h] * (dot * scale).max(0.0);
        }
        *score = acc;
    }
}

/// Select complete key-pool groups for one query.
///
/// Returns the selected group indices in ascending order. When the number of
/// complete groups is within `budget_groups` every group is selected (dense
/// attention); otherwise the highest-scoring groups win with ties broken by
/// the lower group index.
pub fn select_groups(scores: &[f32], budget_groups: usize) -> Vec<usize> {
    if scores.len() <= budget_groups {
        (0..scores.len()).collect()
    } else {
        top_k_indices_ascending(scores, budget_groups)
    }
}

/// Expand selected complete groups and the incomplete trailing group into
/// ascending physical token positions.
///
/// The tail tokens `[complete_groups * kpool, complete_groups * kpool + tail_count)`
/// are always appended when `always_select_tail` is set (outside the token
/// budget) and the tail is never scored.
pub fn attended_positions(
    selected_groups: &[usize],
    complete_groups: usize,
    tail_count: usize,
    kpool: usize,
    always_select_tail: bool,
) -> Vec<usize> {
    let mut out = Vec::with_capacity(selected_groups.len() * kpool + tail_count);
    for &g in selected_groups {
        if g >= complete_groups {
            continue;
        }
        let base = g * kpool;
        out.extend(base..base + kpool);
    }
    if always_select_tail {
        let base = complete_groups * kpool;
        out.extend(base..base + tail_count);
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Sigmoid top-k MoE routing.
///
/// `scores = sigmoid(logits)`, `choice = scores + bias`; the `used` experts
/// with the largest choice (ties lower index) are selected in descending
/// rank order. Routing weights are the unbiased sigmoid scores, normalized by
/// their sum plus `1e-20` (when `weights_norm` is set) and scaled by `scale`.
pub fn moe_route(
    logits: &[f32],
    bias: &[f32],
    used: usize,
    scale: f32,
    weights_norm: bool,
) -> (Vec<usize>, Vec<f32>) {
    assert_eq!(logits.len(), bias.len());
    let scores: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
    let choice: Vec<f32> = scores
        .iter()
        .zip(bias.iter())
        .map(|(&s, &b)| s + b)
        .collect();
    let idx = top_k_indices(&choice, used);
    let mut weights: Vec<f32> = idx.iter().map(|&i| scores[i]).collect();
    if weights_norm {
        let denom = weights.iter().sum::<f32>() + 1e-20;
        for w in weights.iter_mut() {
            *w = *w / denom * scale;
        }
    } else {
        for w in weights.iter_mut() {
            *w *= scale;
        }
    }
    (idx, weights)
}

/// MLA query absorption for one head: `out[r] = sum_d k_b[r, d] * q[d]`.
///
/// `k_b_head` is the per-head `[kv_lora, nope_dim]` row-major slice (row `r`
/// contiguous in `d`).
pub fn mla_q_absorb(q_head: &[f32], k_b_head: &[f32], r_dim: usize, d_dim: usize, out: &mut [f32]) {
    assert_eq!(q_head.len(), d_dim);
    assert_eq!(k_b_head.len(), r_dim * d_dim);
    assert_eq!(out.len(), r_dim);
    for r in 0..r_dim {
        let row = &k_b_head[r * d_dim..(r + 1) * d_dim];
        let mut dot = 0.0f32;
        for d in 0..d_dim {
            dot += row[d] * q_head[d];
        }
        out[r] = dot;
    }
}

/// Absorbed MLA attention over the cached latent vectors.
///
/// `q_abs` is `[heads, kv_lora]`, `latents` holds `[positions, kv_lora]`
/// layer-cache rows, `attended` lists ascending position indices. For every
/// head the scores `scale * (q_abs[h] . latent[pos])` are softmaxed over the
/// attended positions and the matching latent rows are aggregated into
/// `out[heads, kv_lora]`.
#[allow(clippy::too_many_arguments)]
pub fn mla_attention(
    q_abs: &[f32],
    latents: &[f32],
    attended: &[usize],
    heads: usize,
    kv_lora: usize,
    scale: f32,
    out: &mut [f32],
) {
    assert_eq!(q_abs.len(), heads * kv_lora);
    assert_eq!(out.len(), heads * kv_lora);
    let positions = if kv_lora == 0 {
        0
    } else {
        latents.len() / kv_lora
    };
    let mut weights = vec![0.0f32; attended.len()];
    for h in 0..heads {
        let qh = &q_abs[h * kv_lora..(h + 1) * kv_lora];
        for (j, &pos) in attended.iter().enumerate() {
            assert!(
                pos < positions,
                "attended position {pos} outside latent cache"
            );
            let latent = &latents[pos * kv_lora..(pos + 1) * kv_lora];
            let mut dot = 0.0f32;
            for r in 0..kv_lora {
                dot += qh[r] * latent[r];
            }
            weights[j] = dot * scale;
        }
        softmax_inplace(&mut weights);
        let oh = &mut out[h * kv_lora..(h + 1) * kv_lora];
        oh.fill(0.0);
        for (j, &pos) in attended.iter().enumerate() {
            let w = weights[j];
            let latent = &latents[pos * kv_lora..(pos + 1) * kv_lora];
            for (o, &v) in oh.iter_mut().zip(latent.iter()) {
                *o += w * v;
            }
        }
    }
}

/// MLA value expansion for one head: `out[d] = sum_r v_b[d, r] * agg[r]`.
///
/// `v_b_head` is the per-head `[v_head_dim, kv_lora]` row-major slice (row `d`
/// contiguous in `r`).
pub fn mla_v_project(
    agg_head: &[f32],
    v_b_head: &[f32],
    d_dim: usize,
    r_dim: usize,
    out: &mut [f32],
) {
    assert_eq!(agg_head.len(), r_dim);
    assert_eq!(v_b_head.len(), d_dim * r_dim);
    assert_eq!(out.len(), d_dim);
    for d in 0..d_dim {
        let row = &v_b_head[d * r_dim..(d + 1) * r_dim];
        let mut dot = 0.0f32;
        for r in 0..r_dim {
            dot += row[r] * agg_head[r];
        }
        out[d] = dot;
    }
}

/// Normalize the KDA query and key vectors in place and apply the query scale.
///
/// Per-head L2 normalization uses `eps` inside the square root
/// (`x / sqrt(sum(x^2) + eps)`), matching the reference kernel; the query is
/// then multiplied by `1/sqrt(head_dim)`.
pub fn kda_normalize_qk(q: &mut [f32], k: &mut [f32], heads: usize, dim: usize, eps: f32) {
    assert_eq!(q.len(), heads * dim);
    assert_eq!(k.len(), heads * dim);
    for h in 0..heads {
        l2norm_inplace(&mut q[h * dim..(h + 1) * dim], eps);
        l2norm_inplace(&mut k[h * dim..(h + 1) * dim], eps);
    }
    let scale = 1.0 / (dim as f32).sqrt();
    for value in q.iter_mut() {
        *value *= scale;
    }
}
