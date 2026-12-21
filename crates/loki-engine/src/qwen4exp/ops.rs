//! CPU math kernels for the Qwen4 (`qwen4exp`) architecture.
//!
//! All kernels operate on activations in f32 (the reference runs the same math
//! with reduced-precision activations between operations).

/// Logistic sigmoid.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU / swish.
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Softplus with the reference threshold (linear above 20).
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// In-place softmax over a slice.
pub fn softmax_inplace(x: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

/// Per-row RMS normalization with a direct multiplicative gain.
///
/// `x` and `out` are the same length; `weight[i]` multiplies normalized
/// element `i`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(weight.len(), n);
    debug_assert_eq!(out.len(), n);
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

/// In-place RMS normalization over consecutive groups of `group_size`.
///
/// Every element keeps its own gain from `weight` (which has the same total
/// length as `x`).
pub fn rms_norm_groups_inplace(x: &mut [f32], weight: &[f32], group_size: usize, eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert!(group_size > 0 && x.len() % group_size == 0);
    for start in (0..x.len()).step_by(group_size) {
        let group = &mut x[start..start + group_size];
        let mut ss = 0.0f32;
        for &v in group.iter() {
            ss += v * v;
        }
        let inv = 1.0 / (ss / group_size as f32 + eps).sqrt();
        for (i, v) in group.iter_mut().enumerate() {
            *v = *v * inv * weight[start + i];
        }
    }
}

/// In-place L2 normalization `x * rsqrt(sum(x^2) + eps)`.
pub fn l2norm_inplace(x: &mut [f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Rotary frequency table for `rotary_dim` dimensions.
pub fn rope_inv_freq(theta: f32, rotary_dim: usize) -> Vec<f32> {
    let half = rotary_dim / 2;
    let mut out = Vec::with_capacity(half);
    for j in 0..half {
        let exponent = (2 * j) as f32 / rotary_dim as f32;
        out.push(theta.powf(-exponent));
    }
    out
}

/// Partial rotary embedding over the first `2 * inv_freq.len()` dimensions.
///
/// Uses split-half pairing `(j, j + half)` with the duplicated cosine/sine
/// table of the reference (equivalent to rotating those pairs directly).
pub fn rope_partial_inplace(x: &mut [f32], pos: usize, inv_freq: &[f32]) {
    let half = inv_freq.len();
    let rotary_dim = 2 * half;
    debug_assert!(x.len() >= rotary_dim);
    let pos = pos as f32;
    for j in 0..half {
        let angle = pos * inv_freq[j];
        let (sin, cos) = angle.sin_cos();
        let a = x[j];
        let b = x[j + half];
        x[j] = a * cos - b * sin;
        x[j + half] = b * cos + a * sin;
    }
}

/// GDN per-head gate and beta values.
///
/// `ssm_a` holds the stored negative decay rate (`-exp(A_log)`), so the log
/// decay is `ssm_a[h] * softplus(a[h] + dt_bias[h])`.
pub fn gdn_gates(
    ssm_a: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    b: &[f32],
    out_g: &mut [f32],
    out_beta: &mut [f32],
) {
    for h in 0..ssm_a.len() {
        out_g[h] = ssm_a[h] * softplus(a[h] + dt_bias[h]);
        out_beta[h] = sigmoid(b[h]);
    }
}

/// One causal depthwise convolution step for a single channel (kernel 4).
///
/// `history` holds the three previous inputs oldest first; `taps` are the four
/// kernel taps in stored order (oldest first). The history is advanced.
#[inline]
pub fn conv3_step_channel(history: &mut [f32], taps: &[f32], x: f32) -> f32 {
    debug_assert!(history.len() >= 3);
    debug_assert!(taps.len() >= 4);
    let y = taps[0] * history[0] + taps[1] * history[1] + taps[2] * history[2] + taps[3] * x;
    history[0] = history[1];
    history[1] = history[2];
    history[2] = x;
    y
}

/// One dilated causal depthwise convolution step (kernel 4, dilation `stride`).
///
/// `history` holds the previous `3 * stride` inputs oldest first; the taps read
/// history positions `0`, `stride`, `2 * stride` and the current input. The
/// history advances by one position.
#[inline]
pub fn conv_dilated_step_channel(history: &mut [f32], taps: &[f32], x: f32, stride: usize) -> f32 {
    debug_assert!(history.len() >= 3 * stride);
    debug_assert!(taps.len() >= 4);
    let y = taps[0] * history[0]
        + taps[1] * history[stride]
        + taps[2] * history[2 * stride]
        + taps[3] * x;
    history.copy_within(1..3 * stride, 0);
    history[3 * stride - 1] = x;
    y
}

/// Mixed sigmoid gate produced by the PLE layer for its four streams.
///
/// Computes `sign(g) * sqrt(max(|g|, 1e-6))` and then applies the logistic
/// gate to each stream's value copy.
pub fn ple_stream_gate(g: f32) -> f32 {
    let signed_sqrt = if g == 0.0 {
        0.0
    } else {
        g.signum() * g.abs().max(1e-6).sqrt()
    };
    sigmoid(signed_sqrt)
}

/// Gated delta-rule update for one token.
///
/// `q` is `[k_heads, head_dim]` already L2-normalized and scaled by
/// `1/sqrt(head_dim)`; `k` is `[k_heads, head_dim]` L2-normalized; `v` is
/// `[v_heads, head_dim]`; `g` (log decay) and `beta` are `[v_heads]`; `state`
/// is `[v_heads, head_dim, head_dim]` with rows indexed by key dimension and
/// columns by value dimension. Writes `[v_heads, head_dim]` to `out`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) {
    let per_key = v_heads / k_heads;
    let h2 = head_dim * head_dim;
    debug_assert_eq!(q.len(), k_heads * head_dim);
    debug_assert_eq!(k.len(), k_heads * head_dim);
    debug_assert_eq!(v.len(), v_heads * head_dim);
    debug_assert_eq!(g.len(), v_heads);
    debug_assert_eq!(beta.len(), v_heads);
    debug_assert_eq!(state.len(), v_heads * h2);
    debug_assert_eq!(out.len(), v_heads * head_dim);
    let mut kv_mem = vec![0.0f32; head_dim];
    let mut delta = vec![0.0f32; head_dim];
    for vh in 0..v_heads {
        let kh = vh / per_key;
        let qh = &q[kh * head_dim..(kh + 1) * head_dim];
        let kh_vec = &k[kh * head_dim..(kh + 1) * head_dim];
        let vh_vec = &v[vh * head_dim..(vh + 1) * head_dim];
        let decay = g[vh].exp();
        let beta_t = beta[vh];
        let s = &mut state[vh * h2..(vh + 1) * h2];
        kv_mem.fill(0.0);
        for d in 0..head_dim {
            let kd = kh_vec[d];
            let row = &mut s[d * head_dim..(d + 1) * head_dim];
            for x in row.iter_mut() {
                *x *= decay;
            }
            for (mem, &sv) in kv_mem.iter_mut().zip(row.iter()) {
                *mem += sv * kd;
            }
        }
        for i in 0..head_dim {
            delta[i] = (vh_vec[i] - kv_mem[i]) * beta_t;
        }
        let oh = &mut out[vh * head_dim..(vh + 1) * head_dim];
        oh.fill(0.0);
        for d in 0..head_dim {
            let kd = kh_vec[d];
            let qd = qh[d];
            let row = &mut s[d * head_dim..(d + 1) * head_dim];
            for i in 0..head_dim {
                let val = row[i] + kd * delta[i];
                row[i] = val;
                oh[i] += val * qd;
            }
        }
    }
}

/// GDN per-head gated RMS normalization.
///
/// `core` and `z` are `[v_heads, head_dim]`; `weight` is `[head_dim]`. Applies
/// the direct norm gain and the sigmoid output gate.
pub fn gdn_gated_norm(
    core: &[f32],
    z: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
    v_heads: usize,
    head_dim: usize,
) {
    debug_assert_eq!(core.len(), v_heads * head_dim);
    debug_assert_eq!(z.len(), v_heads * head_dim);
    debug_assert_eq!(out.len(), v_heads * head_dim);
    debug_assert_eq!(weight.len(), head_dim);
    for h in 0..v_heads {
        let x = &core[h * head_dim..(h + 1) * head_dim];
        let zz = &z[h * head_dim..(h + 1) * head_dim];
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        let dst = &mut out[h * head_dim..(h + 1) * head_dim];
        for d in 0..head_dim {
            dst[d] = x[d] * inv * weight[d] * sigmoid(zz[d]);
        }
    }
}

/// Indices of the `k` largest values, descending; ties prefer lower indices.
pub fn top_k_indices(values: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then_with(|| a.cmp(&b)));
    idx.truncate(k.min(idx.len()));
    idx
}

/// Indices of the `k` largest values sorted ascending (for gathering).
pub fn top_k_indices_ascending(values: &[f32], k: usize) -> Vec<usize> {
    let mut idx = top_k_indices(values, k);
    idx.sort_unstable();
    idx
}

/// Mean over streams of elementwise `sigmoid_mix * normalized` values.
///
/// `xnorm` and `mix` are flattened `[streams, hidden]`; `out` is `[hidden]`.
pub fn hc_mix_mean(
    xnorm: &[f32],
    mix_sigmoid: &[f32],
    streams: usize,
    hidden: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(xnorm.len(), streams * hidden);
    debug_assert_eq!(mix_sigmoid.len(), streams * hidden);
    debug_assert_eq!(out.len(), hidden);
    let inv = 1.0 / streams as f32;
    for (d, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for s in 0..streams {
            let idx = s * hidden + d;
            acc += mix_sigmoid[idx] * xnorm[idx];
        }
        *o = acc * inv;
    }
}

/// Stream injection weights `2 * sigmoid(raw[s] / streams)`.
pub fn hc_inject_weights(raw: &[f32], out: &mut [f32]) {
    let streams = raw.len();
    debug_assert_eq!(out.len(), streams);
    for s in 0..streams {
        out[s] = 2.0 * sigmoid(raw[s] / streams as f32);
    }
}

/// Add `y[d] * inject[s]` to every stream `s` of `stack[s, d]`.
pub fn hc_write(stack: &mut [f32], y: &[f32], inject: &[f32], streams: usize, hidden: usize) {
    debug_assert_eq!(stack.len(), streams * hidden);
    debug_assert_eq!(y.len(), hidden);
    debug_assert_eq!(inject.len(), streams);
    for s in 0..streams {
        let row = &mut stack[s * hidden..(s + 1) * hidden];
        let w = inject[s];
        for (dst, &v) in row.iter_mut().zip(y.iter()) {
            *dst += v * w;
        }
    }
}

/// Router distribution: softmax over all experts, then the top `top_k` experts
/// with normalized weights (ties prefer lower expert indices).
pub fn moe_route(logits: &mut [f32], top_k: usize) -> (Vec<usize>, Vec<f32>) {
    softmax_inplace(logits);
    let idx = top_k_indices(logits, top_k);
    let mut weights: Vec<f32> = idx.iter().map(|&i| logits[i]).collect();
    let sum: f32 = weights.iter().sum();
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for w in weights.iter_mut() {
            *w *= inv;
        }
    }
    (idx, weights)
}

/// Per-block indexer score: sum over heads of ReLU(head dot block) divided by
/// `sqrt(head_dim)`.
pub fn indexer_block_scores(q: &[f32], pooled: &[f32], heads: usize, head_dim: usize) -> Vec<f32> {
    debug_assert_eq!(q.len(), heads * head_dim);
    let blocks = if head_dim == 0 {
        0
    } else {
        pooled.len() / head_dim
    };
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; blocks];
    for (b, score) in out.iter_mut().enumerate() {
        let key = &pooled[b * head_dim..(b + 1) * head_dim];
        let mut acc = 0.0f32;
        for h in 0..heads {
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += qh[d] * key[d];
            }
            acc += dot.max(0.0);
        }
        *score = acc * scale;
    }
    out
}

/// Selected complete blocks (ascending) for the indexer budget.
pub fn select_indexer_blocks(scores: &[f32], budget_blocks: usize) -> Vec<usize> {
    if scores.len() <= budget_blocks {
        (0..scores.len()).collect()
    } else {
        top_k_indices_ascending(scores, budget_blocks)
    }
}

/// Physical token positions attended for the sparse attention query: every
/// token of the selected complete blocks plus the incomplete trailing block
/// (the tail outside the token budget).
pub fn indexer_attended_positions(
    complete_blocks: usize,
    tail_count: usize,
    compress_ratio: usize,
    selected_blocks: &[usize],
) -> Vec<usize> {
    let mut out = Vec::with_capacity(selected_blocks.len() * compress_ratio + tail_count);
    let mut blocks: Vec<usize> = selected_blocks.to_vec();
    blocks.sort_unstable();
    blocks.dedup();
    for &b in &blocks {
        if b >= complete_blocks {
            continue;
        }
        for r in 0..compress_ratio {
            out.push(b * compress_ratio + r);
        }
    }
    let tail_start = complete_blocks * compress_ratio;
    for r in 0..tail_count {
        out.push(tail_start + r);
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Combined attended token count helper: dense equivalent check.
#[cfg(test)]
fn _attended_len_for_all_blocks(complete_blocks: usize) -> usize {
    complete_blocks
}

/// Split-half rotation (unused helper kept for tests of the rotary layout).
#[cfg(test)]
fn rotate_half(x: &[f32]) -> Vec<f32> {
    let half = x.len() / 2;
    let mut out = Vec::with_capacity(x.len());
    for &v in &x[half..] {
        out.push(-v);
    }
    out.extend_from_slice(&x[..half]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_rms(x: &[f32], w: &[f32], eps: f64) -> Vec<f32> {
        let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0 / (ss / x.len() as f64 + eps).sqrt();
        x.iter()
            .zip(w.iter())
            .map(|(&v, &g)| (v as f64 * inv * g as f64) as f32)
            .collect()
    }

    #[test]
    fn rms_norm_matches_f64() {
        let x: Vec<f32> = (0..64).map(|i| ((i * 7) % 23) as f32 * 0.1 - 1.0).collect();
        let w: Vec<f32> = (0..64).map(|i| 0.5 + (i % 5) as f32 * 0.2).collect();
        let mut out = vec![0.0f32; 64];
        rms_norm(&x, &w, 1e-6, &mut out);
        let want = naive_rms(&x, &w, 1e-6);
        for (a, b) in out.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        // Grouped form applies the same normalization per consecutive block.
        let mut grouped = x.clone();
        rms_norm_groups_inplace(&mut grouped, &w, 16, 1e-6);
        for g in 0..4 {
            let part = &x[g * 16..(g + 1) * 16];
            let gain = &w[g * 16..(g + 1) * 16];
            let want = naive_rms(part, gain, 1e-6);
            for (a, b) in grouped[g * 16..(g + 1) * 16].iter().zip(want.iter()) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn l2norm_and_rope_match_explicit_formulas() {
        let mut x: Vec<f32> = (1..=128).map(|i| i as f32 * 0.01).collect();
        let orig = x.clone();
        l2norm_inplace(&mut x, 1e-6);
        let ss: f32 = orig.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss + 1e-6f32).sqrt();
        for (a, b) in x.iter().zip(orig.iter()) {
            assert!((a - b * inv).abs() < 1e-6);
        }

        let inv_freq = rope_inv_freq(1.0e7, 64);
        let mut q: Vec<f32> = (0..128)
            .map(|i| ((i * 13) % 29) as f32 * 0.07 - 0.5)
            .collect();
        let before = q.clone();
        rope_partial_inplace(&mut q, 37, &inv_freq);
        for j in 0..32 {
            let angle = 37.0f32 * inv_freq[j];
            let (s, c) = angle.sin_cos();
            let a = before[j];
            let b = before[j + 32];
            assert!((q[j] - (a * c - b * s)).abs() < 1e-5);
            assert!((q[j + 32] - (b * c + a * s)).abs() < 1e-5);
        }
        // Dimensions past the 64-dim rotary span are untouched.
        assert_eq!(&q[64..], &before[64..]);
        // The explicit duplicate-cos rotate_half form matches.
        let half = 32usize;
        for j in 0..half {
            let angle = 37.0f32 * inv_freq[j];
            let c = angle.cos();
            let s = angle.sin();
            let rot = {
                let mut v = vec![0.0f32; 64];
                let r = rotate_half(&before[..64]);
                for i in 0..64 {
                    v[i] = before[i] * c + r[i] * s;
                }
                v
            };
            assert!((q[j] - rot[j]).abs() < 1e-5);
            assert!((q[j + half] - rot[j + half]).abs() < 1e-5);
        }
    }

    #[test]
    fn conv_steps_implement_causal_taps() {
        let taps = [0.25f32, -0.5, 0.75, 1.5];
        let mut hist = [-2.0f32, -1.0, 0.5];
        // Input stream values -2, -1, 0.5 then current 3.0.
        let y = conv3_step_channel(&mut hist, &taps, 3.0);
        assert!((y - (0.25 * -2.0 + -0.5 * -1.0 + 0.75 * 0.5 + 1.5 * 3.0)).abs() < 1e-6);
        assert_eq!(hist, [-1.0, 0.5, 3.0]);
        let y2 = conv3_step_channel(&mut hist, &taps, 4.0);
        assert!((y2 - (0.25 * -1.0 + -0.5 * 0.5 + 0.75 * 3.0 + 1.5 * 4.0)).abs() < 1e-6);
        assert_eq!(hist, [0.5, 3.0, 4.0]);

        // Dilated conv: history holds the last 9 inputs; taps read 0, 3, 6
        // and the current input (dilation 3).
        let mut hist9: Vec<f32> = (0..9).map(|i| i as f32).collect();
        let y = conv_dilated_step_channel(&mut hist9, &taps, 10.0, 3);
        let want = 0.25 * 0.0 + -0.5 * 3.0 + 0.75 * 6.0 + 1.5 * 10.0;
        assert!((y - want).abs() < 1e-6);
        assert_eq!(&hist9[..8], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(hist9[8], 10.0);
    }

    #[test]
    fn gated_delta_step_matches_naive_matrix_update() {
        let k_heads = 2usize;
        let v_heads = 4usize;
        let head_dim = 3usize;
        let q: Vec<f32> = (0..k_heads * head_dim)
            .map(|i| 0.1 * (i as f32 + 1.0))
            .collect();
        let k: Vec<f32> = (0..k_heads * head_dim)
            .map(|i| -0.07 * (i as f32 + 2.0))
            .collect();
        let v: Vec<f32> = (0..v_heads * head_dim)
            .map(|i| 0.2 * (i as f32 - 4.0))
            .collect();
        let g: Vec<f32> = vec![-0.1, -0.5, -1.0, -0.01];
        let beta: Vec<f32> = vec![0.2, 0.7, 0.4, 0.9];
        let mut state: Vec<f32> = (0..v_heads * head_dim * head_dim)
            .map(|i| ((i * 11) % 17) as f32 * 0.03 - 0.2)
            .collect();
        let initial = state.clone();
        let mut out = vec![0.0f32; v_heads * head_dim];
        gated_delta_step(
            &q, &k, &v, &g, &beta, &mut state, &mut out, k_heads, v_heads, head_dim,
        );
        let per_key = v_heads / k_heads;
        for vh in 0..v_heads {
            let kh = vh / per_key;
            let kh_vec = &k[kh * head_dim..(kh + 1) * head_dim];
            let qh_vec = &q[kh * head_dim..(kh + 1) * head_dim];
            let vh_vec = &v[vh * head_dim..(vh + 1) * head_dim];
            let decay = (g[vh] as f64).exp();
            let mut s = vec![0.0f64; head_dim * head_dim];
            for d in 0..head_dim {
                for i in 0..head_dim {
                    s[d * head_dim + i] =
                        initial[vh * head_dim * head_dim + d * head_dim + i] as f64 * decay;
                }
            }
            let mut kv = vec![0.0f64; head_dim];
            for d in 0..head_dim {
                for i in 0..head_dim {
                    kv[i] += s[d * head_dim + i] * kh_vec[d] as f64;
                }
            }
            let delta: Vec<f64> = (0..head_dim)
                .map(|i| (vh_vec[i] as f64 - kv[i]) * beta[vh] as f64)
                .collect();
            for d in 0..head_dim {
                for i in 0..head_dim {
                    s[d * head_dim + i] += kh_vec[d] as f64 * delta[i];
                }
            }
            for i in 0..head_dim {
                let o: f64 = (0..head_dim)
                    .map(|d| s[d * head_dim + i] * qh_vec[d] as f64)
                    .sum();
                assert!(
                    (out[vh * head_dim + i] as f64 - o).abs() < 1e-5,
                    "head {vh} dim {i}: {} vs {o}",
                    out[vh * head_dim + i]
                );
                assert!((state[vh * head_dim * head_dim + i] as f64 - s[i] as f64).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn gates_and_special_functions() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!((silu(0.0)).abs() < 1e-7);
        assert!((softplus(100.0) - 100.0).abs() < 1e-5);
        assert!((softplus(0.0) - 2.0f32.ln()).abs() < 1e-6);
        let mut g = [0.0f32; 2];
        let mut beta = [0.0f32; 2];
        gdn_gates(
            &[-1.0, -0.5],
            &[0.25, -0.25],
            &[0.3, 0.1],
            &[0.0, 2.0],
            &mut g,
            &mut beta,
        );
        assert!((g[0] - (-1.0 * softplus(0.55))).abs() < 1e-6);
        assert!((g[1] - (-0.5 * softplus(-0.15))).abs() < 1e-6);
        assert!((beta[0] - 0.5).abs() < 1e-7);
        assert!((beta[1] - sigmoid(2.0)).abs() < 1e-7);
        assert_eq!(ple_stream_gate(0.0), 0.5);
        assert!((ple_stream_gate(-4.0) - sigmoid(-2.0)).abs() < 1e-6);
        assert!((ple_stream_gate(-1e-9) - sigmoid(-1e-3)).abs() < 1e-6);
        let mut s = [1.0f32, 2.0, 3.0];
        softmax_inplace(&mut s);
        let sum: f32 = s.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(s[2] > s[1] && s[1] > s[0]);
    }

    #[test]
    fn top_k_is_deterministic_with_ties() {
        let v = [1.0f32, 3.0, 3.0, 2.0, 3.0];
        assert_eq!(top_k_indices(&v, 3), vec![1, 2, 4]);
        assert_eq!(top_k_indices(&v, 10).len(), 5);
        assert_eq!(top_k_indices(&v, 0), Vec::<usize>::new());
        assert_eq!(top_k_indices_ascending(&v, 3), vec![1, 2, 4]);
        let w = [5.0f32, 1.0, 4.0, 1.0];
        assert_eq!(top_k_indices_ascending(&w, 2), vec![0, 2]);
    }

    #[test]
    fn hc_mixing_and_injection_match_reference_math() {
        let streams = 4usize;
        let hidden = 3usize;
        let mut xnorm = Vec::new();
        let mut mix = Vec::new();
        for s in 0..streams {
            for d in 0..hidden {
                xnorm.push((s * hidden + d) as f32 * 0.5 - 2.0);
                mix.push(sigmoid((s as f32 - d as f32) * 0.7));
            }
        }
        let mut out = vec![0.0f32; hidden];
        hc_mix_mean(&xnorm, &mix, streams, hidden, &mut out);
        for d in 0..hidden {
            let want: f32 = (0..streams)
                .map(|s| mix[s * hidden + d] * xnorm[s * hidden + d])
                .sum::<f32>()
                / streams as f32;
            assert!((out[d] - want).abs() < 1e-6);
        }
        // Stream mixing is an average, not a sum: constant weight 1 yields
        // the mean of the streams.
        let ones = vec![1.0f32; streams * hidden];
        hc_mix_mean(&xnorm, &ones, streams, hidden, &mut out);
        for d in 0..hidden {
            let mean: f32 = (0..streams).map(|s| xnorm[s * hidden + d]).sum::<f32>() / 4.0;
            assert!((out[d] - mean).abs() < 1e-6);
        }
        let raw = [0.0f32, 4.0, -4.0, 2.0];
        let mut inject = [0.0f32; 4];
        hc_inject_weights(&raw, &mut inject);
        for s in 0..4 {
            assert!((inject[s] - 2.0 * sigmoid(raw[s] / 4.0)).abs() < 1e-6);
        }
        assert!((inject[0] - 1.0).abs() < 1e-6);
        let mut stack: Vec<f32> = (0..streams * hidden).map(|i| i as f32).collect();
        let y = [1.0f32, -2.0, 0.5];
        hc_write(&mut stack, &y, &inject, streams, hidden);
        for s in 0..streams {
            for d in 0..hidden {
                let i = s * hidden + d;
                assert!((stack[i] - (i as f32 + y[d] * inject[s])).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn moe_routing_softmax_topk_and_renormalization() {
        let mut logits: Vec<f32> = (0..16).map(|i| (i as f32 * 0.31).sin() * 2.0).collect();
        let original = logits.clone();
        let (idx, weights) = moe_route(&mut logits, 3);
        assert_eq!(idx.len(), 3);
        let mut by_prob = (0..16).collect::<Vec<_>>();
        by_prob.sort_by(|&a, &b| original[b].total_cmp(&original[a]).then_with(|| a.cmp(&b)));
        assert_eq!(idx, by_prob[..3].to_vec());
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        // Probabilities themselves sum to one over the full vocabulary.
        assert!((logits.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // Every selected weight is its probability divided by the top sum.
        let top_sum: f32 = idx.iter().map(|&i| logits[i]).sum();
        for (w, &i) in weights.iter().zip(idx.iter()) {
            assert!((*w - logits[i] / top_sum).abs() < 1e-6);
        }
        // Ties break by lower expert index.
        let mut tied = [0.0f32; 6];
        tied[1] = 5.0;
        tied[3] = 5.0;
        tied[5] = 5.0;
        let (idx, _) = moe_route(&mut tied, 2);
        assert_eq!(idx, vec![1, 3]);
    }

    #[test]
    fn indexer_scoring_selection_and_attended_positions() {
        let heads = 2usize;
        let dim = 3usize;
        let q = [1.0f32, 0.0, 0.0, /* head 1 */ 0.0, 1.0, 0.0];
        // One shared key per block: head 0 reads dim 0, head 1 reads dim 1.
        // block 0: dots 2, 0; block 1: dots 0, 1; block 2: both negative.
        let pooled = [
            2.0f32, 0.0, 0.0, // block 0
            0.0, 1.0, 0.0, // block 1
            -1.0, -2.0, 0.0, // block 2
        ];
        let scores = indexer_block_scores(&q, &pooled, heads, dim);
        let s = 1.0 / (dim as f32).sqrt();
        assert!((scores[0] - 2.0 * s).abs() < 1e-6);
        assert!((scores[1] - 1.0 * s).abs() < 1e-6);
        assert_eq!(scores[2], 0.0);
        // Under budget all blocks are selected in order.
        assert_eq!(select_indexer_blocks(&scores, 8), vec![0, 1, 2]);
        // Over budget picks highest scores, returned ascending, ties low index.
        assert_eq!(select_indexer_blocks(&scores, 2), vec![0, 1]);
        let tie_scores = [1.0f32, 3.0, 3.0, 3.0];
        assert_eq!(select_indexer_blocks(&tie_scores, 2), vec![1, 2]);
        // Attended positions cover selected complete blocks plus the tail.
        let pos = indexer_attended_positions(4, 2, 4, &[3, 0, 3, 4]);
        assert_eq!(pos, vec![0, 1, 2, 3, 12, 13, 14, 15, 16, 17]);
        // Tail-only (no complete blocks selected) still attends current tokens.
        assert_eq!(indexer_attended_positions(0, 3, 4, &[]), vec![0, 1, 2]);
        // Dense equivalence for every context up to the 2048-token budget:
        // selecting every complete block plus the tail attends 0..=pos.
        for pos in 0..(512usize * 4) {
            let complete = (pos + 1) / 4;
            let tail = (pos + 1) % 4;
            let selected = select_indexer_blocks(&vec![0.0; complete], 512);
            let att = indexer_attended_positions(complete, tail, 4, &selected);
            assert_eq!(att, (0..=pos).collect::<Vec<_>>(), "pos {pos}");
        }
    }
}
