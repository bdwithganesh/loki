//! CPU math kernels for the MiMo-V2.6-Flash (`mimo2`) architecture.
//!
//! All kernels operate on f32 activations.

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

/// Per-row RMS normalization with a direct multiplicative gain.
///
/// `weight[i]` multiplies normalized element `i`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(weight.len(), n);
    debug_assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

/// Rotary inverse frequencies for a rotary span of `rotary_dim` dimensions.
pub fn rope_inv_freq(theta: f32, rotary_dim: usize) -> Vec<f32> {
    let half = rotary_dim / 2;
    let mut out = Vec::with_capacity(half);
    for j in 0..half {
        let exponent = (2 * j) as f32 / rotary_dim as f32;
        out.push(theta.powf(-exponent));
    }
    out
}

/// Partial rotary embedding over the first `2 * inv_freq.len()` dimensions of
/// one head.
///
/// Uses split-half pairing `(j, j + half)` (`rotate_half` layout): for each
/// pair, `out[j] = a*cos - b*sin` and `out[j+half] = b*cos + a*sin`. Dimensions
/// at or past the rotary span are left untouched.
pub fn apply_rope_partial(x: &mut [f32], head_dim: usize, pos: usize, inv_freq: &[f32]) {
    let half = inv_freq.len();
    let rotary_dim = 2 * half;
    debug_assert!(head_dim >= rotary_dim);
    debug_assert!(x.len() >= head_dim);
    if x.len() < rotary_dim {
        return;
    }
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

/// Softmax over attention scores with an optional extra sink logit column.
///
/// When `sink` is `Some(s)`, a raw (unscaled) logit `s` takes part in the
/// softmax denominator and maximum subtraction, and its probability is
/// discarded. When `sink` is `None`, this is a plain softmax over `scores`.
pub fn sink_softmax_weights(scores: &mut [f32], sink: Option<f32>) {
    if scores.is_empty() {
        return;
    }
    let mut max = sink.unwrap_or(f32::NEG_INFINITY);
    for &s in scores.iter() {
        if s > max {
            max = s;
        }
    }
    let mut sum = 0.0f32;
    for v in scores.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e;
    }
    if let Some(s) = sink {
        sum += (s - max).exp();
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in scores.iter_mut() {
            *v *= inv;
        }
    }
}

/// First logical position visible to a sliding-window query at `pos`.
///
/// `swa_prev` is the number of previous tokens attended, so the window spans
/// `swa_prev + 1` positions including the query itself (distance `swa_prev`
/// is allowed; distance `swa_prev + 1` is masked).
pub fn sliding_window_start(pos: usize, swa_prev: usize) -> usize {
    pos.saturating_sub(swa_prev)
}

/// Attention for one query head over a contiguous inclusive position range.
///
/// `q` has `head_dim` elements, each `key_at(pos)` slice has the same length,
/// and each `value_at(pos)` slice has `out.len()` elements (`v_head_dim`).
/// Scores are `(q . k) * scale` over `positions`, followed by softmax with an
/// optional raw sink logit, and `out = sum_j p_j * v_j`. `scores` is a reusable
/// scratch buffer (cleared on entry) to avoid per-head allocations.
#[allow(clippy::too_many_arguments)]
pub fn attention_head<'a, K, V>(
    q: &[f32],
    positions: std::ops::RangeInclusive<usize>,
    scale: f32,
    sink: Option<f32>,
    key_at: K,
    value_at: V,
    out: &mut [f32],
    scores: &mut Vec<f32>,
) where
    K: Fn(usize) -> &'a [f32],
    V: Fn(usize) -> &'a [f32],
{
    scores.clear();
    for pos in positions.clone() {
        let key = key_at(pos);
        debug_assert_eq!(key.len(), q.len());
        let mut dot = 0.0f32;
        for d in 0..q.len() {
            dot += q[d] * key[d];
        }
        scores.push(dot * scale);
    }
    sink_softmax_weights(scores, sink);
    out.fill(0.0);
    for (i, pos) in positions.enumerate() {
        let w = scores[i];
        let value = value_at(pos);
        debug_assert_eq!(value.len(), out.len());
        for d in 0..out.len() {
            out[d] += w * value[d];
        }
    }
}

/// Router selection with sigmoid scores, a selection-only bias, and unbiased
/// normalized weights.
///
/// `scores = sigmoid(logits)`; experts are ranked by `scores + bias` (ties
/// prefer the lower index) and the top `top_k` are kept. The output weights are
/// the unbiased `scores[i]` renormalized by `sum + 1e-20`. Indices are emitted
/// in ascending expert order so downstream accumulation order is deterministic.
pub fn moe_route(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    out_idx: &mut [usize],
    out_w: &mut [f32],
) {
    let n = logits.len();
    debug_assert_eq!(bias.len(), n);
    debug_assert!(top_k <= n);
    debug_assert!(out_idx.len() >= top_k);
    debug_assert!(out_w.len() >= top_k);
    let k = top_k.min(n).min(out_idx.len()).min(out_w.len());
    let scores: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let ca = scores[a] + bias[a];
        let cb = scores[b] + bias[b];
        cb.total_cmp(&ca).then_with(|| a.cmp(&b))
    });
    let mut selected: Vec<usize> = order[..k].to_vec();
    selected.sort_unstable();
    let denom: f32 = selected.iter().map(|&i| scores[i]).sum::<f32>() + 1e-20;
    for (slot, &idx) in selected.iter().enumerate() {
        out_idx[slot] = idx;
        out_w[slot] = scores[idx] / denom;
    }
}

/// SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    for i in 0..gate.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_rms_f64(x: &[f32], w: &[f32], eps: f64) -> Vec<f32> {
        let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0 / (ss / x.len() as f64 + eps).sqrt();
        x.iter()
            .zip(w.iter())
            .map(|(&v, &g)| (v as f64 * inv * g as f64) as f32)
            .collect()
    }

    #[test]
    fn rms_norm_matches_f64_reference() {
        let x: Vec<f32> = (0..96)
            .map(|i| ((i * 11) % 37) as f32 * 0.09 - 1.5)
            .collect();
        let w: Vec<f32> = (0..96).map(|i| 0.4 + (i % 7) as f32 * 0.13).collect();
        let mut out = vec![0.0f32; 96];
        rms_norm(&x, &w, 1e-6, &mut out);
        let want = naive_rms_f64(&x, &w, 1e-6);
        for (a, b) in out.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn sigmoid_and_swiglu_formulas() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!((sigmoid(2.5) - 1.0 / (1.0 + (-2.5f32).exp())).abs() < 1e-7);
        assert!((silu(0.0)).abs() < 1e-7);
        assert!((silu(1.5) - 1.5 * sigmoid(1.5)).abs() < 1e-6);
        let gate = [0.5f32, -1.25, 2.0, 0.0];
        let up = [1.5f32, 0.75, -0.5, 3.0];
        let mut out = [0.0f32; 4];
        swiglu(&gate, &up, &mut out);
        for i in 0..4 {
            let want = silu(gate[i]) * up[i];
            assert!((out[i] - want).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_is_partial_split_half_with_per_theta_frequencies() {
        for (theta, pos) in [(1.0e7f32, 0usize), (1.0e7, 37), (1.0e4, 129), (1.0e4, 1000)] {
            let inv = rope_inv_freq(theta, 64);
            assert_eq!(inv.len(), 32);
            for j in 0..32 {
                let want = (theta as f64).powf(-(2.0 * j as f64) / 64.0);
                assert!(
                    (inv[j] as f64 - want).abs() <= want.abs() * 1e-5 + 1e-12,
                    "j={j} theta={theta}: {} vs {want}",
                    inv[j]
                );
            }
            let head_dim = 192usize;
            let mut x: Vec<f32> = (0..head_dim)
                .map(|i| ((i * 17) % 31) as f32 * 0.04 - 0.6)
                .collect();
            let before = x.clone();
            apply_rope_partial(&mut x, head_dim, pos, &inv);
            for j in 0..32 {
                let angle = pos as f32 * inv[j];
                let (s, c) = angle.sin_cos();
                let a = before[j];
                let b = before[j + 32];
                assert!((x[j] - (a * c - b * s)).abs() < 1e-5);
                assert!((x[j + 32] - (b * c + a * s)).abs() < 1e-5);
            }
            // Dimensions outside the first 64 are passed through untouched.
            assert_eq!(&x[64..], &before[64..]);
        }
    }

    #[test]
    fn sink_softmax_matches_explicit_softmax_and_drop() {
        let scores = [0.75f32, -1.25, 2.0, 0.1, 0.1];
        let sink = -0.4f32;
        let mut got = scores;
        sink_softmax_weights(&mut got, Some(sink));
        // Explicit softmax over `scores ++ [sink]`, then drop the sink entry.
        let mut full: Vec<f64> = scores.iter().map(|&v| v as f64).collect();
        full.push(sink as f64);
        let max = full.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = full.iter().map(|v| (v - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for i in 0..scores.len() {
            let want = (exps[i] / sum) as f32;
            assert!((got[i] - want).abs() < 1e-6, "{i}: {} vs {want}", got[i]);
        }
        assert!(got.iter().sum::<f32>() < 1.0);

        // Without a sink, the weights sum to one.
        let mut plain = scores;
        sink_softmax_weights(&mut plain, None);
        assert!((plain.iter().sum::<f32>() - 1.0).abs() < 1e-6);

        // A dominant positive sink shrinks every positional weight.
        let mut shrunk = scores;
        sink_softmax_weights(&mut shrunk, Some(50.0));
        for i in 0..scores.len() {
            assert!(shrunk[i] < got[i], "sink should reduce weight {i}");
        }
        assert!(shrunk.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn sliding_window_boundary_allows_previous_span_and_masks_older() {
        // Real geometry: 128 previous positions, span 129 including the query.
        assert_eq!(sliding_window_start(0, 128), 0);
        assert_eq!(sliding_window_start(1, 128), 0);
        assert_eq!(sliding_window_start(128, 128), 0);
        assert_eq!(sliding_window_start(129, 128), 1);
        assert_eq!(sliding_window_start(130, 128), 2);
        let positions: Vec<usize> = (sliding_window_start(129, 128)..=129).collect();
        assert_eq!(positions.len(), 129);
        // Distance 128 (position 1) is eligible; distance 129 (position 0) is masked.
        assert!(positions.first() == Some(&1));
        assert!(!positions.contains(&0));
        assert_eq!(positions.last(), Some(&129));
        // The 129-position window maps to 129 distinct ring rows at wrap.
        let ring = 129usize;
        let rows: std::collections::BTreeSet<usize> = positions.iter().map(|p| p % ring).collect();
        assert_eq!(rows.len(), 129);
        let later: Vec<usize> = (sliding_window_start(130, 128)..=130).collect();
        assert_eq!(later.len(), 129);
        assert_eq!(later.first(), Some(&2));
        assert_eq!(later.last(), Some(&130));
        let later_rows: std::collections::BTreeSet<usize> =
            later.iter().map(|p| p % ring).collect();
        assert_eq!(later_rows.len(), 129);
        // Tiny geometry used by the golden fixture: 4 previous + query = 5.
        assert_eq!(sliding_window_start(7, 4), 3);
        assert_eq!((3..=7).count(), 5);
    }

    #[test]
    fn attention_head_scores_keys_with_optional_sink_and_value_width() {
        // head_dim 4 for q/k, v width 3; two cached positions.
        let q = [1.0f32, 0.0, -1.0, 0.5];
        let keys = [
            [0.5f32, 1.0, 0.0, -1.0],
            [2.0f32, -0.5, 1.0, 0.25],
            [0.0f32, 0.0, 0.0, 0.0],
        ];
        let values = [[1.0f32, 2.0, 3.0], [-1.0f32, 0.5, 4.0], [9.0f32, 9.0, 9.0]];
        let scale = 1.0 / (4.0f32).sqrt();
        for sink in [None, Some(-0.7f32), Some(1.3f32)] {
            let mut out = [0.0f32; 3];
            let mut scores = Vec::new();
            attention_head(
                &q,
                0..=1,
                scale,
                sink,
                |p| &keys[p],
                |p| &values[p],
                &mut out,
                &mut scores,
            );
            assert_eq!(scores.len(), 2);
            let d0: f64 = q
                .iter()
                .zip(keys[0].iter())
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum();
            let d1: f64 = q
                .iter()
                .zip(keys[1].iter())
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum();
            let mut logits = vec![d0 * scale as f64, d1 * scale as f64];
            if let Some(s) = sink {
                logits.push(s as f64);
            }
            let max = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = logits.iter().map(|v| (v - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let p0 = exps[0] / sum;
            let p1 = exps[1] / sum;
            for d in 0..3 {
                let want = p0 * values[0][d] as f64 + p1 * values[1][d] as f64;
                assert!(
                    (out[d] as f64 - want).abs() < 1e-5,
                    "sink={sink:?} d={d}: {} vs {want}",
                    out[d]
                );
            }
        }
        // An empty range produces zero output and an empty score buffer.
        let mut out = [7.0f32; 3];
        let mut scores = vec![1.0f32; 5];
        attention_head(
            &q,
            4..=3,
            scale,
            Some(0.5),
            |p| &keys[p],
            |p| &values[p],
            &mut out,
            &mut scores,
        );
        assert_eq!(out, [0.0f32; 3]);
        assert!(scores.is_empty());
    }

    #[test]
    fn moe_route_uses_bias_for_choice_and_unbiased_normalized_weights() {
        // 6 experts, top-3: bias promotes expert 5 and 0; weights come from
        // the unbiased sigmoid scores of the selected experts.
        let logits = [0.2f32, 1.0, -0.5, 0.8, 0.7, -1.5];
        let bias = [0.9f32, -5.0, 1.2, -5.0, -5.0, 2.0];
        let mut idx = [usize::MAX; 3];
        let mut w = [0.0f32; 3];
        moe_route(&logits, &bias, 3, &mut idx, &mut w);
        // Choices: e5 (-0.817+2), e2 (0.377+1.2), e0 (0.55+0.9), e3, e4, e1.
        assert_eq!(idx, [0, 2, 5]);
        let s: Vec<f64> = logits
            .iter()
            .map(|&v| 1.0 / (1.0 + (-(v as f64)).exp()))
            .collect();
        let denom = s[0] + s[2] + s[5] + 1e-20;
        for (slot, &expert) in idx.iter().enumerate() {
            let want = (s[expert] / denom) as f32;
            assert!(
                (w[slot] - want).abs() < 1e-6,
                "{slot}: {} vs {want}",
                w[slot]
            );
        }
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // Without bias, selection follows the sigmoid (monotone in logits).
        let mut idx2 = [usize::MAX; 3];
        let mut w2 = [0.0f32; 3];
        moe_route(&logits, &[0.0; 6], 3, &mut idx2, &mut w2);
        assert_eq!(idx2, [1, 3, 4]);

        // Ties in choice prefer the lower expert index.
        let tied = [0.0f32; 6];
        let mut idx3 = [usize::MAX; 2];
        let mut w3 = [0.0f32; 2];
        moe_route(&tied, &[0.0; 6], 2, &mut idx3, &mut w3);
        assert_eq!(idx3, [0, 1]);
        assert!((w3[0] - 0.5).abs() < 1e-6 && (w3[1] - 0.5).abs() < 1e-6);

        // Very negative logits keep the weights finite through the 1e-20 floor.
        let tiny = vec![-200.0f32; 256];
        let bias = vec![0.0f32; 256];
        let mut idx4 = [usize::MAX; 8];
        let mut w4 = [0.0f32; 8];
        moe_route(&tiny, &bias, 8, &mut idx4, &mut w4);
        assert_eq!(idx4.to_vec(), (0..8).collect::<Vec<_>>());
        assert!(w4.iter().all(|v| v.is_finite()));

        // 256 experts top-8 with distinct choices select the top 8 indices,
        // emitted in ascending order.
        let logits256: Vec<f32> = (0..256).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
        let bias256: Vec<f32> = (0..256).map(|i| (i as f32 * 0.11).cos() * 0.2).collect();
        let mut idx5 = [usize::MAX; 8];
        let mut w5 = [0.0f32; 8];
        moe_route(&logits256, &bias256, 8, &mut idx5, &mut w5);
        let mut ranked: Vec<usize> = (0..256).collect();
        ranked.sort_by(|&a, &b| {
            let ca = sigmoid(logits256[a]) + bias256[a];
            let cb = sigmoid(logits256[b]) + bias256[b];
            cb.total_cmp(&ca).then_with(|| a.cmp(&b))
        });
        let mut expected: Vec<usize> = ranked[..8].to_vec();
        expected.sort_unstable();
        assert_eq!(idx5.to_vec(), expected);
        assert!(idx5.windows(2).all(|w| w[0] < w[1]));
        assert!((w5.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
}
