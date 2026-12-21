//! Shared scalar/vector CPU math kernels used by the architecture runners.
//!
//! All kernels operate on f32 activations, matching the reference
//! implementations' float32 math.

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
