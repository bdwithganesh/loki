//! CPU math kernels for the Muse-Glimmer (`muse-glimmer`) architecture.
//!
//! All kernels operate on f32 activations and f32 KV/state.

use crate::qwen4exp::ops::{sigmoid, silu};

pub use crate::qwen4exp::ops::rope_inv_freq;

/// RMS normalization without a gain: `x / sqrt(mean(x^2) + eps)`.
pub fn rms_norm_none(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(out.len(), n);
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv;
    }
}

/// Per-head RMS normalization with a direct multiplicative gain, in place.
///
/// `weight` has one gain per element of a head (`head_dim`); every head uses
/// the same vector. Q/K norm tensors (including the synthesized `3.87` query
/// gain and `1.0` key gain) are applied through this path.
pub fn rms_norm_heads_inplace(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) {
    debug_assert_eq!(x.len(), n_heads * head_dim);
    debug_assert_eq!(weight.len(), head_dim);
    for h in 0..n_heads {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        let mut ss = 0.0f32;
        for &v in head.iter() {
            ss += v * v;
        }
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for (d, v) in head.iter_mut().enumerate() {
            *v = *v * inv * weight[d];
        }
    }
}

/// Multiply `out` elementwise by `sigmoid(gate)` (raw gate projection).
pub fn sigmoid_mul_inplace(out: &mut [f32], gate: &[f32]) {
    debug_assert_eq!(out.len(), gate.len());
    for (o, &g) in out.iter_mut().zip(gate.iter()) {
        *o *= sigmoid(g);
    }
}

/// Fused SwiGLU activation: `gate[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
}

/// Logit post-processing: multiply by `multiplier`, then apply the final tanh
/// softcap: `cap * tanh(logit * multiplier / cap)`.
pub fn softcap_logits(logits: &mut [f32], multiplier: f32, cap: f32) {
    debug_assert!(cap > 0.0);
    let inv_cap = 1.0 / cap;
    for v in logits.iter_mut() {
        *v = cap * (*v * multiplier * inv_cap).tanh();
    }
}

/// First key position visible to a sliding-window query at `pos` (window
/// includes the query itself): `pos.saturating_sub(window - 1)`.
pub fn window_start(pos: usize, window: usize) -> usize {
    pos.saturating_sub(window.saturating_sub(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_none_matches_formula_and_ignores_gain() {
        let x: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.3).collect();
        let mut out = vec![0.0f32; 12];
        rms_norm_none(&x, 1e-5, &mut out);
        let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0 / (ss / 12.0 + 1e-5).sqrt();
        for (o, &v) in out.iter().zip(x.iter()) {
            assert!((*o as f64 - v as f64 * inv).abs() < 1e-6);
        }
        // Scaling the input scales the normalized result; there is no gain.
        let norm: f32 = out.iter().map(|v| v * v).sum::<f32>() / 12.0;
        assert!((norm - 1.0).abs() < 1e-4);
    }

    #[test]
    fn per_head_qk_norm_applies_387_and_identity_gains() {
        let head_dim = 8usize;
        let n_heads = 3usize;
        let mut x: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| ((i * 7) % 13) as f32 * 0.11 - 0.5)
            .collect();
        let orig = x.clone();
        let q_gain = vec![3.87f32; head_dim];
        rms_norm_heads_inplace(&mut x, n_heads, head_dim, &q_gain, 1e-5);
        for h in 0..n_heads {
            let part = &orig[h * head_dim..(h + 1) * head_dim];
            let ss: f32 = part.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / head_dim as f32 + 1e-5).sqrt();
            for d in 0..head_dim {
                let want = part[d] * inv * 3.87;
                assert!((x[h * head_dim + d] - want).abs() < 1e-5);
            }
        }
        let mut k = orig.clone();
        let k_gain = vec![1.0f32; head_dim];
        rms_norm_heads_inplace(&mut k, n_heads, head_dim, &k_gain, 1e-5);
        for h in 0..n_heads {
            let part = &orig[h * head_dim..(h + 1) * head_dim];
            let norm: f32 = part.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
            let kpart = &k[h * head_dim..(h + 1) * head_dim];
            let knorm: f32 = kpart.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
            assert!((knorm - norm / (norm + 1e-5)).abs() < 1e-4);
        }
    }

    #[test]
    fn gate_swiglu_softcap_and_window_formulas() {
        let mut out = [1.0f32, 2.0, -3.0];
        let gate = [0.0f32, 100.0, -100.0];
        sigmoid_mul_inplace(&mut out, &gate);
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[1] - 2.0).abs() < 1e-6);
        assert!(out[2].abs() < 1e-6);

        let mut g = [0.0f32, 1.0, -2.0];
        let up = [2.0f32, 3.0, 0.5];
        swiglu_inplace(&mut g, &up);
        assert!(g[0].abs() < 1e-6);
        assert!((g[1] - silu(1.0) * 3.0).abs() < 1e-6);
        assert!((g[2] - silu(-2.0) * 0.5).abs() < 1e-6);

        // Softcap: 20 * tanh(x * mult / 20), multiplier first then tanh.
        let mult = 0.196_116_13f32;
        let mut logits = [0.0f32, 1.5, -1.5, 100.0, -100.0];
        softcap_logits(&mut logits, mult, 20.0);
        assert!(logits[0].abs() < 1e-7);
        for (i, &raw) in [1.5f32, -1.5].iter().enumerate() {
            let want = 20.0 * (raw * mult / 20.0).tanh();
            assert!((logits[i + 1] - want).abs() < 1e-6);
        }
        // Large inputs saturate inside (-20, 20) without overflowing tanh.
        assert!(logits[3] > 0.0 && logits[3] < 20.0);
        assert!(logits[4] < 0.0 && logits[4] > -20.0);
        assert!((logits[3] - 20.0 * (100.0f32 * mult / 20.0).tanh()).abs() < 1e-5);
        let mut huge = [1000.0f32, -1000.0];
        softcap_logits(&mut huge, mult, 20.0);
        assert!((huge[0] - 20.0).abs() < 1e-4 && (huge[1] + 20.0).abs() < 1e-4);
        assert_eq!(window_start(0, 2048), 0);
        assert_eq!(window_start(1, 2048), 0);
        assert_eq!(window_start(2047, 2048), 0);
        assert_eq!(window_start(2048, 2048), 1);
        assert_eq!(window_start(3, 4), 0);
        assert_eq!(window_start(4, 4), 1);
        assert_eq!(window_start(5, 1), 5);
    }
}
