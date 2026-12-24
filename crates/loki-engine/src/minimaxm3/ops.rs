//! Pure f32 math kernels for the MiniMax-M3 CPU runner: RMSNorm, partial
//! NeoX RoPE, SwiGLU-OAI, sigmoid routing with selection bias, and MSA
//! (MiniMax Sparse Attention) block selection plus sparse attention.

use std::cmp::Ordering;
use std::sync::Mutex;

use half::f16;
#[cfg(target_arch = "x86_64")]
use loki_gguf::quant::{simd_backend, SimdBackend};

use crate::forward::SendPtr;
pub(crate) use crate::minimaxm3::config::SWIGLU_LIMIT;
use crate::minimaxm3::config::{MinimaxM3Config, MOE_NORM_MIN_SUM, SWIGLU_ALPHA};
use crate::minimaxm3::state::MsaLayerState;
use crate::par::parallel_for;
use crate::EngineError;

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `out = x * rsqrt(mean(x^2) + eps) * w`.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), out.len());
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    let scale = 1.0 / (sum / n as f32 + eps).sqrt();
    for ((dst, &v), &weight) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
        *dst = v * scale * weight;
    }
}

pub fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), w.len());
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v * v;
    }
    let scale = 1.0 / (sum / n as f32 + eps).sqrt();
    for (v, &weight) in x.iter_mut().zip(w.iter()) {
        *v = *v * scale * weight;
    }
}

/// Apply RMSNorm independently to every `head_dim`-sized slice of `buf`
/// using the single broadcast weight vector `w`.
pub fn rms_norm_heads_inplace(buf: &mut [f32], w: &[f32], eps: f32, head_dim: usize) {
    debug_assert_eq!(w.len(), head_dim);
    debug_assert_eq!(buf.len() % head_dim, 0);
    for head in buf.chunks_exact_mut(head_dim) {
        rms_norm_inplace(head, w, eps);
    }
}

/// Inverse frequencies `theta^(-2j/rotary_dim)` for `j in 0..rotary_dim/2`.
pub fn rope_inv_freq(theta: f32, rotary_dim: usize) -> Vec<f32> {
    let half = rotary_dim / 2;
    (0..half)
        .map(|j| {
            let exponent = (2 * j) as f32 / rotary_dim as f32;
            1.0 / theta.powf(exponent)
        })
        .collect()
}

/// Partial NeoX RoPE per head over `x` (`[heads][head_dim]`): for each head,
/// rotate pairs `(j, j + rotary_dim/2)` for `j in 0..rotary_dim/2`; dimensions
/// `>= rotary_dim` stay unchanged.
pub fn partial_rope_inplace(
    x: &mut [f32],
    pos: usize,
    rotary_dim: usize,
    head_dim: usize,
    inv_freq: &[f32],
) {
    debug_assert!(head_dim > 0);
    debug_assert_eq!(x.len() % head_dim, 0);
    debug_assert!(rotary_dim <= head_dim && rotary_dim % 2 == 0);
    let half = rotary_dim / 2;
    if half == 0 {
        return;
    }
    debug_assert!(inv_freq.len() >= half);
    let pos = pos as f32;
    let rotation: Vec<(f32, f32)> = inv_freq[..half]
        .iter()
        .map(|&freq| (pos * freq).sin_cos())
        .collect();
    for head in x.chunks_exact_mut(head_dim) {
        for (j, &(sin, cos)) in rotation.iter().enumerate() {
            let a = head[j];
            let b = head[j + half];
            head[j] = a * cos - b * sin;
            head[j + half] = b * cos + a * sin;
        }
    }
}

/// Scalar SwiGLU-OAI activation: `g = min(gate, 7)`, `u = clamp(up, -7, 7)`,
/// `(u + 1) * g * sigmoid(1.702 * g)`.
#[inline]
pub fn swiglu_oai_value(gate: f32, up: f32) -> f32 {
    let g = gate.min(SWIGLU_LIMIT);
    let u = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
    (u + 1.0) * g * sigmoid(SWIGLU_ALPHA * g)
}

/// SwiGLU-OAI activation: `g = min(gate, 7)`, `u = clamp(up, -7, 7)`,
/// `out = (u + 1) * g * sigmoid(1.702 * g)`.
pub fn swiglu_oai(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    for ((dst, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
        *dst = swiglu_oai_value(g, u);
    }
}

/// Sigmoid MoE routing: select `topk` experts by `sigmoid(logits) + bias`
/// (descending score, deterministic tie break toward the lower expert id),
/// weight the selected experts by their unbiased sigmoid probabilities,
/// normalize by the clamped sum (`>= 2^-14`), and multiply by `scale`.
pub fn route_moe(
    logits: &[f32],
    bias: &[f32],
    topk: usize,
    scale: f32,
    out_idx: &mut [usize],
    out_w: &mut [f32],
) -> Result<(), EngineError> {
    let n = logits.len();
    if n == 0 || bias.len() != n || topk == 0 || topk > n {
        return Err(EngineError::Inference(format!(
            "minimaxm3 route_moe: invalid sizes (experts {n}, bias {}, topk {topk})",
            bias.len()
        )));
    }
    if out_idx.len() < topk || out_w.len() < topk {
        return Err(EngineError::Inference(
            "minimaxm3 route_moe: output buffers smaller than topk".into(),
        ));
    }
    let mut probs = vec![0.0f32; n];
    let mut order: Vec<(f32, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let p = sigmoid(logits[i]);
        probs[i] = p;
        let mut score = p + bias[i];
        if score.is_nan() {
            score = f32::NEG_INFINITY;
        }
        order.push((score, i));
    }
    order.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut sum = 0.0f32;
    for (r, &(_, expert)) in order.iter().take(topk).enumerate() {
        out_idx[r] = expert;
        sum += probs[expert];
    }
    let denom = if sum.is_finite() {
        sum.max(MOE_NORM_MIN_SUM)
    } else {
        MOE_NORM_MIN_SUM
    };
    let factor = scale / denom;
    for (r, &(_, expert)) in order.iter().take(topk).enumerate() {
        out_w[r] = probs[expert] * factor;
    }
    Ok(())
}

/// Dot product with eight independent sums, so the compiler can vectorize it.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    let mut sums = [0.0f32; 8];
    for (x, y) in a8.iter().zip(b8) {
        for lane in 0..8 {
            sums[lane] += x[lane] * y[lane];
        }
    }
    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    sums.iter().sum::<f32>() + tail
}

/// Append `scale * dot(query, key)` for `rows` f16 keys that start `stride`
/// values apart.
fn score_keys(
    query: &[f32],
    keys: &[f16],
    stride: usize,
    rows: usize,
    scale: f32,
    out: &mut Vec<f32>,
) {
    assert!(rows == 0 || (rows - 1) * stride + query.len() <= keys.len());
    #[cfg(target_arch = "x86_64")]
    if f16_simd() {
        // SAFETY: the features were detected and the assertion bounds all rows.
        unsafe { score_keys_avx2(query, keys, stride, rows, scale, out) };
        return;
    }
    for row in 0..rows {
        let key = &keys[row * stride..row * stride + query.len()];
        let sum: f32 = query.iter().zip(key).map(|(q, k)| q * k.to_f32()).sum();
        out.push(sum * scale);
    }
}

/// `out += sum of weights[i] * values[i * stride..]`.
fn mix_values(weights: &[f32], values: &[f16], stride: usize, out: &mut [f32]) {
    assert!(weights.is_empty() || (weights.len() - 1) * stride + out.len() <= values.len());
    #[cfg(target_arch = "x86_64")]
    if f16_simd() {
        // SAFETY: the features were detected and the assertion bounds all rows.
        unsafe { mix_values_avx2(weights, values, stride, out) };
        return;
    }
    for (row, &weight) in weights.iter().enumerate() {
        for (sum, value) in out.iter_mut().zip(&values[row * stride..]) {
            *sum += weight * value.to_f32();
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn f16_simd() -> bool {
    simd_backend() != SimdBackend::Scalar
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn score_keys_avx2(
    query: &[f32],
    keys: &[f16],
    stride: usize,
    rows: usize,
    scale: f32,
    out: &mut Vec<f32>,
) {
    use std::arch::x86_64::*;
    let n = query.len();
    let main = n / 32 * 32;
    for row in 0..rows {
        let key = keys.as_ptr().add(row * stride);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i < main {
            for (lane, sum) in acc.iter_mut().enumerate() {
                let at = i + lane * 8;
                let k = _mm256_cvtph_ps(_mm_loadu_si128(key.add(at).cast()));
                *sum = _mm256_fmadd_ps(k, _mm256_loadu_ps(query.as_ptr().add(at)), *sum);
            }
            i += 32;
        }
        let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
        let mut total: f32 = lanes.iter().sum();
        while i < n {
            total += (*key.add(i)).to_f32() * query[i];
            i += 1;
        }
        out.push(total * scale);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mix_values_avx2(weights: &[f32], values: &[f16], stride: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let main = n / 64 * 64;
    let mut i = 0;
    while i < main {
        // 64 output values stay in registers while all rows are added.
        let mut acc = [_mm256_setzero_ps(); 8];
        for (lane, sum) in acc.iter_mut().enumerate() {
            *sum = _mm256_loadu_ps(out.as_ptr().add(i + lane * 8));
        }
        for (row, &weight) in weights.iter().enumerate() {
            let value = values.as_ptr().add(row * stride + i);
            let w = _mm256_set1_ps(weight);
            for (lane, sum) in acc.iter_mut().enumerate() {
                let v = _mm256_cvtph_ps(_mm_loadu_si128(value.add(lane * 8).cast()));
                *sum = _mm256_fmadd_ps(w, v, *sum);
            }
        }
        for (lane, sum) in acc.iter().enumerate() {
            _mm256_storeu_ps(out.as_mut_ptr().add(i + lane * 8), *sum);
        }
        i += 64;
    }
    if i < n {
        for (row, &weight) in weights.iter().enumerate() {
            for d in i..n {
                out[d] += weight * (*values.as_ptr().add(row * stride + d)).to_f32();
            }
        }
    }
}

/// MSA indexer block selection for consecutive query positions.
///
/// `iq` is `[tokens][heads][indexer_head_dim]` with the first token at
/// `start_pos`; `out_blocks` receives `tokens * heads` ascending block lists.
/// For each indexer head (one per KV head), score every existing block of
/// `block_size` tokens by the maximum dot product between the query vector and
/// the visible indexer keys `t <= position` in that block. The newest
/// `local_blocks` existing blocks are forced (`+inf`). The
/// top-`min(top_k_blocks, existing_blocks)` blocks are selected (descending
/// score, ties toward the higher block index).
pub fn select_blocks(
    iq: &[f32],
    idx_k: &[f32],
    start_pos: usize,
    cfg: &MinimaxM3Config,
    out_blocks: &mut [Vec<usize>],
) -> Result<(), EngineError> {
    let heads = cfg.indexer_heads;
    let idim = cfg.indexer_head_dim;
    let row = heads * idim;
    if row == 0 || iq.is_empty() || iq.len() % row != 0 || out_blocks.len() * idim != iq.len() {
        return Err(EngineError::Inference(format!(
            "minimaxm3 select_blocks: expected {heads} indexer heads of dimension {idim}"
        )));
    }
    if idx_k.len() % idim != 0 {
        return Err(EngineError::Inference(
            "minimaxm3 select_blocks: bad indexer key cache shape".into(),
        ));
    }
    let positions = idx_k.len() / idim;
    let last = start_pos + iq.len() / row - 1;
    if last >= positions {
        return Err(EngineError::Inference(format!(
            "minimaxm3 select_blocks: query position {last} exceeds cached positions {positions}"
        )));
    }
    let query = |task: usize| &iq[task * idim..(task + 1) * idim];
    if last / cfg.indexer_block_size < cfg.indexer_top_k {
        // Every block is visible, so there is nothing to score.
        for (task, selected) in out_blocks.iter_mut().enumerate() {
            select_head_blocks(query(task), idx_k, start_pos + task / heads, cfg, selected);
        }
        return Ok(());
    }
    let lists: Vec<Mutex<&mut Vec<usize>>> = out_blocks.iter_mut().map(Mutex::new).collect();
    parallel_for(lists.len(), |task| {
        let mut selected = lists[task].lock().unwrap_or_else(|p| p.into_inner());
        select_head_blocks(
            query(task),
            idx_k,
            start_pos + task / heads,
            cfg,
            &mut selected,
        );
    });
    Ok(())
}

fn select_head_blocks(
    query: &[f32],
    idx_k: &[f32],
    q_pos: usize,
    cfg: &MinimaxM3Config,
    selected: &mut Vec<usize>,
) {
    let idim = cfg.indexer_head_dim;
    let block_size = cfg.indexer_block_size;
    let q_block = q_pos / block_size;
    let num_blocks = q_block + 1;
    selected.clear();
    selected.extend(0..num_blocks);
    if cfg.indexer_top_k >= num_blocks {
        return;
    }
    let mut block_scores = vec![f32::NEG_INFINITY; num_blocks];
    for (b, score) in block_scores.iter_mut().enumerate() {
        if b + cfg.indexer_local_blocks > q_block {
            *score = f32::INFINITY;
            continue;
        }
        let keys = &idx_k[b * block_size * idim..(b + 1) * block_size * idim];
        for key in keys.chunks_exact(idim) {
            let s = dot(query, key);
            if !s.is_nan() && s > *score {
                *score = s;
            }
        }
    }
    selected.sort_by(|&a, &b| {
        block_scores[b]
            .partial_cmp(&block_scores[a])
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.cmp(&a))
    });
    selected.truncate(cfg.indexer_top_k);
    selected.sort_unstable();
}

fn softmax_row(scores: &mut [f32]) {
    let max = scores
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        scores.fill(0.0);
        return;
    }
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        if s.is_finite() {
            let e = (*s - max).exp();
            *s = e;
            sum += e;
        } else {
            *s = 0.0;
        }
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for s in scores.iter_mut() {
            *s *= inv;
        }
    } else {
        scores.fill(0.0);
    }
}

/// MSA sparse GQA attention for consecutive query positions.
///
/// `q` and `out` are `[tokens][n_head][head_dim]` with the first token at
/// `start_pos`; `blocks` holds `tokens * n_head_kv` selected block lists
/// (ascending). Query head `m` reads KV head `m / group` where
/// `group = n_head / n_head_kv`. Only keys `t <= position` in selected blocks
/// are attended.
pub fn msa_attention(
    q: &[f32],
    start_pos: usize,
    layer_state: &MsaLayerState,
    blocks: &[Vec<usize>],
    cfg: &MinimaxM3Config,
    out: &mut [f32],
) -> Result<(), EngineError> {
    let hd = cfg.head_dim;
    let n_head = cfg.n_head;
    let n_kv = cfg.n_head_kv;
    let row = n_head * hd;
    if q.is_empty() || q.len() % row != 0 || out.len() != q.len() {
        return Err(EngineError::Inference(
            "minimaxm3 msa_attention: query/output shape mismatch".into(),
        ));
    }
    let tokens = q.len() / row;
    if blocks.len() != tokens * n_kv {
        return Err(EngineError::Inference(format!(
            "minimaxm3 msa_attention: expected {} block lists, got {}",
            tokens * n_kv,
            blocks.len()
        )));
    }
    let last = start_pos + tokens - 1;
    if last >= layer_state.capacity {
        return Err(EngineError::Inference(format!(
            "minimaxm3 msa_attention: position {last} exceeds state capacity {}",
            layer_state.capacity
        )));
    }
    let group = n_head / n_kv;
    let out_ptr = SendPtr(out.as_mut_ptr());
    parallel_for(tokens * n_head, |task| {
        let (token, head) = (task / n_head, task % n_head);
        let kv_head = head / group;
        // SAFETY: every task owns the output of its own query head.
        let out = unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(task * hd), hd) };
        attend_head(
            &q[task * hd..(task + 1) * hd],
            start_pos + token,
            kv_head,
            layer_state,
            &blocks[token * n_kv + kv_head],
            cfg,
            out,
        );
    });
    Ok(())
}

fn attend_head(
    query: &[f32],
    q_pos: usize,
    kv_head: usize,
    layer_state: &MsaLayerState,
    blocks: &[usize],
    cfg: &MinimaxM3Config,
    out: &mut [f32],
) {
    let hd = cfg.head_dim;
    let stride = cfg.n_head_kv * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    // First position and length of every visible block.
    let runs = || {
        blocks.iter().filter_map(|&block| {
            let start = block * cfg.indexer_block_size;
            let end = (start + cfg.indexer_block_size).min(q_pos + 1);
            (start < end).then(|| (start, end - start))
        })
    };
    let mut scores: Vec<f32> = Vec::with_capacity(runs().map(|(_, rows)| rows).sum());
    for (start, rows) in runs() {
        let keys = &layer_state.k[start * stride + kv_head * hd..];
        score_keys(query, keys, stride, rows, scale, &mut scores);
    }
    softmax_row(&mut scores);
    out.fill(0.0);
    let mut weights = scores.as_slice();
    for (start, rows) in runs() {
        let (run, rest) = weights.split_at(rows);
        weights = rest;
        let values = &layer_state.v[start * stride + kv_head * hd..];
        mix_values(run, values, stride, out);
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::synthetic_config;
    use super::*;

    #[test]
    fn rms_norm_matches_manual() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32, 1.5, 0.5, 2.0];
        let mut out = [0.0f32; 4];
        rms_norm(&x, &w, 1e-6, &mut out);
        let mean_sq = (1.0 + 4.0 + 9.0 + 16.0) / 4.0;
        let scale = 1.0 / (mean_sq + 1e-6f32).sqrt();
        for i in 0..4 {
            assert!((out[i] - x[i] * scale * w[i]).abs() < 1e-6);
        }
        let mut inplace = x;
        rms_norm_inplace(&mut inplace, &w, 1e-6);
        assert_eq!(inplace, out);
        // Head-wise broadcast.
        let mut heads = x.to_vec();
        rms_norm_heads_inplace(&mut heads, &[1.0, 1.0], 1e-6, 2);
        let s0 = 1.0 / ((1.0f32 + 4.0) / 2.0 + 1e-6).sqrt();
        let s1 = 1.0 / ((9.0f32 + 16.0) / 2.0 + 1e-6).sqrt();
        assert!((heads[0] - 1.0 * s0).abs() < 1e-6);
        assert!((heads[2] - 3.0 * s1).abs() < 1e-6);
    }

    #[test]
    fn partial_rope_rotates_only_first_dims_per_head() {
        let inv = rope_inv_freq(1e7, 8);
        assert_eq!(inv.len(), 4);
        let mut x = vec![0.0f32; 16];
        for h in 0..2 {
            let base = h * 8;
            for d in 0..8 {
                x[base + d] = (h * 10 + d + 1) as f32;
            }
        }
        let original = x.clone();
        partial_rope_inplace(&mut x, 3, 8, 8, &inv);
        for h in 0..2 {
            let base = h * 8;
            for j in 0..4 {
                let angle = 3.0f32 * inv[j];
                let (sin, cos) = angle.sin_cos();
                let a = original[base + j];
                let b = original[base + j + 4];
                assert!((x[base + j] - (a * cos - b * sin)).abs() < 1e-5);
                assert!((x[base + j + 4] - (b * cos + a * sin)).abs() < 1e-5);
            }
        }
        // Partial rotary leaves dims >= rotary_dim unchanged.
        let mut y = original.clone();
        partial_rope_inplace(&mut y, 5, 4, 8, &inv);
        for h in 0..2 {
            assert_eq!(y[h * 8 + 4], original[h * 8 + 4]);
            assert_eq!(y[h * 8 + 7], original[h * 8 + 7]);
        }
        // Position zero is identity.
        let mut z = original.clone();
        partial_rope_inplace(&mut z, 0, 8, 8, &inv);
        assert_eq!(z, original);
    }

    #[test]
    fn swiglu_oai_clamps_edges() {
        let gate = [10.0f32, -10.0, 0.0, 2.0];
        let up = [10.0f32, -10.0, 1.0, -2.0];
        let mut out = [0.0f32; 4];
        swiglu_oai(&gate, &up, &mut out);
        let expected = |g: f32, u: f32| {
            let g = g.min(7.0);
            let u = u.clamp(-7.0, 7.0);
            (u + 1.0) * g * sigmoid(1.702 * g)
        };
        for i in 0..4 {
            let e = expected(gate[i], up[i]);
            assert!((out[i] - e).abs() <= e.abs() * 1e-6 + 1e-6);
        }
        // gate > 7 clamps; up > 7 clamps; up < -7 clamps.
        assert!((out[0] - expected(7.0, 7.0)).abs() < 1e-4);
        assert!((out[1] - expected(-10.0, -7.0)).abs() < 1e-6);
    }

    #[test]
    fn route_moe_bias_selection_unbiased_weights_and_ties() {
        // Two experts tie on probability+bias; the lower id wins.
        let logits = [0.0f32, 0.0, -100.0, -100.0];
        let bias = [0.5f32, 0.5, 0.0, 0.0];
        let mut idx = [0usize; 2];
        let mut w = [0.0f32; 2];
        route_moe(&logits, &bias, 2, 2.0, &mut idx, &mut w).unwrap();
        assert_eq!(idx, [0, 1]);
        // Both unbiased probabilities are 0.5, normalized sum 1, scaled by 2.
        assert!((w[0] - 1.0).abs() < 1e-6 && (w[1] - 1.0).abs() < 1e-6);

        // Bias must change selection only, not the gathered probability.
        let logits = [2.0f32, 0.0, 0.0, 0.0];
        let bias = [0.0f32, 5.0, 0.0, 0.0];
        route_moe(&logits, &bias, 1, 2.0, &mut idx, &mut w).unwrap();
        assert_eq!(&idx[..1], &[1]);
        // Single selected expert: weight = prob/sum * scale = scale.
        assert!((w[0] - 2.0).abs() < 1e-6);

        // Zero-sum clamp: logits at -inf give sigmoid 0, sum clamped to 2^-14.
        let logits = [f32::NEG_INFINITY; 4];
        let bias = [0.0f32; 4];
        route_moe(&logits, &bias, 2, 2.0, &mut idx, &mut w).unwrap();
        assert_eq!(idx, [0, 1]);
        assert_eq!(w[0], 0.0);

        // Top-k weights are normalized unbiased sigmoid values times scale.
        let logits = [1.0f32, 2.0, -1.0, 0.5];
        let bias = [0.0f32; 4];
        route_moe(&logits, &bias, 2, 2.0, &mut idx, &mut w).unwrap();
        assert_eq!(idx, [1, 0]);
        let p1 = sigmoid(2.0);
        let p0 = sigmoid(1.0);
        let sum = p1 + p0;
        assert!((w[0] - p1 / sum * 2.0).abs() < 1e-6);
        assert!((w[1] - p0 / sum * 2.0).abs() < 1e-6);

        assert!(route_moe(&logits, &[0.0; 3], 2, 2.0, &mut idx, &mut w).is_err());
        assert!(route_moe(&logits, &bias, 0, 2.0, &mut idx, &mut w).is_err());
        assert!(route_moe(&logits, &bias, 5, 2.0, &mut [0; 5], &mut [0.0; 5]).is_err());
    }

    fn fill_idx_k(cfg: &MinimaxM3Config, positions: usize) -> (Vec<f32>, Vec<f32>) {
        // Deterministic query vector and per-token keys.
        let iq: Vec<f32> = (0..cfg.indexer_q_dim())
            .map(|i| ((i * 7 + 3) % 11) as f32 / 11.0 - 0.5)
            .collect();
        let mut idx_k = vec![0.0f32; positions * cfg.indexer_head_dim];
        for t in 0..positions {
            for d in 0..cfg.indexer_head_dim {
                idx_k[t * cfg.indexer_head_dim + d] = (((t * 13 + d * 3) % 17) as f32) / 17.0 - 0.5;
            }
        }
        (iq, idx_k)
    }

    #[test]
    fn select_blocks_dense_small_context_and_sparse_beyond_topk() {
        let mut cfg = synthetic_config();
        cfg.indexer_block_size = 4;
        cfg.indexer_top_k = 2;
        cfg.indexer_local_blocks = 1;
        // Fewer blocks than top_k: all existing blocks selected.
        let (iq, idx_k) = fill_idx_k(&cfg, 6);
        let mut out = vec![Vec::new(); cfg.indexer_heads];
        select_blocks(&iq, &idx_k, 5, &cfg, &mut out).unwrap();
        assert_eq!(out[0], vec![0, 1]);
        // 5 blocks (20 tokens), top-2 with the current block forced.
        let (iq, idx_k) = fill_idx_k(&cfg, 20);
        select_blocks(&iq, &idx_k, 19, &cfg, &mut out).unwrap();
        for blocks in &out {
            assert_eq!(blocks.len(), 2);
            assert!(blocks.contains(&4), "current block forced: {blocks:?}");
            assert!(blocks.windows(2).all(|w| w[0] < w[1]));
        }
        // Local block forced + highest scoring remaining block.
        let mut cfg0 = cfg.clone();
        cfg0.indexer_local_blocks = 0;
        select_blocks(&iq, &idx_k, 19, &cfg0, &mut out).unwrap();
        let iq_h0 = &iq[..cfg.indexer_head_dim];
        let mut scores = vec![f32::NEG_INFINITY; 5];
        for (b, score) in scores.iter_mut().enumerate() {
            for t in b * 4..(b * 4 + 4).min(20) {
                let key = &idx_k[t * cfg.indexer_head_dim..(t + 1) * cfg.indexer_head_dim];
                *score = (*score).max(dot(iq_h0, key));
            }
        }
        let mut order: Vec<usize> = (0..5).collect();
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(b.cmp(&a)));
        let mut expected = vec![order[0], order[1]];
        expected.sort_unstable();
        assert_eq!(out[0], expected);
    }

    #[test]
    fn select_blocks_tie_break_prefers_higher_block_index() {
        let mut cfg = synthetic_config();
        cfg.indexer_block_size = 2;
        cfg.indexer_top_k = 1;
        cfg.indexer_local_blocks = 0;
        cfg.indexer_heads = 1;
        cfg.indexer_head_dim = 2;
        cfg.n_head_kv = 1;
        let iq = [1.0f32, 0.0];
        // Three blocks of 2 tokens; every key scores 1.0 except block 0's
        // first token which is lower; blocks 1 and 2 tie at 1.0.
        let mut idx_k = vec![0.0f32; 6 * 2];
        for t in 0..6 {
            idx_k[t * 2] = if t == 0 { 0.0 } else { 1.0 };
        }
        let mut out = vec![Vec::new(); 1];
        select_blocks(&iq, &idx_k, 5, &cfg, &mut out).unwrap();
        assert_eq!(out[0], vec![2]);
        // Local priority forces the current block even when its score is low.
        cfg.indexer_local_blocks = 1;
        let mut idx_k_local = idx_k.clone();
        idx_k_local[4 * 2] = 0.0;
        idx_k_local[5 * 2] = 0.0;
        select_blocks(&iq, &idx_k_local, 5, &cfg, &mut out).unwrap();
        assert_eq!(out[0], vec![2]);
    }

    #[test]
    fn msa_attention_matches_dense_causal_gqa_for_short_context() {
        let cfg = synthetic_config();
        let capacity = 12;
        let mut state = MsaLayerState::new(&cfg, capacity).unwrap();
        let positions = 10usize;
        let hd = cfg.head_dim;
        let mut k_all = vec![0.0f32; positions * cfg.kv_dim()];
        let mut v_all = vec![0.0f32; positions * cfg.kv_dim()];
        for t in 0..positions {
            for h in 0..cfg.n_head_kv {
                for d in 0..hd {
                    let kv = (((t * 5 + h * 3 + d) % 13) as f32) * 0.05 - 0.3;
                    let vv = (((t * 7 + h * 2 + d * 3) % 17) as f32) * 0.04 - 0.3;
                    k_all[t * cfg.kv_dim() + h * hd + d] = kv;
                    v_all[t * cfg.kv_dim() + h * hd + d] = vv;
                }
                state.store_k(
                    t,
                    h,
                    &k_all[t * cfg.kv_dim() + h * hd..t * cfg.kv_dim() + (h + 1) * hd],
                    &cfg,
                );
                state.store_v(
                    t,
                    h,
                    &v_all[t * cfg.kv_dim() + h * hd..t * cfg.kv_dim() + (h + 1) * hd],
                    &cfg,
                );
            }
        }
        let q_pos = positions - 1;
        let q: Vec<f32> = (0..cfg.q_dim())
            .map(|i| (((i * 3 + 1) % 19) as f32) * 0.05 - 0.45)
            .collect();
        // All existing blocks selected -> dense causal attention.
        let blocks: Vec<Vec<usize>> =
            vec![(0..positions.div_ceil(cfg.indexer_block_size)).collect(); cfg.n_head_kv];
        let mut out = vec![0.0f32; cfg.q_dim()];
        msa_attention(&q, q_pos, &state, &blocks, &cfg, &mut out).unwrap();
        // Reference dense causal GQA using the same (f16-rounded) K/V cache.
        let group = cfg.n_head / cfg.n_head_kv;
        let scale = 1.0 / (hd as f32).sqrt();
        assert_eq!(group, 2);
        for m in 0..cfg.n_head {
            let hkv = m / group;
            let qh = &q[m * hd..(m + 1) * hd];
            let mut scores = Vec::new();
            for t in 0..=q_pos {
                let krow = state.k_at(t, hkv, &cfg);
                let s: f32 = qh
                    .iter()
                    .zip(krow.iter())
                    .map(|(a, b)| a * b.to_f32())
                    .sum();
                scores.push(s * scale);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (t, e) in exps.iter().enumerate() {
                    acc += (e / sum) * state.v_at(t, hkv, &cfg)[d].to_f32();
                }
                assert!(
                    (out[m * hd + d] - acc).abs() < 1e-6,
                    "mismatch at head {m} dim {d}: {} vs {acc}",
                    out[m * hd + d]
                );
            }
        }
        // GQA mapping: Q head 0 and head 1 share KV head 0; head 2/3 use 1.
        // Changing KV head 1 must not affect query head 0's output.
        let mut altered = state.clone();
        for t in 0..=q_pos {
            altered.store_k(t, 1, &vec![9.0f32; hd], &cfg);
            altered.store_v(t, 1, &vec![9.0f32; hd], &cfg);
        }
        let mut out2 = vec![0.0f32; cfg.q_dim()];
        msa_attention(&q, q_pos, &altered, &blocks, &cfg, &mut out2).unwrap();
        assert_eq!(&out[..hd], &out2[..hd]);
        assert_ne!(&out[2 * hd..3 * hd], &out2[2 * hd..3 * hd]);
    }

    #[test]
    fn f16_row_kernels_match_scalar_reference() {
        let value = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 300.0;
        for n in [3usize, 32, 64, 100, 128] {
            let (stride, rows) = (n + 5, 9);
            let table: Vec<f16> = (0..rows * stride)
                .map(|i| f16::from_f32(value(i)))
                .collect();
            let query: Vec<f32> = (0..n).map(|i| value(i * 3 + 1)).collect();
            let mut scores = Vec::new();
            score_keys(&query, &table, stride, rows, 0.5, &mut scores);
            let mut mixed = vec![0.25f32; n];
            mix_values(&scores, &table, stride, &mut mixed);
            assert_eq!(scores.len(), rows);
            for row in 0..rows {
                let want: f64 = (0..n)
                    .map(|i| f64::from(query[i]) * f64::from(table[row * stride + i].to_f32()))
                    .sum::<f64>()
                    * 0.5;
                assert!(
                    (f64::from(scores[row]) - want).abs() < 1e-4,
                    "n {n} row {row}"
                );
            }
            for i in 0..n {
                let want: f64 = 0.25
                    + (0..rows)
                        .map(|row| {
                            f64::from(scores[row]) * f64::from(table[row * stride + i].to_f32())
                        })
                        .sum::<f64>();
                assert!((f64::from(mixed[i]) - want).abs() < 1e-3, "n {n} value {i}");
            }
        }
    }

    #[test]
    fn batched_selection_and_attention_equal_single_positions() {
        let cfg = synthetic_config();
        let (tokens, start) = (6usize, 14usize);
        let end = start + tokens;
        let value = |i: usize| ((i * 6151 % 2003) as f32 - 1001.0) / 700.0;
        let mut state = MsaLayerState::new(&cfg, end).unwrap();
        for (i, slot) in state.k.iter_mut().enumerate() {
            *slot = f16::from_f32(value(i));
        }
        for (i, slot) in state.v.iter_mut().enumerate() {
            *slot = f16::from_f32(value(i + 17));
        }
        let idim = cfg.indexer_head_dim;
        let idx_k: Vec<f32> = (0..end * idim).map(|i| value(i + 5)).collect();
        let iq_row = cfg.indexer_heads * idim;
        let q_row = cfg.n_head * cfg.head_dim;
        let iq: Vec<f32> = (0..tokens * iq_row).map(|i| value(i + 11)).collect();
        let q: Vec<f32> = (0..tokens * q_row).map(|i| value(i + 23)).collect();
        assert!(
            end / cfg.indexer_block_size > cfg.indexer_top_k,
            "the fixture must reach sparse selection"
        );
        let mut blocks = vec![Vec::new(); tokens * cfg.indexer_heads];
        select_blocks(&iq, &idx_k, start, &cfg, &mut blocks).unwrap();
        let mut out = vec![0.0f32; tokens * q_row];
        msa_attention(&q, start, &state, &blocks, &cfg, &mut out).unwrap();
        for t in 0..tokens {
            let pos = start + t;
            let mut one = vec![Vec::new(); cfg.indexer_heads];
            select_blocks(
                &iq[t * iq_row..(t + 1) * iq_row],
                &idx_k[..(pos + 1) * idim],
                pos,
                &cfg,
                &mut one,
            )
            .unwrap();
            assert_eq!(
                one[..],
                blocks[t * cfg.indexer_heads..(t + 1) * cfg.indexer_heads]
            );
            let mut single = vec![0.0f32; q_row];
            msa_attention(
                &q[t * q_row..(t + 1) * q_row],
                pos,
                &state,
                &one,
                &cfg,
                &mut single,
            )
            .unwrap();
            assert_eq!(single[..], out[t * q_row..(t + 1) * q_row]);
        }
    }
}
