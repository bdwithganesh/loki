//! CPU forward pass for the Qwen4-35B-A3B (`qwen4exp`) architecture.

use std::sync::Arc;

use loki_gguf::{quant::dequantize_row, GgufFile};

use crate::config::KvCacheType;
use crate::forward::{mat_view, matvec_view};
use crate::keeps::{as_bytes, HostRows, InMemory, Marks};
use crate::prompt_images::PromptImages;
use crate::qwen4exp::config::{Qwen4ExpConfig, HC_STREAMS, PLE_LAYER};
use crate::qwen4exp::ngram::lookup_rows;
use crate::qwen4exp::ops::{
    conv3_step_channel, conv_dilated_step_channel, gated_delta_step, gdn_gated_norm,
    hc_inject_weights, hc_mix_mean, hc_write, indexer_attended_positions, indexer_block_scores,
    l2norm_inplace, moe_route, ple_stream_gate, rms_norm, rms_norm_groups_inplace, rope_inv_freq,
    rope_partial_inplace, select_indexer_blocks, sigmoid, silu, softmax_inplace, softplus,
};
use crate::qwen4exp::state::{GdnLayerState, PleLayerState, QsaLayerState, SlotState};
use crate::EngineError;

fn mv(
    gguf: &GgufFile,
    name: &str,
    row_start: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let view = mat_view(gguf, name)?;
    matvec_view(&view, row_start, x, out)
}

fn read_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>, EngineError> {
    let values = gguf.tensor_f32(name)?;
    if values.len() != expected {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

struct GdnWeights {
    /// Stored negative decay rate `-exp(A_log)` per grouped value head.
    ssm_a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    /// Depthwise convolution taps per grouped channel (4 taps, oldest first).
    conv_taps: Vec<f32>,
}

struct QsaWeights {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    index_q_norm: Vec<f32>,
    index_k_norm: Vec<f32>,
}

struct PleWeights {
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// Depthwise dilated convolution taps per channel (4 taps, oldest first).
    conv_taps: Vec<f32>,
}

struct RunnerWeights {
    gdn: Vec<Option<GdnWeights>>,
    qsa: Vec<Option<QsaWeights>>,
    attn_hc_norm: Vec<Vec<f32>>,
    ffn_hc_norm: Vec<Vec<f32>>,
    output_hc_norm: Vec<f32>,
    shexp_score: Vec<Vec<f32>>,
    ple: Option<PleWeights>,
}

impl RunnerWeights {
    fn load(gguf: &GgufFile, cfg: &Qwen4ExpConfig, perm: &[usize]) -> Result<Self, EngineError> {
        let hidden = cfg.n_embd;
        let width = cfg.hc_width();
        let mut attn_hc_norm = Vec::with_capacity(cfg.n_layer);
        let mut ffn_hc_norm = Vec::with_capacity(cfg.n_layer);
        let mut shexp_score = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            attn_hc_norm.push(read_vec(
                gguf,
                &format!("blk.{layer}.hc_attn_norm.weight"),
                width,
            )?);
            ffn_hc_norm.push(read_vec(
                gguf,
                &format!("blk.{layer}.hc_ffn_norm.weight"),
                width,
            )?);
            shexp_score.push(read_vec(
                gguf,
                &format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
                hidden,
            )?);
        }
        let output_hc_norm = read_vec(gguf, "output_hc_norm.weight", width)?;

        let mut gdn = Vec::with_capacity(cfg.n_layer);
        let mut qsa = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            if cfg.is_qsa(layer) {
                let p = format!("blk.{layer}.");
                qsa.push(Some(QsaWeights {
                    q_norm: read_vec(gguf, &format!("{p}attn_q_norm.weight"), cfg.head_dim)?,
                    k_norm: read_vec(gguf, &format!("{p}attn_k_norm.weight"), cfg.head_dim)?,
                    index_q_norm: read_vec(
                        gguf,
                        &format!("{p}indexer.q_norm.weight"),
                        cfg.indexer_head_dim,
                    )?,
                    index_k_norm: read_vec(
                        gguf,
                        &format!("{p}indexer.k_norm.weight"),
                        cfg.indexer_head_dim,
                    )?,
                }));
                gdn.push(None);
            } else {
                let p = format!("blk.{layer}.");
                let v_heads = cfg.gdn_v_heads;
                let hd = cfg.gdn_head_dim;
                let raw_a = read_vec(gguf, &format!("{p}ssm_a"), v_heads)?;
                let mut ssm_a = vec![0.0f32; v_heads];
                for (h, dst) in ssm_a.iter_mut().enumerate() {
                    let value = raw_a[perm[h]];
                    if !value.is_finite() || value >= 0.0 {
                        return Err(EngineError::UnsupportedFeature(format!(
                            "{p}ssm_a[{h}] = {value}; expected a strictly negative decay rate"
                        )));
                    }
                    *dst = value;
                }
                let raw_dt = read_vec(gguf, &format!("{p}ssm_dt.bias"), v_heads)?;
                let dt_bias = perm.iter().map(|&row| raw_dt[row]).collect();
                let norm = read_vec(gguf, &format!("{p}ssm_norm.weight"), hd)?;
                let channels = cfg.gdn_conv_channels();
                let raw_conv = read_vec(gguf, &format!("{p}ssm_conv1d.weight"), channels * 4)?;
                let key_dim = cfg.gdn_key_dim();
                let mut conv_taps = vec![0.0f32; channels * 4];
                for c in 0..channels {
                    let stored = if c < 2 * key_dim {
                        c
                    } else {
                        let r = c - 2 * key_dim;
                        2 * key_dim + perm[r / hd] * hd + r % hd
                    };
                    conv_taps[c * 4..c * 4 + 4]
                        .copy_from_slice(&raw_conv[stored * 4..stored * 4 + 4]);
                }
                gdn.push(Some(GdnWeights {
                    ssm_a,
                    dt_bias,
                    norm,
                    conv_taps,
                }));
                qsa.push(None);
            }
        }

        let ple = if cfg.ple_layers.contains(&PLE_LAYER) {
            let p = format!("blk.{PLE_LAYER}.");
            let norm_key = read_vec(gguf, &format!("{p}ple_norm_key.weight"), width)?;
            let norm_query = read_vec(gguf, &format!("{p}ple_norm_query.weight"), width)?;
            let norm_conv = read_vec(gguf, &format!("{p}ple_norm_conv.weight"), width)?;
            let bytes = gguf.tensor_bytes(&format!("{p}ple_conv1d.weight"))?;
            let expected = width * 4 * 2;
            if bytes.len() != expected {
                return Err(EngineError::Inference(format!(
                    "tensor '{p}ple_conv1d.weight' has {} bytes, expected {expected}",
                    bytes.len()
                )));
            }
            let mut conv_taps = vec![0.0f32; width * 4];
            for c in 0..width {
                for j in 0..4 {
                    let off = (c * 4 + j) * 2;
                    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    conv_taps[c * 4 + j] = bf16_to_f32(bits);
                }
            }
            Some(PleWeights {
                norm_key,
                norm_query,
                norm_conv,
                conv_taps,
            })
        } else {
            None
        };

        Ok(Self {
            gdn,
            qsa,
            attn_hc_norm,
            ffn_hc_norm,
            output_hc_norm,
            shexp_score,
            ple,
        })
    }
}

/// Hyper-connection read.
///
/// Normalizes the 4-stream stack per stream, produces the stream mixing
/// sigmoid weights through the low-rank down/up path, averages the gated
/// streams into `out_mixed`, and (when requested) computes the per-stream
/// injection weights from the final four rows of the down/inject tensor.
#[allow(clippy::too_many_arguments)]
fn hc_read(
    gguf: &GgufFile,
    cfg: &Qwen4ExpConfig,
    down_tensor: &str,
    up_tensor: &str,
    inject_row_start: Option<usize>,
    norm: &[f32],
    stack: &[f32],
    out_mixed: &mut [f32],
    out_inject: Option<&mut [f32; HC_STREAMS]>,
) -> Result<(), EngineError> {
    let hidden = cfg.n_embd;
    let streams = cfg.hc_count;
    let width = cfg.hc_width();
    let lowrank = cfg.hc_lowrank;
    debug_assert_eq!(streams, HC_STREAMS);
    let mut xnorm = stack.to_vec();
    rms_norm_groups_inplace(&mut xnorm, norm, hidden, cfg.rms_eps);

    let mut low = vec![0.0f32; lowrank];
    mv(gguf, down_tensor, 0, &xnorm, &mut low)?;
    let inv_streams = 1.0 / streams as f32;
    for v in low.iter_mut() {
        *v = silu(*v * inv_streams);
    }
    let mut mix = vec![0.0f32; width];
    mv(gguf, up_tensor, 0, &low, &mut mix)?;
    for v in mix.iter_mut() {
        *v = sigmoid(*v);
    }
    hc_mix_mean(&xnorm, &mix, streams, hidden, out_mixed);

    if let Some(inject) = out_inject {
        let row = inject_row_start.ok_or_else(|| {
            EngineError::Inference("qwen4exp: injection rows requested without a row start".into())
        })?;
        let mut raw = [0.0f32; HC_STREAMS];
        mv(gguf, down_tensor, row, &xnorm, &mut raw)?;
        hc_inject_weights(&raw, inject);
    }
    Ok(())
}

/// Gated delta-rule linear attention for one token.
fn gdn_layer(
    gguf: &GgufFile,
    cfg: &Qwen4ExpConfig,
    weights: &GdnWeights,
    perm: &[usize],
    layer: usize,
    mixed: &[f32],
    state: &mut GdnLayerState,
) -> Result<Vec<f32>, EngineError> {
    let p = format!("blk.{layer}.");
    let hidden = cfg.n_embd;
    let kdim = cfg.gdn_key_dim();
    let vdim = cfg.gdn_value_dim();
    let k_heads = cfg.gdn_k_heads;
    let v_heads = cfg.gdn_v_heads;
    let hd = cfg.gdn_head_dim;
    let channels = cfg.gdn_conv_channels();
    debug_assert_eq!(channels, 2 * kdim + vdim);

    let mut qkv_raw = vec![0.0f32; channels + vdim];
    mv(
        gguf,
        &format!("{p}attn_qkv_gate.weight"),
        0,
        mixed,
        &mut qkv_raw,
    )?;
    let mut beta_alpha_raw = vec![0.0f32; 2 * v_heads];
    mv(
        gguf,
        &format!("{p}ssm_beta_alpha.weight"),
        0,
        mixed,
        &mut beta_alpha_raw,
    )?;

    // Causal depthwise convolution over q|k|v channels (grouped order),
    // followed by SiLU.
    let mut conv = vec![0.0f32; channels];
    let value_start = 2 * kdim;
    for c in 0..channels {
        let raw_row = if c < value_start {
            c
        } else {
            let r = c - value_start;
            value_start + perm[r / hd] * hd + r % hd
        };
        let x = qkv_raw[raw_row];
        let taps = &weights.conv_taps[c * 4..c * 4 + 4];
        let hist = &mut state.conv[c * 3..c * 3 + 3];
        conv[c] = silu(conv3_step_channel(hist, taps, x));
    }

    let mut q = conv[..kdim].to_vec();
    let mut k = conv[kdim..2 * kdim].to_vec();
    let v = &conv[2 * kdim..2 * kdim + vdim];
    for h in 0..k_heads {
        l2norm_inplace(&mut q[h * hd..(h + 1) * hd], 1e-6);
    }
    let q_scale = 1.0 / (hd as f32).sqrt();
    for value in q.iter_mut() {
        *value *= q_scale;
    }
    for h in 0..k_heads {
        l2norm_inplace(&mut k[h * hd..(h + 1) * hd], 1e-6);
    }

    let mut g = vec![0.0f32; v_heads];
    let mut beta = vec![0.0f32; v_heads];
    for h in 0..v_heads {
        let a = beta_alpha_raw[v_heads + perm[h]];
        let b = beta_alpha_raw[perm[h]];
        g[h] = weights.ssm_a[h] * softplus(a + weights.dt_bias[h]);
        beta[h] = sigmoid(b);
    }

    let mut core = vec![0.0f32; vdim];
    gated_delta_step(
        &q,
        &k,
        v,
        &g,
        &beta,
        &mut state.ssm,
        &mut core,
        k_heads,
        v_heads,
        hd,
    );

    let mut z = vec![0.0f32; vdim];
    for h in 0..v_heads {
        let src = value_start + vdim + perm[h] * hd;
        z[h * hd..(h + 1) * hd].copy_from_slice(&qkv_raw[src..src + hd]);
    }
    let mut normed = vec![0.0f32; vdim];
    gdn_gated_norm(
        &core,
        &z,
        &weights.norm,
        cfg.rms_eps,
        &mut normed,
        v_heads,
        hd,
    );

    // The output projection consumes the value heads in the stored tiled
    // column order: stored tiled head t reads grouped head
    // `(t % k_heads) * per_key + t / k_heads`.
    let per_key = v_heads / k_heads;
    let mut x_tiled = vec![0.0f32; vdim];
    for t in 0..v_heads {
        let grouped = (t % k_heads) * per_key + t / k_heads;
        x_tiled[t * hd..(t + 1) * hd].copy_from_slice(&normed[grouped * hd..(grouped + 1) * hd]);
    }
    let mut y = vec![0.0f32; hidden];
    mv(gguf, &format!("{p}ssm_out.weight"), 0, &x_tiled, &mut y)?;
    Ok(y)
}

/// Sparse (indexed) attention for one token.
#[allow(clippy::too_many_arguments)]
fn qsa_layer(
    gguf: &GgufFile,
    cfg: &Qwen4ExpConfig,
    weights: &QsaWeights,
    inv_freq: &[f32],
    layer: usize,
    mixed: &[f32],
    images: &PromptImages,
    pos: usize,
    state: &mut QsaLayerState,
) -> Result<Vec<f32>, EngineError> {
    let p = format!("blk.{layer}.");
    let rope = images.rope_position(pos);
    let hidden = cfg.n_embd;
    let hd = cfg.head_dim;
    let n_head = cfg.n_head;
    let n_head_kv = cfg.n_head_kv;
    let qdim = cfg.q_dim();
    let kvdim = cfg.kv_dim();
    let iheads = cfg.indexer_heads;
    let idim = cfg.indexer_head_dim;
    let iqdim = cfg.indexer_q_dim();

    let mut q_gate_raw = vec![0.0f32; 2 * qdim];
    mv(
        gguf,
        &format!("{p}attn_q.weight"),
        0,
        mixed,
        &mut q_gate_raw,
    )?;
    let mut k_raw = vec![0.0f32; kvdim];
    mv(gguf, &format!("{p}attn_k.weight"), 0, mixed, &mut k_raw)?;
    let mut v_raw = vec![0.0f32; kvdim];
    mv(gguf, &format!("{p}attn_v.weight"), 0, mixed, &mut v_raw)?;
    let mut iq_raw = vec![0.0f32; iqdim];
    mv(
        gguf,
        &format!("{p}indexer.q_proj.weight"),
        0,
        mixed,
        &mut iq_raw,
    )?;
    let mut ik_raw = vec![0.0f32; idim];
    mv(
        gguf,
        &format!("{p}indexer.k_proj.weight"),
        0,
        mixed,
        &mut ik_raw,
    )?;

    // Query and gate rows are interleaved per head in the projection weight:
    // each head owns `[query(head_dim) | gate(head_dim)]`.
    let mut q = vec![0.0f32; qdim];
    let mut gate = vec![0.0f32; qdim];
    for h in 0..n_head {
        let src = h * 2 * hd;
        let dst = &mut q[h * hd..(h + 1) * hd];
        rms_norm(
            &q_gate_raw[src..src + hd],
            &weights.q_norm,
            cfg.rms_eps,
            dst,
        );
        rope_partial_inplace(dst, rope, inv_freq);
        for d in 0..hd {
            gate[h * hd + d] = sigmoid(q_gate_raw[src + hd + d]);
        }
    }

    let mut k = vec![0.0f32; kvdim];
    for h in 0..n_head_kv {
        let dst = &mut k[h * hd..(h + 1) * hd];
        rms_norm(
            &k_raw[h * hd..(h + 1) * hd],
            &weights.k_norm,
            cfg.rms_eps,
            dst,
        );
        rope_partial_inplace(dst, rope, inv_freq);
    }
    // Keys and values are appended before attention so the current token is
    // visible in its own block.
    state.k.extend_from_slice(&k);
    state.v.extend_from_slice(&v_raw);

    // Indexer queries: per-head norm then partial rotary embedding.
    let mut iq = vec![0.0f32; iqdim];
    for h in 0..iheads {
        let src = &iq_raw[h * idim..(h + 1) * idim];
        let dst = &mut iq[h * idim..(h + 1) * idim];
        rms_norm(src, &weights.index_q_norm, cfg.rms_eps, dst);
        rope_partial_inplace(dst, rope, inv_freq);
    }

    // Pool the raw indexer key over complete compression blocks: mean, then
    // key norm, then rotary embedding at the block's first position.
    for d in 0..idim {
        state.tail_sum[d] += ik_raw[d];
    }
    state.tail_count += 1;
    let ratio = cfg.indexer_compress_ratio;
    if state.tail_count as usize == ratio {
        let mean: Vec<f32> = state
            .tail_sum
            .iter()
            .map(|&v| v * (1.0 / ratio as f32))
            .collect();
        let mut pooled = vec![0.0f32; idim];
        rms_norm(&mean, &weights.index_k_norm, cfg.rms_eps, &mut pooled);
        let block_start = images.rope_position(pos + 1 - ratio);
        rope_partial_inplace(&mut pooled, block_start, inv_freq);
        state.pooled.extend_from_slice(&pooled);
        state.tail_sum.fill(0.0);
        state.tail_count = 0;
    }

    let complete_blocks = state.pooled.len() / idim;
    let scores = indexer_block_scores(&iq, &state.pooled, iheads, idim);
    let budget_blocks = cfg.indexer_budget / ratio;
    let attended: Vec<usize> = if complete_blocks <= budget_blocks {
        (0..=pos).collect()
    } else {
        let selected = select_indexer_blocks(&scores, budget_blocks);
        indexer_attended_positions(complete_blocks, state.tail_count as usize, ratio, &selected)
    };

    let mut attn_out = vec![0.0f32; qdim];
    let scale = 1.0 / (hd as f32).sqrt();
    let group = n_head / n_head_kv;
    let mut scores_buf = vec![0.0f32; attended.len()];
    for h in 0..n_head {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        for (j, &pos_j) in attended.iter().enumerate() {
            let base = pos_j * kvdim + kvh * hd;
            let kvec = &state.k[base..base + hd];
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += qh[d] * kvec[d];
            }
            scores_buf[j] = dot * scale;
        }
        softmax_inplace(&mut scores_buf);
        let out_h = &mut attn_out[h * hd..(h + 1) * hd];
        out_h.fill(0.0);
        for (j, &pos_j) in attended.iter().enumerate() {
            let w = scores_buf[j];
            let base = pos_j * kvdim + kvh * hd;
            let vvec = &state.v[base..base + hd];
            for d in 0..hd {
                out_h[d] += w * vvec[d];
            }
        }
    }
    for (value, g) in attn_out.iter_mut().zip(gate.iter()) {
        *value *= *g;
    }
    let mut y = vec![0.0f32; hidden];
    mv(
        gguf,
        &format!("{p}attn_output.weight"),
        0,
        &attn_out,
        &mut y,
    )?;
    Ok(y)
}

/// Sparse mixture-of-experts feed-forward block for one token.
fn moe_layer(
    gguf: &GgufFile,
    cfg: &Qwen4ExpConfig,
    shexp_score: &[f32],
    layer: usize,
    x: &[f32],
) -> Result<Vec<f32>, EngineError> {
    let p = format!("blk.{layer}.");
    let hidden = cfg.n_embd;
    let ff = cfg.n_ff_expert;
    let ff_shared = cfg.n_ff_shared;

    let mut logits = vec![0.0f32; cfg.n_expert];
    mv(gguf, &format!("{p}ffn_gate_inp.weight"), 0, x, &mut logits)?;
    let (top_idx, top_w) = moe_route(&mut logits, cfg.n_expert_used);

    // Shared expert, gated by a sigmoid of its score vector.
    let mut sh_gate = vec![0.0f32; ff_shared];
    mv(
        gguf,
        &format!("{p}ffn_gate_shexp.weight"),
        0,
        x,
        &mut sh_gate,
    )?;
    let mut sh_up = vec![0.0f32; ff_shared];
    mv(gguf, &format!("{p}ffn_up_shexp.weight"), 0, x, &mut sh_up)?;
    let mut sh_h = vec![0.0f32; ff_shared];
    for i in 0..ff_shared {
        sh_h[i] = silu(sh_gate[i]) * sh_up[i];
    }
    let mut y = vec![0.0f32; hidden];
    mv(gguf, &format!("{p}ffn_down_shexp.weight"), 0, &sh_h, &mut y)?;
    let mut score_dot = 0.0f32;
    for i in 0..hidden {
        score_dot += x[i] * shexp_score[i];
    }
    let shared_scale = sigmoid(score_dot);
    for v in y.iter_mut() {
        *v *= shared_scale;
    }

    // Routed experts in routing-rank order, then the shared expert output is
    // added on top.
    let mut gate = vec![0.0f32; ff];
    let mut up = vec![0.0f32; ff];
    let mut h = vec![0.0f32; ff];
    let mut down = vec![0.0f32; hidden];
    for (rank, &expert) in top_idx.iter().enumerate() {
        mv(
            gguf,
            &format!("{p}ffn_gate_exps.weight"),
            expert * ff,
            x,
            &mut gate,
        )?;
        mv(
            gguf,
            &format!("{p}ffn_up_exps.weight"),
            expert * ff,
            x,
            &mut up,
        )?;
        for i in 0..ff {
            h[i] = silu(gate[i]) * up[i];
        }
        mv(
            gguf,
            &format!("{p}ffn_down_exps.weight"),
            expert * hidden,
            &h,
            &mut down,
        )?;
        let w = top_w[rank];
        for i in 0..hidden {
            y[i] += w * down[i];
        }
    }
    Ok(y)
}

/// Per-layer n-gram embedding lookup and injection into the 4-stream stack.
fn ple_inject(
    gguf: &GgufFile,
    cfg: &Qwen4ExpConfig,
    weights: &PleWeights,
    token: u32,
    stack: &mut [f32],
    ngram_previous: &mut [i32],
    state: &mut PleLayerState,
) -> Result<(), EngineError> {
    let width = cfg.hc_width();
    let hidden = cfg.n_embd;
    let heads = cfg.ngram_heads();
    let mut rows = vec![0u64; heads];
    cfg.ngram
        .row_ids(
            ngram_previous,
            token,
            cfg.ple_eos_token_id as i32,
            cfg.n_vocab as u32,
            &mut rows,
        )
        .map_err(|e| EngineError::Inference(format!("qwen4exp n-gram hash: {e}")))?;
    let mut emb = vec![0.0f32; hidden];
    lookup_rows(gguf, "per_layer_token_embd.weight", &rows, &mut emb)
        .map_err(|e| EngineError::Inference(format!("qwen4exp n-gram table: {e}")))?;

    let mut key = vec![0.0f32; width];
    mv(
        gguf,
        &format!("blk.{PLE_LAYER}.ple_key.weight"),
        0,
        &emb,
        &mut key,
    )?;
    let mut value = vec![0.0f32; hidden];
    mv(
        gguf,
        &format!("blk.{PLE_LAYER}.ple_value.weight"),
        0,
        &emb,
        &mut value,
    )?;

    let mut key_normed = key;
    rms_norm_groups_inplace(&mut key_normed, &weights.norm_key, hidden, cfg.rms_eps);
    let mut query_normed = stack.to_vec();
    rms_norm_groups_inplace(&mut query_normed, &weights.norm_query, hidden, cfg.rms_eps);

    let inv_sqrt = 1.0 / (hidden as f32).sqrt();
    let mut stream_gate = [0.0f32; HC_STREAMS];
    for (s, gate) in stream_gate.iter_mut().enumerate() {
        let mut dot = 0.0f32;
        for d in 0..hidden {
            dot += key_normed[s * hidden + d] * query_normed[s * hidden + d];
        }
        *gate = ple_stream_gate(dot * inv_sqrt);
    }
    let mut gated = vec![0.0f32; width];
    for s in 0..HC_STREAMS {
        let g = stream_gate[s];
        for d in 0..hidden {
            gated[s * hidden + d] = g * value[d];
        }
    }
    let mut gated_normed = gated.clone();
    rms_norm_groups_inplace(&mut gated_normed, &weights.norm_conv, hidden, cfg.rms_eps);

    let stride = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
    let dilation = cfg.ple_ngram_size;
    let mut conv_out = vec![0.0f32; width];
    for c in 0..width {
        let hist = &mut state.conv_history[c * stride..(c + 1) * stride];
        let taps = &weights.conv_taps[c * 4..c * 4 + 4];
        let y = conv_dilated_step_channel(hist, taps, gated_normed[c], dilation);
        conv_out[c] = silu(y);
    }
    for i in 0..width {
        stack[i] += gated[i] + conv_out[i];
    }
    Ok(())
}

/// CPU runner for one sequence slot of the Qwen4-35B-A3B model.
pub struct Qwen4ExpRunner {
    gguf: Arc<GgufFile>,
    cfg: Qwen4ExpConfig,
    capacity: usize,
    pos: usize,
    tokens: Vec<u32>,
    state: SlotState,
    logits: Vec<f32>,
    weights: RunnerWeights,
    perm: Vec<usize>,
    rope_inv_freq: Vec<f32>,
    images: PromptImages,
}

impl InMemory for Qwen4ExpRunner {
    fn rows(&mut self) -> Vec<HostRows<'_>> {
        let cfg = &self.cfg;
        let layers = self.state.qsa.iter_mut().flatten().flat_map(|layer| {
            let layer = &mut **layer;
            let group = cfg.indexer_compress_ratio.max(1);
            [
                HostRows::Growing(&mut layer.k, cfg.kv_dim(), 1),
                HostRows::Growing(&mut layer.v, cfg.kv_dim(), 1),
                HostRows::Growing(&mut layer.pooled, cfg.indexer_head_dim, group),
            ]
        });
        layers.collect()
    }

    fn state(&mut self, _pos: usize, _marks: Marks) -> Option<Vec<&mut [u8]>> {
        let state = &mut self.state;
        let gdn = state.gdn.iter_mut().flatten();
        let mut parts: Vec<_> = gdn
            .flat_map(|layer| {
                let layer = &mut **layer;
                [as_bytes(&mut layer.conv), as_bytes(&mut layer.ssm)]
            })
            .collect();
        let tails = state.qsa.iter_mut().flatten();
        parts.extend(tails.map(|layer| as_bytes(&mut layer.tail_sum)));
        let ple = state.ple.iter_mut();
        parts.extend(ple.map(|ple| as_bytes(&mut ple.conv_history)));
        parts.push(as_bytes(&mut state.ngram_previous));
        Some(parts)
    }

    fn at(&self) -> usize {
        self.pos
    }

    fn go_on(&mut self, tokens: &[u32], _marks: Marks) {
        let ratio = self.cfg.indexer_compress_ratio.max(1);
        for layer in self.state.qsa.iter_mut().flatten() {
            layer.tail_count = (tokens.len() % ratio) as u8;
        }
        self.pos = tokens.len();
        self.tokens = tokens.to_vec();
        self.images = PromptImages::default();
    }

    fn winds_back(&self, _pos: usize) -> bool {
        false
    }
}

impl Qwen4ExpRunner {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: Qwen4ExpConfig,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "qwen4exp context capacity must be positive".into(),
            ));
        }
        let k_heads = cfg.gdn_k_heads;
        let v_heads = cfg.gdn_v_heads;
        let per_key = v_heads / k_heads;
        let perm: Vec<usize> = (0..v_heads)
            .map(|h| (h % per_key) * k_heads + h / per_key)
            .collect();
        let weights = RunnerWeights::load(&gguf, &cfg, &perm)?;
        let inv_freq = rope_inv_freq(cfg.rope_theta, cfg.rope_dim);
        let logits = vec![0.0f32; cfg.n_vocab];
        let state = SlotState::new(&cfg);
        Ok(Self {
            gguf,
            cfg,
            capacity,
            pos: 0,
            tokens: Vec::new(),
            state,
            logits,
            weights,
            perm,
            rope_inv_freq: inv_freq,
            images: PromptImages::default(),
        })
    }

    pub fn reset(&mut self) {
        self.state.reset(&self.cfg);
        self.pos = 0;
        self.tokens.clear();
        self.images = PromptImages::default();
    }

    /// Rewind to a previous position by replaying the retained token prefix.
    ///
    /// Returns an error when `pos` exceeds the current position or when a
    /// replay step fails; on a replay failure the runner is left reset at
    /// position 0 so callers never observe partially rewound state.
    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Inference(format!(
                "qwen4exp rewind position {pos} exceeds current position {}",
                self.pos
            )));
        }
        if pos == self.pos {
            return Ok(());
        }
        if pos == 0 {
            self.reset();
            return Ok(());
        }
        let prefix: Vec<u32> = self
            .tokens
            .get(..pos)
            .ok_or_else(|| {
                EngineError::Inference(format!(
                    "qwen4exp rewind prefix of {pos} tokens is unavailable"
                ))
            })?
            .to_vec();
        let mut images = std::mem::take(&mut self.images);
        images.truncate(pos);
        self.reset();
        self.images = images;
        for (i, &token) in prefix.iter().enumerate() {
            if let Err(error) = self.forward_inner(token, i, false) {
                self.reset();
                return Err(error);
            }
        }
        Ok(())
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Allow `capacity` positions. Their memory is taken as they fill up.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity >= self.position() {
            let more = self
                .state_bytes_at(capacity)
                .saturating_sub(self.state_bytes_at(self.position()));
            crate::context::require_host_memory(more as u64)?;
            self.capacity = capacity;
        }
        Ok(())
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }

    /// Legacy snapshot trait label. Snapshots are unsupported for `qwen4exp`;
    /// the actual KV cache is stored and reported as `f32` (see
    /// [`Self::kv_type_label`]).
    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F16
    }

    /// Actual KV-cache element type reported to callers and `/props`.
    pub fn kv_type_label(&self) -> &'static str {
        "f32"
    }

    pub fn kv_bytes(&self) -> usize {
        self.state.byte_size(&self.cfg, self.capacity)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        self.state.byte_size(&self.cfg, capacity)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "qwen4exp position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        self.forward_inner(token, pos, true)?;
        Ok(&self.logits)
    }

    /// Start a prompt whose image tokens take `embeds` for their embeddings and
    /// `positions` for the rotary embedding of all its tokens.
    pub fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
        embeds: &[(usize, &[f32])],
        positions: &[[u32; 3]],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != 0 || self.pos != 0 {
            return Err(EngineError::Inference(
                "qwen4exp images need a prompt that starts at position 0".into(),
            ));
        }
        self.images = PromptImages::new(embeds, positions, self.cfg.n_embd)?;
        self.prefill_batch(tokens, start_pos, need_last_logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "qwen4exp position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(EngineError::Inference(
                    "qwen4exp prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("qwen4exp position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        for (i, &token) in tokens.iter().enumerate() {
            let want = need_last_logits && i + 1 == tokens.len();
            self.forward_inner(token, start_pos + i, want)?;
        }
        Ok(if need_last_logits {
            Some(self.logits.clone())
        } else {
            None
        })
    }

    /// Greedy-verification batch: feed `tokens` at `start_pos..` and return
    /// the target logits for every token position as a row-major
    /// `[tokens.len(), n_vocab]` buffer. Validation happens before any KV
    /// mutation; the runner is left at `start_pos + tokens.len()` and the
    /// caller rewinds to the accepted prefix.
    pub fn verify_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "qwen4exp position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("qwen4exp position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        for &token in tokens {
            if token as usize >= self.cfg.n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let n_vocab = self.cfg.n_vocab;
        let out_len = tokens
            .len()
            .checked_mul(n_vocab)
            .ok_or_else(|| EngineError::Inference("qwen4exp verify size overflow".into()))?;
        let mut rows = vec![0.0f32; out_len];
        for (i, &token) in tokens.iter().enumerate() {
            self.forward_inner(token, start_pos + i, true)?;
            rows[i * n_vocab..(i + 1) * n_vocab].copy_from_slice(&self.logits);
        }
        Ok(rows)
    }

    fn forward_inner(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        if token as usize >= self.cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "qwen4exp position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        let gguf = Arc::clone(&self.gguf);
        let cfg = &self.cfg;
        let weights = &self.weights;
        let perm = &self.perm;
        let inv_freq = &self.rope_inv_freq;
        let images = &self.images;
        let state = &mut self.state;
        let hidden = cfg.n_embd;
        let width = cfg.hc_width();

        let mut emb = vec![0.0f32; hidden];
        if let Some(row) = images.row(pos) {
            emb.copy_from_slice(row);
        } else {
            let view = mat_view(&gguf, "token_embd.weight")?;
            let start = (token as usize)
                .checked_mul(view.row_bytes)
                .ok_or_else(|| EngineError::Inference("embedding row offset overflow".into()))?;
            let row = view
                .bytes
                .get(start..start + view.row_bytes)
                .ok_or_else(|| EngineError::Inference("embedding row out of range".into()))?;
            dequantize_row(view.ty, row, &mut emb)?;
        }
        let mut stack = vec![0.0f32; width];
        for s in 0..cfg.hc_count {
            stack[s * hidden..(s + 1) * hidden].copy_from_slice(&emb);
        }
        let mut mixed = vec![0.0f32; hidden];
        let mut mixed2 = vec![0.0f32; hidden];
        let mut inject = [0.0f32; HC_STREAMS];
        let mut inject2 = [0.0f32; HC_STREAMS];

        for layer in 0..cfg.n_layer {
            if layer == PLE_LAYER && cfg.ple_layers.contains(&PLE_LAYER) {
                if let Some(ple_w) = weights.ple.as_ref() {
                    let SlotState {
                        ngram_previous,
                        ple,
                        ..
                    } = state;
                    if let Some(ple_state) = ple.as_mut() {
                        ple_inject(
                            &gguf,
                            cfg,
                            ple_w,
                            token,
                            &mut stack,
                            ngram_previous,
                            ple_state,
                        )?;
                    }
                }
            }

            let attn_down = format!("blk.{layer}.hc_attn_down_inject.weight");
            let attn_up = format!("blk.{layer}.hc_attn_up.weight");
            hc_read(
                &gguf,
                cfg,
                &attn_down,
                &attn_up,
                Some(cfg.hc_lowrank),
                &weights.attn_hc_norm[layer],
                &stack,
                &mut mixed,
                Some(&mut inject),
            )?;

            let y = if cfg.is_qsa(layer) {
                let w = weights.qsa[layer]
                    .as_ref()
                    .ok_or_else(|| EngineError::Inference("missing qsa layer weights".into()))?;
                let st = state.qsa[layer]
                    .as_mut()
                    .ok_or_else(|| EngineError::Inference("missing qsa layer state".into()))?;
                qsa_layer(&gguf, cfg, w, inv_freq, layer, &mixed, images, pos, st)?
            } else {
                let w = weights.gdn[layer]
                    .as_ref()
                    .ok_or_else(|| EngineError::Inference("missing gdn layer weights".into()))?;
                let st = state.gdn[layer]
                    .as_mut()
                    .ok_or_else(|| EngineError::Inference("missing gdn layer state".into()))?;
                gdn_layer(&gguf, cfg, w, perm, layer, &mixed, st)?
            };
            hc_write(&mut stack, &y, &inject, cfg.hc_count, hidden);

            let ffn_down = format!("blk.{layer}.hc_ffn_down_inject.weight");
            let ffn_up = format!("blk.{layer}.hc_ffn_up.weight");
            hc_read(
                &gguf,
                cfg,
                &ffn_down,
                &ffn_up,
                Some(cfg.hc_lowrank),
                &weights.ffn_hc_norm[layer],
                &stack,
                &mut mixed2,
                Some(&mut inject2),
            )?;
            let y2 = moe_layer(&gguf, cfg, &weights.shexp_score[layer], layer, &mixed2)?;
            hc_write(&mut stack, &y2, &inject2, cfg.hc_count, hidden);
        }

        let mut head_in = vec![0.0f32; hidden];
        hc_read(
            &gguf,
            cfg,
            "output_hc_down.weight",
            "output_hc_up.weight",
            None,
            &weights.output_hc_norm,
            &stack,
            &mut head_in,
            None,
        )?;
        if need_logits {
            let view = mat_view(&gguf, "output.weight")?;
            matvec_view(&view, 0, &head_in, &mut self.logits)?;
        }
        self.pos = pos + 1;
        self.tokens.push(token);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::synthetic_config;

    #[test]
    fn value_head_permutations_roundtrip() {
        let cfg = synthetic_config();
        let k_heads = cfg.gdn_k_heads;
        let v_heads = cfg.gdn_v_heads;
        let per_key = v_heads / k_heads;
        let perm: Vec<usize> = (0..v_heads)
            .map(|h| (h % per_key) * k_heads + h / per_key)
            .collect();
        let inv: Vec<usize> = (0..v_heads)
            .map(|t| (t % k_heads) * per_key + t / k_heads)
            .collect();
        for h in 0..v_heads {
            assert_eq!(inv[perm[h]], h);
            assert_eq!(perm[inv[h]], h);
        }
        // Stored tiled block order: first every even grouped head, then every
        // odd grouped head (two value heads per key head).
        assert_eq!(
            perm,
            vec![
                0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23, 8, 24, 9, 25, 10, 26, 11,
                27, 12, 28, 13, 29, 14, 30, 15, 31
            ]
        );
    }
}
