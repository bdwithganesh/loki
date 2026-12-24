//! CPU forward pass for the GLM-5.3-Flash (`glm5-next`) architecture.
//!
//! Phase 1 executes the text decoder sequentially on the CPU: mHC residual
//! hyper-connections, KDA recurrent layers, NoPE MLA + DSA indexer layers,
//! dense leading MLPs and routed/shared MoE blocks. The nextn/MTP block
//! (block 45) is validated with the rest of the checkpoint but not executed.

use std::sync::Arc;

use loki_gguf::{quant::dequantize_row, GgufFile};

use crate::config::KvCacheType;
use crate::forward::{mat_view, matvec_view, MatView};
use crate::glm5_next::config::Glm5NextConfig;
use crate::glm5_next::ops::{
    attended_positions, hc_collapse, hc_combine, hc_plan, indexer_compress, indexer_scores,
    kda_decay, kda_gated_norm, kda_normalize_qk, kda_step, layer_norm, mla_attention, moe_route,
    rms_norm_unweighted, select_groups, swiglu_clamped, HcPlan, HC_PROJ, HC_STREAMS,
};
use crate::glm5_next::state::{KdaLayerState, MlaLayerState, SlotState};
use crate::keeps::{HostRows, InMemory, Marks};
use crate::math_ops::{conv3_step_channel, rms_norm, sigmoid, silu};
use crate::prompt_images::PromptImages;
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

fn mv0(gguf: &GgufFile, name: &str, x: &[f32], out: &mut [f32]) -> Result<(), EngineError> {
    mv(gguf, name, 0, x, out)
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

fn read_array<const N: usize>(gguf: &GgufFile, name: &str) -> Result<[f32; N], EngineError> {
    let values = read_vec(gguf, name, N)?;
    let mut out = [0.0f32; N];
    out.copy_from_slice(&values);
    Ok(out)
}

struct KdaWeights {
    /// Stored negative decay rate `-exp(A_log)` per head.
    ssm_a_neg: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    /// Depthwise convolution taps for the concatenated `q|k|v` channels,
    /// channel-major with `[channel * 4 + tap]` (oldest tap first).
    conv: Vec<f32>,
}

struct MlaWeights {
    q_a_norm: Vec<f32>,
    kv_a_norm: Vec<f32>,
    idx_k_norm_w: Vec<f32>,
    idx_k_norm_b: Vec<f32>,
    /// Compressor positional bias `[kpool, index_dim]` (row-major by pool
    /// position).
    idx_ape: Vec<f32>,
}

struct HcWeights {
    attn_base: [f32; HC_PROJ],
    attn_scale: [f32; 3],
    ffn_base: [f32; HC_PROJ],
    ffn_scale: [f32; 3],
}

struct RunnerWeights {
    kda: Vec<Option<KdaWeights>>,
    mla: Vec<Option<MlaWeights>>,
    attn_norm: Vec<Vec<f32>>,
    ffn_norm: Vec<Vec<f32>>,
    hc: Vec<HcWeights>,
    router_bias: Vec<Option<Vec<f32>>>,
    output_norm: Vec<f32>,
}

impl RunnerWeights {
    fn load(gguf: &GgufFile, cfg: &Glm5NextConfig) -> Result<Self, EngineError> {
        let hidden = cfg.n_embd;
        let mut kda = Vec::with_capacity(cfg.text_layers);
        let mut mla = Vec::with_capacity(cfg.text_layers);
        let mut attn_norm = Vec::with_capacity(cfg.text_layers);
        let mut ffn_norm = Vec::with_capacity(cfg.text_layers);
        let mut hc = Vec::with_capacity(cfg.text_layers);
        let mut router_bias = Vec::with_capacity(cfg.text_layers);
        let qkv = cfg.kda.qkv_dim;
        let kda_heads = cfg.kda.heads;
        let kda_hd = cfg.kda.head_dim;
        let idx_dim = cfg.indexer.dim;
        for layer in 0..cfg.text_layers {
            let p = format!("blk.{layer}.");
            attn_norm.push(read_vec(gguf, &format!("{p}attn_norm.weight"), hidden)?);
            ffn_norm.push(read_vec(gguf, &format!("{p}ffn_norm.weight"), hidden)?);
            hc.push(HcWeights {
                attn_base: read_array::<HC_PROJ>(gguf, &format!("{p}hc_attn_base.weight"))?,
                attn_scale: read_array::<3>(gguf, &format!("{p}hc_attn_scale.weight"))?,
                ffn_base: read_array::<HC_PROJ>(gguf, &format!("{p}hc_ffn_base.weight"))?,
                ffn_scale: read_array::<3>(gguf, &format!("{p}hc_ffn_scale.weight"))?,
            });
            if cfg.is_mla(layer) {
                kda.push(None);
                let q_lora = cfg.mla.q_lora;
                let kv_lora = cfg.mla.kv_lora;
                let kpool = cfg.indexer.kpool;
                mla.push(Some(MlaWeights {
                    q_a_norm: read_vec(gguf, &format!("{p}attn_q_a_norm.weight"), q_lora)?,
                    kv_a_norm: read_vec(gguf, &format!("{p}attn_kv_a_norm.weight"), kv_lora)?,
                    idx_k_norm_w: read_vec(gguf, &format!("{p}indexer.k_norm.weight"), idx_dim)?,
                    idx_k_norm_b: read_vec(gguf, &format!("{p}indexer.k_norm.bias"), idx_dim)?,
                    idx_ape: read_vec(
                        gguf,
                        &format!("{p}indexer_compressor_ape.weight"),
                        kpool * idx_dim,
                    )?,
                }));
            } else {
                let raw_a = read_vec(gguf, &format!("{p}ssm_a"), kda_heads)?;
                for (h, value) in raw_a.iter().enumerate() {
                    if !value.is_finite() || *value >= 0.0 {
                        return Err(EngineError::UnsupportedFeature(format!(
                            "{p}ssm_a[{h}] = {value}; expected a strictly negative stored decay rate (-exp(A_log))"
                        )));
                    }
                }
                let dt_bias = read_vec(gguf, &format!("{p}ssm_dt.bias"), qkv)?;
                let norm = read_vec(gguf, &format!("{p}ssm_norm.weight"), kda_hd)?;
                let kernel = cfg.kda.conv_kernel;
                let conv_len = qkv * kernel;
                let conv_q = read_vec(gguf, &format!("{p}ssm_conv1d_q.weight"), conv_len)?;
                let conv_k = read_vec(gguf, &format!("{p}ssm_conv1d_k.weight"), conv_len)?;
                let conv_v = read_vec(gguf, &format!("{p}ssm_conv1d_v.weight"), conv_len)?;
                let mut conv = Vec::with_capacity(3 * conv_len);
                conv.extend_from_slice(&conv_q);
                conv.extend_from_slice(&conv_k);
                conv.extend_from_slice(&conv_v);
                kda.push(Some(KdaWeights {
                    ssm_a_neg: raw_a,
                    dt_bias,
                    norm,
                    conv,
                }));
                mla.push(None);
            }
            if cfg.is_dense(layer) {
                router_bias.push(None);
            } else {
                router_bias.push(Some(read_vec(
                    gguf,
                    &format!("{p}exp_probs_b.bias"),
                    cfg.moe.experts,
                )?));
            }
        }
        let output_norm = read_vec(gguf, "output_norm.weight", hidden)?;
        Ok(Self {
            kda,
            mla,
            attn_norm,
            ffn_norm,
            hc,
            router_bias,
            output_norm,
        })
    }
}

/// Apply one mHC collapse: unweighted RMSNorm over the flattened streams,
/// project to the 24 mixing parameters, plan gates/Sinkhorn mixing, collapse
/// the streams with `pre`, then apply the block input RMSNorm.
fn hc_prepare(
    gguf: &GgufFile,
    cfg: &Glm5NextConfig,
    fn_name: &str,
    base: &[f32; HC_PROJ],
    scale: &[f32; 3],
    norm_weight: &[f32],
    stack: &[f32],
) -> Result<(Vec<f32>, HcPlan), EngineError> {
    let hidden = cfg.n_embd;
    let width = cfg.hc_width();
    let mut xnorm = vec![0.0f32; width];
    rms_norm_unweighted(stack, cfg.rms_eps, &mut xnorm);
    let mut proj = vec![0.0f32; HC_PROJ];
    mv0(gguf, fn_name, &xnorm, &mut proj)?;
    let plan = hc_plan(&proj, base, scale, cfg.hc_eps, cfg.hc_iters);
    let mut collapsed = vec![0.0f32; hidden];
    hc_collapse(stack, &plan.pre, hidden, &mut collapsed);
    let mut normed = vec![0.0f32; hidden];
    rms_norm(&collapsed, norm_weight, cfg.rms_eps, &mut normed);
    Ok((normed, plan))
}

/// KDA layer forward for one token.
fn kda_layer(
    gguf: &GgufFile,
    cfg: &Glm5NextConfig,
    weights: &KdaWeights,
    layer: usize,
    x: &[f32],
    state: &mut KdaLayerState,
) -> Result<Vec<f32>, EngineError> {
    let p = format!("blk.{layer}.");
    let hidden = cfg.n_embd;
    let qkv = cfg.kda.qkv_dim;
    let heads = cfg.kda.heads;
    let hd = cfg.kda.head_dim;
    let eps = cfg.rms_eps;

    let mut q_raw = vec![0.0f32; qkv];
    mv0(gguf, &format!("{p}attn_q.weight"), x, &mut q_raw)?;
    let mut k_raw = vec![0.0f32; qkv];
    mv0(gguf, &format!("{p}attn_k.weight"), x, &mut k_raw)?;
    let mut v_raw = vec![0.0f32; qkv];
    mv0(gguf, &format!("{p}attn_v.weight"), x, &mut v_raw)?;

    let channels = 3 * qkv;
    let mut raw = Vec::with_capacity(channels);
    raw.extend_from_slice(&q_raw);
    raw.extend_from_slice(&k_raw);
    raw.extend_from_slice(&v_raw);
    let mut conv = vec![0.0f32; channels];
    for c in 0..channels {
        let hist = &mut state.conv[c * 3..c * 3 + 3];
        let taps = &weights.conv[c * 4..c * 4 + 4];
        conv[c] = silu(conv3_step_channel(hist, taps, raw[c]));
    }
    let mut q = conv[..qkv].to_vec();
    let mut k = conv[qkv..2 * qkv].to_vec();
    let v = &conv[2 * qkv..3 * qkv];
    // Reference l2norm uses a fixed 1e-6 epsilon inside the square root.
    kda_normalize_qk(&mut q, &mut k, heads, hd, 1e-6);

    // Forget gate: f = f_b(f_a(x)); g = lower_bound * sigmoid((-ssm_a) * (f + dt_bias)).
    let mut fa = vec![0.0f32; hd];
    mv0(gguf, &format!("{p}ssm_f_a.weight"), x, &mut fa)?;
    let mut f = vec![0.0f32; qkv];
    mv0(gguf, &format!("{p}ssm_f_b.weight"), &fa, &mut f)?;
    let mut g = vec![0.0f32; qkv];
    kda_decay(
        &weights.ssm_a_neg,
        &f,
        &weights.dt_bias,
        cfg.gate_lower_bound,
        &mut g,
    );

    let mut beta_raw = vec![0.0f32; heads];
    mv0(gguf, &format!("{p}ssm_beta.weight"), x, &mut beta_raw)?;
    let beta: Vec<f32> = beta_raw.into_iter().map(sigmoid).collect();

    let mut core = vec![0.0f32; qkv];
    kda_step(&q, &k, v, &g, &beta, &mut state.ssm, &mut core, heads, hd);

    let mut ga = vec![0.0f32; hd];
    mv0(gguf, &format!("{p}ssm_g_a.weight"), x, &mut ga)?;
    let mut gate = vec![0.0f32; qkv];
    mv0(gguf, &format!("{p}ssm_g_b.weight"), &ga, &mut gate)?;
    let mut normed = vec![0.0f32; qkv];
    kda_gated_norm(&core, &gate, &weights.norm, eps, &mut normed, heads, hd);

    let mut y = vec![0.0f32; hidden];
    mv0(gguf, &format!("{p}attn_output.weight"), &normed, &mut y)?;
    Ok(y)
}

fn mla_q_resid(
    gguf: &GgufFile,
    cfg: &Glm5NextConfig,
    weights: &MlaWeights,
    layer: usize,
    x: &[f32],
) -> Result<Vec<f32>, EngineError> {
    let p = format!("blk.{layer}.");
    let q_lora = cfg.mla.q_lora;
    let mut q_a = vec![0.0f32; q_lora];
    mv0(gguf, &format!("{p}attn_q_a.weight"), x, &mut q_a)?;
    let mut q_resid = vec![0.0f32; q_lora];
    rms_norm(&q_a, &weights.q_a_norm, cfg.rms_eps, &mut q_resid);
    Ok(q_resid)
}

/// Advance the DSA indexer state for one token and return the attended
/// positions selected by the compressed-group top-k budget plus unfinished
/// tail. Shared by `mla_layer` and the real-weight indexer parity probe.
fn mla_indexer_attended(
    gguf: &GgufFile,
    cfg: &Glm5NextConfig,
    weights: &MlaWeights,
    layer: usize,
    x: &[f32],
    q_resid: &[f32],
    state: &mut MlaLayerState,
) -> Result<Vec<usize>, EngineError> {
    let p = format!("blk.{layer}.");
    let idx_heads = cfg.indexer.heads;
    let idx_dim = cfg.indexer.dim;
    let kpool = cfg.indexer.kpool;
    // Indexer: LayerNorm key, compressor gates, tail grouping and group compression.
    let mut k_raw = vec![0.0f32; idx_dim];
    mv0(gguf, &format!("{p}indexer.attn_k.weight"), x, &mut k_raw)?;
    let mut k_normed = vec![0.0f32; idx_dim];
    layer_norm(
        &k_raw,
        &weights.idx_k_norm_w,
        &weights.idx_k_norm_b,
        cfg.layer_norm_eps,
        &mut k_normed,
    );
    let mut gates = vec![0.0f32; idx_dim];
    mv0(
        gguf,
        &format!("{p}indexer_compressor_gate.weight"),
        x,
        &mut gates,
    )?;
    if state.tail_count >= kpool {
        return Err(EngineError::Inference(format!(
            "glm5-next layer {layer}: indexer tail overflow"
        )));
    }
    let tail_off = state.tail_count * idx_dim;
    state.tail_k[tail_off..tail_off + idx_dim].copy_from_slice(&k_normed);
    state.tail_gate[tail_off..tail_off + idx_dim].copy_from_slice(&gates);
    state.tail_count += 1;
    if state.tail_count == kpool {
        let mut compressed = vec![0.0f32; idx_dim];
        indexer_compress(
            &state.tail_k,
            &state.tail_gate,
            &weights.idx_ape,
            kpool,
            idx_dim,
            &mut compressed,
        );
        state.idx_keys.extend_from_slice(&compressed);
        state.tail_count = 0;
    }
    let complete_groups = state.idx_keys.len() / idx_dim;
    let tail_count = state.tail_count;

    // Indexer query and head weights.
    let mut idx_q = vec![0.0f32; idx_heads * idx_dim];
    mv0(
        gguf,
        &format!("{p}indexer.attn_q_b.weight"),
        q_resid,
        &mut idx_q,
    )?;
    let mut idx_w = vec![0.0f32; idx_heads];
    mv0(gguf, &format!("{p}indexer.proj.weight"), x, &mut idx_w)?;
    let w_scale = 1.0 / (idx_heads as f32).sqrt();
    for w in idx_w.iter_mut() {
        *w *= w_scale;
    }

    let attended: Vec<usize> = if complete_groups == 0 {
        if cfg.indexer.always_select_tail {
            (0..tail_count).collect()
        } else {
            Vec::new()
        }
    } else {
        let mut scores = vec![0.0f32; complete_groups];
        indexer_scores(
            &idx_q,
            &state.idx_keys,
            &idx_w,
            idx_heads,
            idx_dim,
            &mut scores,
        );
        let selected = select_groups(&scores, cfg.indexer_group_budget());
        attended_positions(
            &selected,
            complete_groups,
            tail_count,
            kpool,
            cfg.indexer.always_select_tail,
        )
    };
    Ok(attended)
}

/// NoPE MLA + DSA indexer layer forward for one token.
#[allow(clippy::too_many_arguments)]
fn mla_layer(
    gguf: &GgufFile,
    cfg: &Glm5NextConfig,
    weights: &MlaWeights,
    layer: usize,
    x: &[f32],
    pos: usize,
    state: &mut MlaLayerState,
) -> Result<Vec<f32>, EngineError> {
    let p = format!("blk.{layer}.");
    let hidden = cfg.n_embd;
    let heads = cfg.mla.heads;
    let kv_lora = cfg.mla.kv_lora;
    let nope = cfg.mla.nope_dim;
    let vdim = cfg.mla.v_head_dim;
    let eps = cfg.rms_eps;

    // Query LoRA path.
    let q_resid = mla_q_resid(gguf, cfg, weights, layer, x)?;
    let mut q = vec![0.0f32; heads * nope];
    mv0(gguf, &format!("{p}attn_q_b.weight"), &q_resid, &mut q)?;

    // KV latent path: norm, cache append (NoPE, no RoPE split).
    let mut kv_a = vec![0.0f32; kv_lora];
    mv0(gguf, &format!("{p}attn_kv_a_mqa.weight"), x, &mut kv_a)?;
    let mut latent = vec![0.0f32; kv_lora];
    rms_norm(&kv_a, &weights.kv_a_norm, eps, &mut latent);
    state.latent.extend_from_slice(&latent);
    if state.latent.len() / kv_lora != pos + 1 {
        return Err(EngineError::Inference(format!(
            "glm5-next layer {layer}: latent cache holds {} tokens at position {pos}",
            state.latent.len() / kv_lora
        )));
    }

    let attended = mla_indexer_attended(gguf, cfg, weights, layer, x, &q_resid, state)?;
    if attended.is_empty() {
        return Err(EngineError::Inference(format!(
            "glm5-next layer {layer}: indexer selected no attended positions"
        )));
    }
    if let Some(&last) = attended.last() {
        if last > pos {
            return Err(EngineError::Inference(format!(
                "glm5-next layer {layer}: attended position {last} exceeds current position {pos}"
            )));
        }
    }

    // Absorbed MLA attention: q_abs[h] = k_b[h]^T q[h], then softmax over the
    // selected latent rows, latent aggregation and v_b projection.
    let scale = 1.0 / (nope as f32).sqrt();
    let mut q_abs = vec![0.0f32; heads * kv_lora];
    let k_b = mat_view(gguf, &format!("{p}attn_k_b.weight"))?;
    if k_b.cols != nope || k_b.rows != heads * kv_lora {
        return Err(EngineError::Inference(format!(
            "{p}attn_k_b.weight has {} rows x {} cols, expected {} rows x {} cols",
            k_b.rows,
            k_b.cols,
            heads * kv_lora,
            nope
        )));
    }
    let kb_head_bytes = kv_lora * k_b.row_bytes;
    if let Some(head_bytes) = k_b.bytes.len().checked_div(heads) {
        if head_bytes != kb_head_bytes {
            return Err(EngineError::Inference(format!(
                "{p}attn_k_b.weight byte layout does not match {heads} heads"
            )));
        }
    }
    for h in 0..heads {
        let start = h * kb_head_bytes;
        let bytes = k_b.bytes.get(start..start + kb_head_bytes).ok_or_else(|| {
            EngineError::Inference(format!("{p}attn_k_b.weight head {h} out of range"))
        })?;
        let head_view = MatView {
            bytes,
            rows: kv_lora,
            cols: nope,
            ty: k_b.ty,
            row_bytes: k_b.row_bytes,
        };
        matvec_view(
            &head_view,
            0,
            &q[h * nope..(h + 1) * nope],
            &mut q_abs[h * kv_lora..(h + 1) * kv_lora],
        )?;
    }
    let mut agg = vec![0.0f32; heads * kv_lora];
    mla_attention(
        &q_abs,
        &state.latent,
        &attended,
        heads,
        kv_lora,
        scale,
        &mut agg,
    );
    let mut attn_out = vec![0.0f32; heads * vdim];
    let v_b = mat_view(gguf, &format!("{p}attn_v_b.weight"))?;
    if v_b.cols != kv_lora || v_b.rows != heads * vdim {
        return Err(EngineError::Inference(format!(
            "{p}attn_v_b.weight has {} rows x {} cols, expected {} rows x {} cols",
            v_b.rows,
            v_b.cols,
            heads * vdim,
            kv_lora
        )));
    }
    let vb_head_bytes = vdim * v_b.row_bytes;
    if let Some(head_bytes) = v_b.bytes.len().checked_div(heads) {
        if head_bytes != vb_head_bytes {
            return Err(EngineError::Inference(format!(
                "{p}attn_v_b.weight byte layout does not match {heads} heads"
            )));
        }
    }
    for h in 0..heads {
        let start = h * vb_head_bytes;
        let bytes = v_b.bytes.get(start..start + vb_head_bytes).ok_or_else(|| {
            EngineError::Inference(format!("{p}attn_v_b.weight head {h} out of range"))
        })?;
        let head_view = MatView {
            bytes,
            rows: vdim,
            cols: kv_lora,
            ty: v_b.ty,
            row_bytes: v_b.row_bytes,
        };
        matvec_view(
            &head_view,
            0,
            &agg[h * kv_lora..(h + 1) * kv_lora],
            &mut attn_out[h * vdim..(h + 1) * vdim],
        )?;
    }
    let mut y = vec![0.0f32; hidden];
    mv0(gguf, &format!("{p}attn_output.weight"), &attn_out, &mut y)?;
    Ok(y)
}

/// Clamped SwiGLU MLP for a dense layer or one shared expert.
fn clamped_mlp(
    gguf: &GgufFile,
    gate_name: &str,
    up_name: &str,
    down_name: &str,
    hidden: usize,
    ff: usize,
    limit: f32,
    x: &[f32],
) -> Result<Vec<f32>, EngineError> {
    let mut gate = vec![0.0f32; ff];
    mv0(gguf, gate_name, x, &mut gate)?;
    let mut up = vec![0.0f32; ff];
    mv0(gguf, up_name, x, &mut up)?;
    let mut h = vec![0.0f32; ff];
    swiglu_clamped(&gate, &up, limit, &mut h);
    let mut out = vec![0.0f32; hidden];
    mv0(gguf, down_name, &h, &mut out)?;
    Ok(out)
}

/// Dense leading MLP block for one token.
fn dense_mlp(
    gguf: &GgufFile,
    cfg: &Glm5NextConfig,
    layer: usize,
    x: &[f32],
) -> Result<Vec<f32>, EngineError> {
    let p = format!("blk.{layer}.");
    clamped_mlp(
        gguf,
        &format!("{p}ffn_gate.weight"),
        &format!("{p}ffn_up.weight"),
        &format!("{p}ffn_down.weight"),
        cfg.n_embd,
        cfg.dense_ff,
        cfg.clamp_exp[layer],
        x,
    )
}

/// Routed/shared MoE block for one token.
fn moe_layer(
    gguf: &GgufFile,
    cfg: &Glm5NextConfig,
    weights: &RunnerWeights,
    layer: usize,
    x: &[f32],
) -> Result<Vec<f32>, EngineError> {
    let p = format!("blk.{layer}.");
    let hidden = cfg.n_embd;
    let ff = cfg.moe.ff;
    let shared_ff = cfg.moe.shared_ff;
    let experts = cfg.moe.experts;

    let mut logits = vec![0.0f32; experts];
    mv0(gguf, &format!("{p}ffn_gate_inp.weight"), x, &mut logits)?;
    let bias = weights.router_bias[layer]
        .as_ref()
        .ok_or_else(|| EngineError::Inference(format!("missing router bias for block {layer}")))?;
    let (top_idx, top_w) = moe_route(
        &logits,
        bias,
        cfg.moe.used,
        cfg.moe.scale,
        cfg.moe.weights_norm,
    );

    // Shared expert first; it is added unweighted on top of the routed sum.
    let mut y = clamped_mlp(
        gguf,
        &format!("{p}ffn_gate_shexp.weight"),
        &format!("{p}ffn_up_shexp.weight"),
        &format!("{p}ffn_down_shexp.weight"),
        hidden,
        shared_ff,
        cfg.clamp_shexp[layer],
        x,
    )?;

    let gate_view = mat_view(gguf, &format!("{p}ffn_gate_exps.weight"))?;
    let up_view = mat_view(gguf, &format!("{p}ffn_up_exps.weight"))?;
    let down_view = mat_view(gguf, &format!("{p}ffn_down_exps.weight"))?;
    if gate_view.cols != hidden
        || gate_view.rows != experts * ff
        || up_view.cols != hidden
        || up_view.rows != experts * ff
        || down_view.cols != ff
        || down_view.rows != experts * hidden
    {
        return Err(EngineError::Inference(format!(
            "block {layer}: routed expert tensor layout does not match the validated configuration"
        )));
    }
    let mut gate = vec![0.0f32; ff];
    let mut up = vec![0.0f32; ff];
    let mut h = vec![0.0f32; ff];
    let mut down = vec![0.0f32; hidden];
    let limit = cfg.clamp_exp[layer];
    for (rank, &expert) in top_idx.iter().enumerate() {
        if expert >= experts {
            return Err(EngineError::Inference(format!(
                "block {layer}: routed expert {expert} out of range"
            )));
        }
        matvec_view(&gate_view, expert * ff, x, &mut gate)?;
        matvec_view(&up_view, expert * ff, x, &mut up)?;
        swiglu_clamped(&gate, &up, limit, &mut h);
        matvec_view(&down_view, expert * hidden, &h, &mut down)?;
        let w = top_w[rank];
        for (dst, &v) in y.iter_mut().zip(down.iter()) {
            *dst += w * v;
        }
    }
    Ok(y)
}

/// CPU runner for one sequence slot of GLM-5.3-Flash (`glm5-next`).
pub struct Glm5NextRunner {
    gguf: Arc<GgufFile>,
    cfg: Glm5NextConfig,
    capacity: usize,
    pos: usize,
    state: SlotState,
    logits: Vec<f32>,
    weights: RunnerWeights,
    images: PromptImages,
}

impl InMemory for Glm5NextRunner {
    fn rows(&mut self) -> Vec<HostRows<'_>> {
        self.state.rows(&self.cfg)
    }

    fn state(&mut self, _pos: usize, _marks: Marks) -> Option<Vec<&mut [u8]>> {
        Some(self.state.parts())
    }

    fn at(&self) -> usize {
        self.pos
    }

    fn go_on(&mut self, tokens: &[u32], _marks: Marks) {
        self.state.go_on(&self.cfg, tokens);
        self.pos = tokens.len();
        self.images = PromptImages::default();
    }

    fn winds_back(&self, _pos: usize) -> bool {
        false
    }
}

impl Glm5NextRunner {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: Glm5NextConfig,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "glm5-next context capacity must be positive".into(),
            ));
        }
        cfg.validate_layout()?;
        // The mHC kernels are specialized for four residual streams.
        if HC_STREAMS != 4 || cfg.mla.heads == 0 {
            return Err(EngineError::UnsupportedFeature(
                "glm5-next runner requires the validated GLM-5.3-Flash geometry".into(),
            ));
        }
        // Reject clamp tables shorter than the text stack even if a caller
        // hand-built a configuration with `block_count < text_layers`.
        if cfg.clamp_exp.len() < cfg.text_layers || cfg.clamp_shexp.len() < cfg.text_layers {
            return Err(EngineError::UnsupportedFeature(
                "glm5-next clamp tables do not cover every text layer".into(),
            ));
        }
        let weights = RunnerWeights::load(&gguf, &cfg)?;
        let logits = vec![0.0f32; cfg.n_vocab];
        let state = SlotState::new(&cfg);
        Ok(Self {
            gguf,
            cfg,
            capacity,
            pos: 0,
            state,
            logits,
            weights,
            images: PromptImages::default(),
        })
    }

    pub fn reset(&mut self) {
        self.state.reset();
        self.pos = 0;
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
                "glm5-next rewind position {pos} exceeds current position {}",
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
            .state
            .tokens
            .get(..pos)
            .ok_or_else(|| {
                EngineError::Inference(format!(
                    "glm5-next rewind prefix of {pos} tokens is unavailable"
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
        if capacity >= self.pos {
            let more = self
                .state_bytes_at(capacity)
                .saturating_sub(self.state_bytes_at(self.pos));
            crate::context::require_host_memory(more as u64)?;
            self.capacity = capacity;
        }
        Ok(())
    }

    pub fn config(&self) -> &Glm5NextConfig {
        &self.cfg
    }

    /// Actual cache element type for this runner's f32 recurrent/latent state;
    /// snapshots remain unsupported and are rejected explicitly.
    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F32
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

    /// Tokens currently held by the runner's recurrent/latent cache state.
    pub fn cached_tokens(&self) -> &[u32] {
        &self.state.tokens
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "glm5-next position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        self.forward_inner(token, pos, true)?;
        Ok(&self.logits)
    }

    /// Start a prompt whose image tokens take `embeds` for their embeddings.
    pub fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
        embeds: &[(usize, &[f32])],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != 0 || self.pos != 0 {
            return Err(EngineError::Inference(
                "glm5-next images need a prompt that starts at position 0".into(),
            ));
        }
        self.images = PromptImages::new(embeds, &[], self.cfg.n_embd)?;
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
                "glm5-next position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(EngineError::Inference(
                    "glm5-next prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("glm5-next position overflow".into()))?;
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
                "glm5-next position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("glm5-next position overflow".into()))?;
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
            .ok_or_else(|| EngineError::Inference("glm5-next verify size overflow".into()))?;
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
                "glm5-next position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        let Self {
            gguf,
            cfg,
            state,
            logits,
            weights,
            images,
            ..
        } = self;
        let gguf = gguf.as_ref();
        let hidden = cfg.n_embd;
        let width = cfg.hc_width();
        let streams = HC_STREAMS;

        // Token embedding copied into every residual stream.
        let mut emb = vec![0.0f32; hidden];
        if let Some(row) = images.row(pos) {
            emb.copy_from_slice(row);
        } else {
            let view = mat_view(gguf, "token_embd.weight")?;
            if view.cols != hidden || (token as usize) >= view.rows {
                return Err(EngineError::Inference(format!(
                    "token_embd.weight cannot serve token {token} for hidden size {hidden}"
                )));
            }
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
        for s in 0..streams {
            stack[s * hidden..(s + 1) * hidden].copy_from_slice(&emb);
        }

        for layer in 0..cfg.text_layers {
            let p = format!("blk.{layer}.");
            // Attention branch: mHC collapse -> mixer -> mHC combine.
            let (attn_in, plan) = hc_prepare(
                gguf,
                cfg,
                &format!("{p}hc_attn_fn.weight"),
                &weights.hc[layer].attn_base,
                &weights.hc[layer].attn_scale,
                &weights.attn_norm[layer],
                &stack,
            )?;
            let attn_out = if cfg.is_mla(layer) {
                let w = weights.mla[layer].as_ref().ok_or_else(|| {
                    EngineError::Inference(format!("missing MLA weights for layer {layer}"))
                })?;
                let st = state.mla[layer].as_mut().ok_or_else(|| {
                    EngineError::Inference(format!("missing MLA state for layer {layer}"))
                })?;
                mla_layer(gguf, cfg, w, layer, &attn_in, pos, st)?
            } else {
                let w = weights.kda[layer].as_ref().ok_or_else(|| {
                    EngineError::Inference(format!("missing KDA weights for layer {layer}"))
                })?;
                let st = state.kda[layer].as_mut().ok_or_else(|| {
                    EngineError::Inference(format!("missing KDA state for layer {layer}"))
                })?;
                kda_layer(gguf, cfg, w, layer, &attn_in, st)?
            };
            hc_combine(&mut stack, &attn_out, &plan.post, &plan.comb, hidden);

            // Feed-forward branch: mHC collapse -> dense MLP or MoE -> combine.
            let (ffn_in, plan2) = hc_prepare(
                gguf,
                cfg,
                &format!("{p}hc_ffn_fn.weight"),
                &weights.hc[layer].ffn_base,
                &weights.hc[layer].ffn_scale,
                &weights.ffn_norm[layer],
                &stack,
            )?;
            let ffn_out = if cfg.is_dense(layer) {
                dense_mlp(gguf, cfg, layer, &ffn_in)?
            } else {
                moe_layer(gguf, cfg, weights, layer, &ffn_in)?
            };
            hc_combine(&mut stack, &ffn_out, &plan2.post, &plan2.comb, hidden);
        }

        if need_logits {
            // Final unweighted mean over the residual streams, output RMSNorm
            // and untied output head.
            let mut collapsed = vec![0.0f32; hidden];
            let inv_streams = 1.0 / streams as f32;
            for (d, dst) in collapsed.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for s in 0..streams {
                    sum += stack[s * hidden + d];
                }
                *dst = sum * inv_streams;
            }
            let mut head_in = vec![0.0f32; hidden];
            rms_norm(&collapsed, &weights.output_norm, cfg.rms_eps, &mut head_in);
            let view = mat_view(gguf, "output.weight")?;
            if view.cols != hidden || view.rows != cfg.n_vocab {
                return Err(EngineError::Inference(format!(
                    "output.weight has {} rows x {} cols, expected {} rows x {hidden} cols",
                    view.rows, view.cols, cfg.n_vocab
                )));
            }
            logits.resize(cfg.n_vocab, 0.0);
            matvec_view(&view, 0, &head_in, logits)?;
        }
        self.pos = pos + 1;
        self.state.tokens.push(token);
        Ok(())
    }
}

/// CPU tail of a `glm5-next` hybrid run: executes text layers
/// `start_layer..text_layers` plus the final collapse/output head from a
/// 4-stream residual stack produced by the GPU prefix.
///
/// The full CPU runner above is unchanged; this tail reuses the same weight
/// tables, layer kernels and slot-state layout so a `start_layer == 0` tail
/// (given an embedding stack) reproduces the CPU path numerically.
pub struct Glm5NextCpuTailRunner {
    gguf: Arc<GgufFile>,
    cfg: Glm5NextConfig,
    capacity: usize,
    start_layer: usize,
    pos: usize,
    state: SlotState,
    logits: Vec<f32>,
    weights: RunnerWeights,
}

impl InMemory for Glm5NextCpuTailRunner {
    fn rows(&mut self) -> Vec<HostRows<'_>> {
        self.state.rows(&self.cfg)
    }

    fn state(&mut self, _pos: usize, _marks: Marks) -> Option<Vec<&mut [u8]>> {
        Some(self.state.parts())
    }

    fn at(&self) -> usize {
        self.pos
    }

    fn go_on(&mut self, tokens: &[u32], _marks: Marks) {
        self.state.go_on(&self.cfg, tokens);
        self.pos = tokens.len();
    }

    fn winds_back(&self, _pos: usize) -> bool {
        false
    }
}

impl Glm5NextCpuTailRunner {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: Glm5NextConfig,
        capacity: usize,
        start_layer: usize,
    ) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "glm5-next context capacity must be positive".into(),
            ));
        }
        cfg.validate_layout()?;
        if HC_STREAMS != 4 || cfg.mla.heads == 0 {
            return Err(EngineError::UnsupportedFeature(
                "glm5-next runner requires the validated GLM-5.3-Flash geometry".into(),
            ));
        }
        if cfg.clamp_exp.len() < cfg.text_layers || cfg.clamp_shexp.len() < cfg.text_layers {
            return Err(EngineError::UnsupportedFeature(
                "glm5-next clamp tables do not cover every text layer".into(),
            ));
        }
        if start_layer >= cfg.text_layers {
            return Err(EngineError::Inference(format!(
                "glm5-next CPU tail start layer {start_layer} is outside 0..{}",
                cfg.text_layers
            )));
        }
        let weights = RunnerWeights::load(&gguf, &cfg)?;
        let logits = vec![0.0f32; cfg.n_vocab];
        let state = SlotState::new_range(&cfg, start_layer);
        Ok(Self {
            gguf,
            cfg,
            capacity,
            start_layer,
            pos: 0,
            state,
            logits,
            weights,
        })
    }

    pub fn reset(&mut self) {
        self.state.reset();
        self.pos = 0;
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Allow `capacity` positions. Their memory is taken as they fill up.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity >= self.pos {
            let more = self
                .state_bytes_at(capacity)
                .saturating_sub(self.state_bytes_at(self.pos));
            crate::context::require_host_memory(more as u64)?;
            self.capacity = capacity;
        }
        Ok(())
    }

    pub fn start_layer(&self) -> usize {
        self.start_layer
    }

    pub fn kv_bytes(&self) -> usize {
        self.state_bytes_at(self.capacity)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        (self.start_layer..self.cfg.text_layers)
            .map(|layer| SlotState::layer_byte_size(&self.cfg, capacity, layer))
            .fold(0usize, |acc, v| acc.saturating_add(v))
    }

    /// Number of layers for which this tail actually allocated state.
    #[doc(hidden)]
    pub fn allocated_state_layers(&self) -> usize {
        self.state.kda.iter().filter(|slot| slot.is_some()).count()
            + self.state.mla.iter().filter(|slot| slot.is_some()).count()
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Run the CPU tail layers on `stack` (4-stream residual, `[4, hidden]`).
    pub fn forward_stack(
        &mut self,
        stack: &mut [f32],
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.n_embd;
        let width = self.cfg.hc_width();
        if stack.len() != width {
            return Err(EngineError::Inference(format!(
                "glm5-next CPU tail stack has {} values, expected {width}",
                stack.len()
            )));
        }
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "glm5-next CPU tail position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        for layer in self.start_layer..self.cfg.text_layers {
            let gguf = self.gguf.as_ref();
            let cfg = &self.cfg;
            let weights = &self.weights;
            let state = &mut self.state;
            let p = format!("blk.{layer}.");
            let (attn_in, plan) = hc_prepare(
                gguf,
                cfg,
                &format!("{p}hc_attn_fn.weight"),
                &weights.hc[layer].attn_base,
                &weights.hc[layer].attn_scale,
                &weights.attn_norm[layer],
                stack,
            )?;
            let attn_out = if cfg.is_mla(layer) {
                let w = weights.mla[layer].as_ref().ok_or_else(|| {
                    EngineError::Inference(format!("missing MLA weights for layer {layer}"))
                })?;
                let st = state.mla[layer].as_mut().ok_or_else(|| {
                    EngineError::Inference(format!("missing MLA state for layer {layer}"))
                })?;
                mla_layer(gguf, cfg, w, layer, &attn_in, pos, st)?
            } else {
                let w = weights.kda[layer].as_ref().ok_or_else(|| {
                    EngineError::Inference(format!("missing KDA weights for layer {layer}"))
                })?;
                let st = state.kda[layer].as_mut().ok_or_else(|| {
                    EngineError::Inference(format!("missing KDA state for layer {layer}"))
                })?;
                kda_layer(gguf, cfg, w, layer, &attn_in, st)?
            };
            hc_combine(stack, &attn_out, &plan.post, &plan.comb, hidden);

            let (ffn_in, plan2) = hc_prepare(
                gguf,
                cfg,
                &format!("{p}hc_ffn_fn.weight"),
                &weights.hc[layer].ffn_base,
                &weights.hc[layer].ffn_scale,
                &weights.ffn_norm[layer],
                stack,
            )?;
            let ffn_out = if cfg.is_dense(layer) {
                dense_mlp(gguf, cfg, layer, &ffn_in)?
            } else {
                moe_layer(gguf, cfg, weights, layer, &ffn_in)?
            };
            hc_combine(stack, &ffn_out, &plan2.post, &plan2.comb, hidden);
        }
        if need_logits {
            let mut collapsed = vec![0.0f32; hidden];
            let inv_streams = 1.0 / HC_STREAMS as f32;
            for (d, dst) in collapsed.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for s in 0..HC_STREAMS {
                    sum += stack[s * hidden + d];
                }
                *dst = sum * inv_streams;
            }
            let mut head_in = vec![0.0f32; hidden];
            rms_norm(
                &collapsed,
                &self.weights.output_norm,
                self.cfg.rms_eps,
                &mut head_in,
            );
            let view = mat_view(self.gguf.as_ref(), "output.weight")?;
            if view.cols != hidden || view.rows != self.cfg.n_vocab {
                return Err(EngineError::Inference(format!(
                    "output.weight has {} rows x {} cols, expected {} rows x {hidden} cols",
                    view.rows, view.cols, self.cfg.n_vocab
                )));
            }
            self.logits.resize(self.cfg.n_vocab, 0.0);
            matvec_view(&view, 0, &head_in, &mut self.logits)?;
        }
        self.pos = pos + 1;
        Ok(())
    }
}

#[cfg(test)]
mod real_weight_parity_tests {
    use super::*;
    use crate::math_ops::top_k_indices;

    const FIXTURE: &str = include_str!("../../tests/fixtures/glm5_next/real_weight_parity.json");
    const TOL: f32 = 5e-5;

    fn splitmix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform_vec(seed: u64, count: usize, scale: f32) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let hi = (splitmix(&mut state) >> 40) as u32;
            let unit = (hi as f32 / 16_777_216.0) * 2.0 - 1.0;
            out.push(unit * scale);
        }
        out
    }

    fn f32s(value: &serde_json::Value) -> Vec<f32> {
        value
            .as_array()
            .unwrap_or_else(|| panic!("expected array, got {value}"))
            .iter()
            .map(|v| v.as_f64().expect("number") as f32)
            .collect()
    }

    fn expert_ids(value: &serde_json::Value) -> Vec<u32> {
        value
            .as_array()
            .unwrap_or_else(|| panic!("expected array, got {value}"))
            .iter()
            .map(|v| v.as_u64().expect("id") as u32)
            .collect()
    }

    fn assert_close(label: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{label}: length");
        let mut max_abs = 0.0f32;
        let mut worst = 0usize;
        let mut diff_sq = 0.0f64;
        let mut want_sq = 0.0f64;
        for (i, (&a, &e)) in got.iter().zip(want.iter()).enumerate() {
            let diff = (a - e).abs();
            if diff > max_abs {
                max_abs = diff;
                worst = i;
            }
            diff_sq += f64::from(diff) * f64::from(diff);
            want_sq += f64::from(e) * f64::from(e);
            let tol = TOL * e.abs().max(1.0);
            assert!(
                diff <= tol,
                "{label}: index {i} got {a} want {e} (diff {diff} > tol {tol})"
            );
        }
        let max_rel_l2 = (diff_sq / want_sq.max(1e-24)).sqrt();
        eprintln!(
            "glm5 parity {label}: {} values, max_abs={max_abs:.3e}, rel_l2={max_rel_l2:.3e}, worst_index={worst} got={} want={}",
            got.len(),
            got[worst],
            want[worst]
        );
    }

    fn assert_scalar_close(label: &str, got: f32, want: f32) {
        assert_close(label, &[got], &[want]);
    }

    /// Real-weight parity probe against independent PyTorch/transformers math
    /// pinned in `tests/fixtures/glm5_next/real_weight_parity.json`.
    ///
    /// The checkpoint is 137.4 GiB, so the reference cannot materialize the
    /// whole model in float32. Instead every layer family is probed with real
    /// dequantized shard weights on deterministic inputs:
    /// - mHC attention (layer 0) and FFN (layer 3) projection/base/scale split;
    /// - KDA layer 0 (conv tap layout, forget gate, delta state, gated norm);
    /// - NoPE MLA layer 3 (q/kv LoRA norms, k_b/v_b transpose/absorption);
    /// - DSA indexer sparse top-k (layer 3, real weights with lowered 2-group
    ///   budget over 3 complete groups so tokens 8..11 are dropped at pos 11);
    /// - MoE layer 3 (real router logits/top-8/weights and 8 real experts +
    ///   shared expert) plus dense clamped MLP layer 0;
    /// - final output RMSNorm and full 154,880-vocab output head (top-20 and
    ///   sampled logits).
    #[test]
    fn glm5_real_weight_parity() {
        let Some(model) = std::env::var_os("LOKI_GLM5_MODEL") else {
            eprintln!("skipping glm5_real_weight_parity: LOKI_GLM5_MODEL is not set");
            return;
        };
        let gguf = GgufFile::open(&model).unwrap();
        let cfg = Glm5NextConfig::from_gguf(&gguf).unwrap();
        let weights = RunnerWeights::load(&gguf, &cfg).unwrap();
        let fixture: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
        let expected = &fixture["expected"];
        let inputs = &fixture["inputs"];
        let seed = |key: &str| inputs[key].as_u64().unwrap();

        // 1. mHC real weights: layer 0 attention + layer 3 FFN.
        let stack = uniform_vec(seed("mhc_attn_stack_seed"), 4 * cfg.n_embd, 0.5);
        let (attn_in, plan) = hc_prepare(
            &gguf,
            &cfg,
            "blk.0.hc_attn_fn.weight",
            &weights.hc[0].attn_base,
            &weights.hc[0].attn_scale,
            &weights.attn_norm[0],
            &stack,
        )
        .unwrap();
        let comb: Vec<f32> = plan.comb.iter().flatten().copied().collect();
        assert_close(
            "mhc_attn.post",
            &plan.post,
            &f32s(&expected["mhc_attn"]["post"]),
        );
        assert_close("mhc_attn.comb", &comb, &f32s(&expected["mhc_attn"]["comb"]));
        assert_close(
            "mhc_attn.in",
            &attn_in,
            &f32s(&expected["mhc_attn"]["attn_in"]),
        );

        let stack3 = uniform_vec(seed("hc_ffn_stack_seed"), 4 * cfg.n_embd, 0.5);
        let (ffn_in, plan3) = hc_prepare(
            &gguf,
            &cfg,
            "blk.3.hc_ffn_fn.weight",
            &weights.hc[3].ffn_base,
            &weights.hc[3].ffn_scale,
            &weights.ffn_norm[3],
            &stack3,
        )
        .unwrap();
        let comb3: Vec<f32> = plan3.comb.iter().flatten().copied().collect();
        assert_close(
            "hc_ffn.post",
            &plan3.post,
            &f32s(&expected["hc_ffn"]["post"]),
        );
        assert_close("hc_ffn.comb", &comb3, &f32s(&expected["hc_ffn"]["comb"]));
        assert_close("hc_ffn.in", &ffn_in, &f32s(&expected["hc_ffn"]["ffn_in"]));

        // 2. KDA layer 0 sequential (4 tokens; compare t0 and t3).
        let kda_x = uniform_vec(seed("kda_x_seed"), 4 * cfg.n_embd, 0.4);
        let mut slot = SlotState::new(&cfg);
        let mut kda_out = Vec::with_capacity(4);
        for t in 0..4 {
            kda_out.push(
                kda_layer(
                    &gguf,
                    &cfg,
                    weights.kda[0].as_ref().unwrap(),
                    0,
                    &kda_x[t * cfg.n_embd..(t + 1) * cfg.n_embd],
                    slot.kda[0].as_mut().unwrap(),
                )
                .unwrap(),
            );
        }
        assert_close("kda.out_t0", &kda_out[0], &f32s(&expected["kda"]["out_t0"]));
        assert_close("kda.out_t3", &kda_out[3], &f32s(&expected["kda"]["out_t3"]));

        // 3. MLA layer 3 default geometry (6 tokens; t3 complete group, t5
        // complete group + 2-token tail).
        let mla_x = uniform_vec(seed("mla_x_seed"), 6 * cfg.n_embd, 0.5);
        let mut slot = SlotState::new(&cfg);
        let mut mla_out = Vec::with_capacity(6);
        for t in 0..6 {
            mla_out.push(
                mla_layer(
                    &gguf,
                    &cfg,
                    weights.mla[3].as_ref().unwrap(),
                    3,
                    &mla_x[t * cfg.n_embd..(t + 1) * cfg.n_embd],
                    t,
                    slot.mla[3].as_mut().unwrap(),
                )
                .unwrap(),
            );
        }
        assert_close("mla.out_t3", &mla_out[3], &f32s(&expected["mla"]["out_t3"]));
        assert_close("mla.out_t5", &mla_out[5], &f32s(&expected["mla"]["out_t5"]));

        // 4. Sparse indexer probe with real layer-3 weights: lower the runtime
        // top-k budget to 2 groups (top_k 8) and run 12 tokens so at position
        // 11 three complete groups compete and only the best two survive.
        let mut sparse_cfg = cfg.clone();
        sparse_cfg.indexer.top_k = expected["sparse_mla"]["index_topk"].as_u64().unwrap() as usize;
        assert_eq!(sparse_cfg.indexer_group_budget(), 2);
        let sparse_tokens = expected["sparse_mla"]["tokens"].as_u64().unwrap() as usize;
        assert_eq!(sparse_tokens, 12);
        let sparse_x = uniform_vec(seed("sparse_x_seed"), sparse_tokens * cfg.n_embd, 0.5);
        let mut slot = SlotState::new(&sparse_cfg);
        let mut sparse_last = Vec::new();
        for t in 0..sparse_tokens {
            let y = mla_layer(
                &gguf,
                &sparse_cfg,
                weights.mla[3].as_ref().unwrap(),
                3,
                &sparse_x[t * cfg.n_embd..(t + 1) * cfg.n_embd],
                t,
                slot.mla[3].as_mut().unwrap(),
            )
            .unwrap();
            if t + 1 == sparse_tokens {
                sparse_last = y;
            }
        }
        assert_close(
            "sparse_mla.out_t11",
            &sparse_last,
            &f32s(&expected["sparse_mla"]["out_t11"]),
        );
        let mut idx_slot = SlotState::new(&sparse_cfg);
        let want_attended = expected["sparse_mla"]["attended"].as_array().unwrap();
        assert_eq!(want_attended.len(), sparse_tokens);
        for t in 0..sparse_tokens {
            let xt = &sparse_x[t * cfg.n_embd..(t + 1) * cfg.n_embd];
            let q_resid =
                mla_q_resid(&gguf, &sparse_cfg, weights.mla[3].as_ref().unwrap(), 3, xt).unwrap();
            let attended = mla_indexer_attended(
                &gguf,
                &sparse_cfg,
                weights.mla[3].as_ref().unwrap(),
                3,
                xt,
                &q_resid,
                idx_slot.mla[3].as_mut().unwrap(),
            )
            .unwrap();
            let want: Vec<usize> = expert_ids(&want_attended[t])
                .into_iter()
                .map(|v| v as usize)
                .collect();
            assert_eq!(attended, want, "sparse indexer attended positions at t={t}");
        }
        assert_eq!(
            expert_ids(&want_attended[sparse_tokens - 1]),
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            "position 11 must drop the third group (tokens 8..11)"
        );
        eprintln!(
            "glm5 parity sparse indexer: 12/12 attended-position sets match; pos11 selected [0..7]"
        );

        // 5. MoE layer 3: router logits/top-8/weights + real expert rows + shared.
        let moe_x = uniform_vec(seed("moe_x_seed"), cfg.n_embd, 0.5);
        let gate_view = mat_view(&gguf, "blk.3.ffn_gate_inp.weight").unwrap();
        let mut router_logits = vec![0.0f32; cfg.moe.experts];
        matvec_view(&gate_view, 0, &moe_x, &mut router_logits).unwrap();
        assert_close(
            "moe.router_logits",
            &router_logits,
            &f32s(&expected["moe"]["router_logits"]),
        );
        let bias = weights.router_bias[3].as_ref().unwrap();
        let (top_idx, top_w) = moe_route(
            &router_logits,
            bias,
            cfg.moe.used,
            cfg.moe.scale,
            cfg.moe.weights_norm,
        );
        let mut actual_pairs: Vec<(usize, f32)> =
            top_idx.iter().copied().zip(top_w.iter().copied()).collect();
        actual_pairs.sort_unstable_by_key(|(e, _)| *e);
        let want_pairs = expected["moe"]["router_pairs"].as_array().unwrap();
        assert_eq!(actual_pairs.len(), want_pairs.len());
        for (i, pair) in want_pairs.iter().enumerate() {
            let want_e = pair[0].as_u64().unwrap() as usize;
            let want_w = pair[1].as_f64().unwrap() as f32;
            assert_eq!(actual_pairs[i].0, want_e, "router pair {i} expert id");
            assert_scalar_close(
                &format!("moe.router_pair[{i}].weight"),
                actual_pairs[i].1,
                want_w,
            );
        }
        let moe_out = moe_layer(&gguf, &cfg, &weights, 3, &moe_x).unwrap();
        assert_close("moe.out", &moe_out, &f32s(&expected["moe"]["out"]));

        // 6. Dense clamped SwiGLU layer 0.
        let dense_out = dense_mlp(&gguf, &cfg, 0, &moe_x).unwrap();
        assert_close("dense.out", &dense_out, &f32s(&expected["dense"]["out"]));

        // 7. Final output RMSNorm and untied output head.
        let head_x = uniform_vec(seed("head_x_seed"), cfg.n_embd, 0.5);
        let mut head_in = vec![0.0f32; cfg.n_embd];
        rms_norm(&head_x, &weights.output_norm, cfg.rms_eps, &mut head_in);
        assert_close("head.norm", &head_in, &f32s(&expected["head"]["norm_in"]));
        let view = mat_view(&gguf, "output.weight").unwrap();
        let mut logits = vec![0.0f32; cfg.n_vocab];
        matvec_view(&view, 0, &head_in, &mut logits).unwrap();
        let want_top = expected["head"]["top20"].as_array().unwrap();
        let mut actual_top = top_k_indices(&logits, want_top.len());
        let actual_ids: Vec<u32> = actual_top.iter().map(|&i| i as u32).collect();
        let want_ids: Vec<u32> = want_top
            .iter()
            .map(|pair| pair[0].as_u64().unwrap() as u32)
            .collect();
        assert_eq!(actual_ids, want_ids, "head top-20 token ids");
        let actual_top_logits: Vec<f32> = actual_top.iter().map(|&i| logits[i]).collect();
        let want_top_logits: Vec<f32> = want_top
            .iter()
            .map(|pair| pair[1].as_f64().unwrap() as f32)
            .collect();
        assert_close("head.top20_logits", &actual_top_logits, &want_top_logits);
        actual_top.clear();
        let samples = expected["head"]["samples"].as_array().unwrap();
        let want_sample_logits: Vec<f32> = samples
            .iter()
            .map(|pair| pair[1].as_f64().unwrap() as f32)
            .collect();
        let actual_sample_logits: Vec<f32> = samples
            .iter()
            .map(|pair| logits[pair[0].as_u64().unwrap() as usize])
            .collect();
        assert_close(
            "head.sampled_logits",
            &actual_sample_logits,
            &want_sample_logits,
        );
    }
}
