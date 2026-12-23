//! CPU forward pass for MiniMax-M3.1-Flash (`minimaxm31_sakura`).

use std::sync::Arc;

use loki_gguf::{GgmlType, GgufFile};

use crate::config::KvCacheType;
use crate::cpu_moe::matmul_batch_exact_view;
use crate::forward::{mat_view, mat_view_from_bytes, matvec_view};
use crate::minimaxm3::cache::{ExpertCache, ExpertCacheStats};
use crate::minimaxm3::config::MinimaxM3Config;
use crate::minimaxm3::ops::{
    msa_attention, partial_rope_inplace, rms_norm, rms_norm_heads_inplace, rms_norm_inplace,
    rope_inv_freq, route_moe, select_blocks, swiglu_oai_value,
};
use crate::minimaxm3::state::{state_bytes, SlotState};
use crate::EngineError;

/// Tokens processed per prefill chunk.
pub const PREFILL_CHUNK: usize = 32;

struct LayerNorms {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
}

#[derive(Clone, Copy)]
struct ExpertTypes {
    gate: GgmlType,
    up: GgmlType,
    down: GgmlType,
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

/// Loaded model-wide MiniMax-M3 CPU state shared by all sequence slots.
pub struct MinimaxM3Model {
    gguf: Arc<GgufFile>,
    cfg: MinimaxM3Config,
    expert_cache: Arc<ExpertCache>,
    layer_norms: Vec<LayerNorms>,
    router_bias: Vec<Option<Vec<f32>>>,
    output_norm: Vec<f32>,
    expert_types: Vec<Option<ExpertTypes>>,
    inv_freq: Vec<f32>,
}

impl MinimaxM3Model {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: MinimaxM3Config,
        cache_mib: u64,
    ) -> Result<Self, EngineError> {
        if cache_mib > crate::minimaxm3::config::MAX_EXPERT_CACHE_MIB {
            return Err(EngineError::UnsupportedFeature(format!(
                "minimaxm3 expert cache budget {cache_mib} MiB exceeds the supported maximum {} MiB",
                crate::minimaxm3::config::MAX_EXPERT_CACHE_MIB
            )));
        }
        let expert_cache = Arc::new(ExpertCache::new(&gguf, &cfg, cache_mib)?);
        let hidden = cfg.n_embd;
        let mut layer_norms = Vec::with_capacity(cfg.n_layer);
        let mut router_bias = Vec::with_capacity(cfg.n_layer);
        let mut expert_types = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            let base = format!("blk.{layer}.");
            layer_norms.push(LayerNorms {
                attn_norm: read_vec(&gguf, &format!("{base}attn_norm.weight"), hidden)?,
                ffn_norm: read_vec(&gguf, &format!("{base}ffn_norm.weight"), hidden)?,
                q_norm: read_vec(&gguf, &format!("{base}attn_q_norm.weight"), cfg.head_dim)?,
                k_norm: read_vec(&gguf, &format!("{base}attn_k_norm.weight"), cfg.head_dim)?,
                idx_q_norm: read_vec(
                    &gguf,
                    &format!("{base}indexer.q_norm.weight"),
                    cfg.indexer_head_dim,
                )?,
                idx_k_norm: read_vec(
                    &gguf,
                    &format!("{base}indexer.k_norm.weight"),
                    cfg.indexer_head_dim,
                )?,
            });
            if cfg.is_dense_layer(layer) {
                router_bias.push(None);
                expert_types.push(None);
            } else {
                router_bias.push(Some(read_vec(
                    &gguf,
                    &format!("{base}exp_probs_b.bias"),
                    cfg.n_expert,
                )?));
                let gate = gguf
                    .tensor(&format!("{base}ffn_gate_exps.weight"))
                    .ok_or_else(|| {
                        EngineError::MissingTensor(format!("{base}ffn_gate_exps.weight"))
                    })?
                    .ty;
                let up = gguf
                    .tensor(&format!("{base}ffn_up_exps.weight"))
                    .ok_or_else(|| EngineError::MissingTensor(format!("{base}ffn_up_exps.weight")))?
                    .ty;
                let down = gguf
                    .tensor(&format!("{base}ffn_down_exps.weight"))
                    .ok_or_else(|| {
                        EngineError::MissingTensor(format!("{base}ffn_down_exps.weight"))
                    })?
                    .ty;
                expert_types.push(Some(ExpertTypes { gate, up, down }));
            }
        }
        let output_norm = read_vec(&gguf, "output_norm.weight", hidden)?;
        let inv_freq = rope_inv_freq(cfg.rope_theta, cfg.rope_dim);
        Ok(Self {
            gguf,
            cfg,
            expert_cache,
            layer_norms,
            router_bias,
            output_norm,
            expert_types,
            inv_freq,
        })
    }

    pub fn config(&self) -> &MinimaxM3Config {
        &self.cfg
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn expert_cache(&self) -> &Arc<ExpertCache> {
        &self.expert_cache
    }

    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.expert_cache.stats()
    }
}

fn matmul_by_name(
    gguf: &GgufFile,
    name: &str,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
) -> Result<(), EngineError> {
    let view = mat_view(gguf, name)?;
    let expected = batch
        .checked_mul(view.rows)
        .ok_or_else(|| EngineError::Inference(format!("'{name}': output size overflow")))?;
    if out.len() != expected {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' batch matmul output has {} values, expected {expected}",
            out.len()
        )));
    }
    matmul_batch_exact_view(&view, 0, x, batch, out)
}

fn swiglu_rows_in_place(gate: &mut [f32], up: &[f32], width: usize) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len() % width, 0);
    for ((g_slot, &u), _) in gate.iter_mut().zip(up.iter()).zip(0..) {
        let g = *g_slot;
        *g_slot = swiglu_oai_value(g, u);
    }
}

struct Scratch {
    blocks: Vec<Vec<usize>>,
    route_idx: Vec<usize>,
    route_w: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn forward_chunk(
    model: &MinimaxM3Model,
    state: &mut SlotState,
    logits_out: &mut Vec<f32>,
    capacity: usize,
    tokens: &[u32],
    start_pos: usize,
    need_logits: bool,
    all_logits: bool,
) -> Result<(), EngineError> {
    let cfg = &model.cfg;
    let gguf = &model.gguf;
    let t_len = tokens.len();
    if t_len == 0 {
        return Ok(());
    }
    if start_pos != state.pos {
        return Err(EngineError::Inference(format!(
            "minimaxm3 position mismatch: expected {start_pos}, runner is at {}",
            state.pos
        )));
    }
    let end = start_pos
        .checked_add(t_len)
        .ok_or_else(|| EngineError::Inference("minimaxm3 position overflow".into()))?;
    if end > capacity {
        return Err(EngineError::ContextLengthExceeded {
            needed: end,
            capacity,
        });
    }
    for &token in tokens {
        if token as usize >= cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
    }
    let hidden = cfg.n_embd;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let idx_q_dim = cfg.indexer_q_dim();
    let idx_dim = cfg.indexer_head_dim;
    let hd = cfg.head_dim;
    let eps = cfg.rms_eps;
    let mut scratch = Scratch {
        blocks: vec![Vec::new(); cfg.indexer_heads],
        route_idx: vec![0; cfg.n_expert_used],
        route_w: vec![0.0; cfg.n_expert_used],
    };

    let work = (|| -> Result<(), EngineError> {
        // 1. Embedding rows.
        let mut x = vec![0.0f32; t_len * hidden];
        for (i, &token) in tokens.iter().enumerate() {
            let row = gguf.tensor_row_f32("token_embd.weight", token as usize)?;
            if row.len() != hidden {
                return Err(EngineError::Inference(format!(
                    "token_embd.weight row has {} values, expected {hidden}",
                    row.len()
                )));
            }
            x[i * hidden..(i + 1) * hidden].copy_from_slice(&row);
        }

        for layer in 0..cfg.n_layer {
            let base = format!("blk.{layer}.");
            let norms = &model.layer_norms[layer];
            // Attn norm.
            let mut hn = vec![0.0f32; t_len * hidden];
            for t in 0..t_len {
                rms_norm(
                    &x[t * hidden..(t + 1) * hidden],
                    &norms.attn_norm,
                    eps,
                    &mut hn[t * hidden..(t + 1) * hidden],
                );
            }
            // Batched projections.
            let mut q = vec![0.0f32; t_len * q_dim];
            let mut k = vec![0.0f32; t_len * kv_dim];
            let mut v = vec![0.0f32; t_len * kv_dim];
            let mut iq = vec![0.0f32; t_len * idx_q_dim];
            let mut ik = vec![0.0f32; t_len * idx_dim];
            matmul_by_name(gguf, &format!("{base}attn_q.weight"), &hn, t_len, &mut q)?;
            matmul_by_name(gguf, &format!("{base}attn_k.weight"), &hn, t_len, &mut k)?;
            matmul_by_name(gguf, &format!("{base}attn_v.weight"), &hn, t_len, &mut v)?;
            matmul_by_name(
                gguf,
                &format!("{base}indexer.q_proj.weight"),
                &hn,
                t_len,
                &mut iq,
            )?;
            matmul_by_name(
                gguf,
                &format!("{base}indexer.k_proj.weight"),
                &hn,
                t_len,
                &mut ik,
            )?;

            let layer_state = &mut state.layers[layer];
            // Per-token Q/K/qk norms, partial RoPE, and cache stores.
            for t in 0..t_len {
                let pos = start_pos + t;
                let q_row = &mut q[t * q_dim..(t + 1) * q_dim];
                rms_norm_heads_inplace(q_row, &norms.q_norm, eps, hd);
                partial_rope_inplace(q_row, pos, cfg.rope_dim, hd, &model.inv_freq);
                let k_row = &mut k[t * kv_dim..(t + 1) * kv_dim];
                rms_norm_heads_inplace(k_row, &norms.k_norm, eps, hd);
                partial_rope_inplace(k_row, pos, cfg.rope_dim, hd, &model.inv_freq);
                for h in 0..cfg.n_head_kv {
                    let k_slice = &k[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd];
                    let v_slice = &v[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd];
                    layer_state.store_k(pos, h, k_slice, cfg);
                    layer_state.store_v(pos, h, v_slice, cfg);
                }
                let iq_row = &mut iq[t * idx_q_dim..(t + 1) * idx_q_dim];
                rms_norm_heads_inplace(iq_row, &norms.idx_q_norm, eps, idx_dim);
                partial_rope_inplace(iq_row, pos, cfg.rope_dim, idx_dim, &model.inv_freq);
                let ik_row = &mut ik[t * idx_dim..(t + 1) * idx_dim];
                rms_norm_inplace(ik_row, &norms.idx_k_norm, eps);
                partial_rope_inplace(ik_row, pos, cfg.rope_dim, idx_dim, &model.inv_freq);
                layer_state.store_idx_k(pos, ik_row, cfg);
            }
            // MSA indexed attention per token.
            let mut attn_out = vec![0.0f32; t_len * q_dim];
            for t in 0..t_len {
                let pos = start_pos + t;
                let idx_visible = &layer_state.idx_k[..(pos + 1) * idx_dim];
                select_blocks(
                    &iq[t * idx_q_dim..(t + 1) * idx_q_dim],
                    idx_visible,
                    pos,
                    cfg,
                    &mut scratch.blocks,
                )?;
                msa_attention(
                    &q[t * q_dim..(t + 1) * q_dim],
                    pos,
                    layer_state,
                    &scratch.blocks,
                    cfg,
                    &mut attn_out[t * q_dim..(t + 1) * q_dim],
                )?;
            }
            let mut ao = vec![0.0f32; t_len * hidden];
            matmul_by_name(
                gguf,
                &format!("{base}attn_output.weight"),
                &attn_out,
                t_len,
                &mut ao,
            )?;
            for (dst, &add) in x.iter_mut().zip(ao.iter()) {
                *dst += add;
            }

            // FFN norm.
            let mut h2 = vec![0.0f32; t_len * hidden];
            for t in 0..t_len {
                rms_norm(
                    &x[t * hidden..(t + 1) * hidden],
                    &norms.ffn_norm,
                    eps,
                    &mut h2[t * hidden..(t + 1) * hidden],
                );
            }

            if cfg.is_dense_layer(layer) {
                let ff = cfg.n_ff;
                let mut gate = vec![0.0f32; t_len * ff];
                let mut up = vec![0.0f32; t_len * ff];
                matmul_by_name(
                    gguf,
                    &format!("{base}ffn_gate.weight"),
                    &h2,
                    t_len,
                    &mut gate,
                )?;
                matmul_by_name(gguf, &format!("{base}ffn_up.weight"), &h2, t_len, &mut up)?;
                swiglu_rows_in_place(&mut gate, &up, ff);
                let mut down = vec![0.0f32; t_len * hidden];
                matmul_by_name(
                    gguf,
                    &format!("{base}ffn_down.weight"),
                    &gate,
                    t_len,
                    &mut down,
                )?;
                for (dst, &add) in x.iter_mut().zip(down.iter()) {
                    *dst += add;
                }
            } else {
                let ne = cfg.n_expert;
                let ff_exp = cfg.n_ff_expert;
                let topk = cfg.n_expert_used;
                let mut router = vec![0.0f32; t_len * ne];
                matmul_by_name(
                    gguf,
                    &format!("{base}ffn_gate_inp.weight"),
                    &h2,
                    t_len,
                    &mut router,
                )?;
                let bias = model.router_bias[layer].as_ref().ok_or_else(|| {
                    EngineError::Inference(format!("missing router bias for layer {layer}"))
                })?;
                let mut pairs: Vec<(usize, usize, f32)> = Vec::with_capacity(t_len * topk);
                for t in 0..t_len {
                    route_moe(
                        &router[t * ne..(t + 1) * ne],
                        bias,
                        topk,
                        cfg.expert_weights_scale,
                        &mut scratch.route_idx,
                        &mut scratch.route_w,
                    )?;
                    for r in 0..topk {
                        pairs.push((scratch.route_idx[r], t, scratch.route_w[r]));
                    }
                }
                pairs.sort_by_key(|&(expert, token, _)| (expert, token));

                // Shared expert (one expert, unscaled).
                let mut shared_gate = vec![0.0f32; t_len * ff_exp];
                let mut shared_up = vec![0.0f32; t_len * ff_exp];
                matmul_by_name(
                    gguf,
                    &format!("{base}ffn_gate_shexp.weight"),
                    &h2,
                    t_len,
                    &mut shared_gate,
                )?;
                matmul_by_name(
                    gguf,
                    &format!("{base}ffn_up_shexp.weight"),
                    &h2,
                    t_len,
                    &mut shared_up,
                )?;
                swiglu_rows_in_place(&mut shared_gate, &shared_up, ff_exp);
                let mut shared_out = vec![0.0f32; t_len * hidden];
                matmul_by_name(
                    gguf,
                    &format!("{base}ffn_down_shexp.weight"),
                    &shared_gate,
                    t_len,
                    &mut shared_out,
                )?;

                // Routed experts grouped by ascending expert id.
                let cache = &model.expert_cache;
                let mut routed = vec![0.0f32; t_len * hidden];
                let gate_name = format!("{base}ffn_gate_exps.weight");
                let up_name = format!("{base}ffn_up_exps.weight");
                let down_name = format!("{base}ffn_down_exps.weight");
                let mut pos = 0usize;
                while pos < pairs.len() {
                    let expert = pairs[pos].0;
                    let mut end = pos + 1;
                    while end < pairs.len() && pairs[end].0 == expert {
                        end += 1;
                    }
                    let group = &pairs[pos..end];
                    let count = group.len();
                    let mut rows = vec![0.0f32; count * hidden];
                    for (p, &(_, token, _)) in group.iter().enumerate() {
                        rows[p * hidden..(p + 1) * hidden]
                            .copy_from_slice(&h2[token * hidden..(token + 1) * hidden]);
                    }
                    let mut gate_out = vec![0.0f32; count * ff_exp];
                    let mut up_out = vec![0.0f32; count * ff_exp];
                    let mut down_out = vec![0.0f32; count * hidden];
                    if cache.is_enabled() {
                        let weights = cache.get_or_load(gguf, cfg, layer, expert)?;
                        let types = model.expert_types[layer].ok_or_else(|| {
                            EngineError::Inference(format!(
                                "missing expert tensor types for layer {layer}"
                            ))
                        })?;
                        let gate_view = mat_view_from_bytes(types.gate, hidden, &weights.gate)?;
                        let up_view = mat_view_from_bytes(types.up, hidden, &weights.up)?;
                        let down_view = mat_view_from_bytes(types.down, ff_exp, &weights.down)?;
                        matmul_batch_exact_view(&gate_view, 0, &rows, count, &mut gate_out)?;
                        matmul_batch_exact_view(&up_view, 0, &rows, count, &mut up_out)?;
                        swiglu_rows_in_place(&mut gate_out, &up_out, ff_exp);
                        matmul_batch_exact_view(&down_view, 0, &gate_out, count, &mut down_out)?;
                    } else {
                        let gate_view = mat_view(gguf, &gate_name)?;
                        let up_view = mat_view(gguf, &up_name)?;
                        let down_view = mat_view(gguf, &down_name)?;
                        let gate_row = expert
                            .checked_mul(ff_exp)
                            .ok_or_else(|| EngineError::Inference("expert row overflow".into()))?;
                        let down_row = expert
                            .checked_mul(hidden)
                            .ok_or_else(|| EngineError::Inference("expert row overflow".into()))?;
                        matmul_batch_exact_view(&gate_view, gate_row, &rows, count, &mut gate_out)?;
                        matmul_batch_exact_view(&up_view, gate_row, &rows, count, &mut up_out)?;
                        swiglu_rows_in_place(&mut gate_out, &up_out, ff_exp);
                        matmul_batch_exact_view(
                            &down_view,
                            down_row,
                            &gate_out,
                            count,
                            &mut down_out,
                        )?;
                    }
                    for (p, &(_, token, weight)) in group.iter().enumerate() {
                        let src = &down_out[p * hidden..(p + 1) * hidden];
                        let dst = &mut routed[token * hidden..(token + 1) * hidden];
                        for (d, &value) in dst.iter_mut().zip(src.iter()) {
                            *d += weight * value;
                        }
                    }
                    pos = end;
                }
                for i in 0..x.len() {
                    x[i] += routed[i] + shared_out[i];
                }
            }
        }

        if need_logits {
            let view = mat_view(gguf, "output.weight")?;
            if view.rows != cfg.n_vocab {
                return Err(EngineError::Inference(format!(
                    "output.weight has {} rows, expected vocabulary {}",
                    view.rows, cfg.n_vocab
                )));
            }
            if all_logits {
                let mut normed = vec![0.0f32; t_len * hidden];
                for t in 0..t_len {
                    let src = &x[t * hidden..(t + 1) * hidden];
                    let dst = &mut normed[t * hidden..(t + 1) * hidden];
                    rms_norm(src, &model.output_norm, eps, dst);
                }
                let total = t_len.checked_mul(cfg.n_vocab).ok_or_else(|| {
                    EngineError::Inference("minimaxm3 verification logits overflow".into())
                })?;
                if logits_out.len() != total {
                    logits_out.resize(total, 0.0);
                }
                matmul_by_name(gguf, "output.weight", &normed, t_len, logits_out)?;
            } else {
                let last = &x[(t_len - 1) * hidden..t_len * hidden];
                let mut normed = vec![0.0f32; hidden];
                rms_norm(last, &model.output_norm, eps, &mut normed);
                if logits_out.len() != cfg.n_vocab {
                    logits_out.resize(cfg.n_vocab, 0.0);
                }
                matvec_view(&view, 0, &normed, logits_out)?;
            }
        }
        Ok(())
    })();

    match work {
        Ok(()) => {
            state.pos = start_pos + t_len;
            Ok(())
        }
        Err(err) => {
            // Restore the position so partial chunk state is never observed;
            // positions written before the failure are overwritten on retry.
            let _ = state.truncate(start_pos);
            Err(err)
        }
    }
}

/// CPU runner for one MiniMax-M3 sequence slot.
pub struct MinimaxM3Runner {
    model: Arc<MinimaxM3Model>,
    state: SlotState,
    capacity: usize,
    logits: Vec<f32>,
}

impl MinimaxM3Runner {
    pub fn new(model: Arc<MinimaxM3Model>, capacity: usize) -> Result<Self, EngineError> {
        let state = SlotState::new(model.config(), capacity)?;
        let logits = vec![0.0f32; model.config().n_vocab];
        Ok(Self {
            model,
            state,
            capacity,
            logits,
        })
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Rewind to an earlier position. The state is purely position-indexed, so
    /// no token replay is required.
    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        self.state.truncate(pos)
    }

    pub fn position(&self) -> usize {
        self.state.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn config(&self) -> &MinimaxM3Config {
        self.model.config()
    }

    pub fn model(&self) -> &Arc<MinimaxM3Model> {
        &self.model
    }

    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F16
    }

    pub fn kv_type_label(&self) -> &'static str {
        "f16"
    }

    pub fn kv_bytes(&self) -> usize {
        self.state_bytes_at(self.capacity)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        state_bytes(self.model.config(), capacity).unwrap_or(usize::MAX)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.model.expert_cache_stats()
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if token as usize >= self.model.config().n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "minimaxm3 position mismatch: expected {pos}, runner is at {}",
                self.state.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        forward_chunk(
            &self.model,
            &mut self.state,
            &mut self.logits,
            self.capacity,
            &[token],
            pos,
            true,
            false,
        )?;
        Ok(&self.logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "minimaxm3 position mismatch: expected {start_pos}, runner is at {}",
                self.state.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(EngineError::Inference(
                    "minimaxm3 prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("minimaxm3 position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        for (i, &token) in tokens.iter().enumerate() {
            if token as usize >= self.model.config().n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
            let _ = i;
        }
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_end = (offset + PREFILL_CHUNK).min(tokens.len());
            let want_logits = need_last_logits && chunk_end == tokens.len();
            if let Err(err) = forward_chunk(
                &self.model,
                &mut self.state,
                &mut self.logits,
                self.capacity,
                &tokens[offset..chunk_end],
                start_pos + offset,
                want_logits,
                false,
            ) {
                let _ = self.state.truncate(start_pos);
                self.state.pos = start_pos;
                return Err(err);
            }
            offset = chunk_end;
        }
        if need_last_logits {
            Ok(Some(self.logits.clone()))
        } else {
            Ok(None)
        }
    }

    /// Greedy-verification batch: feed `tokens` at `start_pos..` in one
    /// batched forward pass and return the target logits for every token
    /// position as a row-major `[tokens.len(), n_vocab]` buffer. Validation
    /// happens before any KV mutation; the runner is left at
    /// `start_pos + tokens.len()` and the caller rewinds to the accepted
    /// prefix.
    pub fn verify_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if start_pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "minimaxm3 position mismatch: expected {start_pos}, runner is at {}",
                self.state.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("minimaxm3 position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        for &token in tokens {
            if token as usize >= self.model.config().n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let n_vocab = self.model.config().n_vocab;
        let out_len = tokens
            .len()
            .checked_mul(n_vocab)
            .ok_or_else(|| EngineError::Inference("minimaxm3 verify size overflow".into()))?;
        let mut rows = vec![0.0f32; out_len];
        forward_chunk(
            &self.model,
            &mut self.state,
            &mut rows,
            self.capacity,
            tokens,
            start_pos,
            true,
            true,
        )?;
        Ok(rows)
    }
}
