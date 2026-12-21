//! CPU forward pass for the MiMo-V2.6-Flash (`mimo2`) architecture.

use std::sync::Arc;

use loki_gguf::{quant::dequantize_row, GgufFile};

use crate::config::KvCacheType;
use crate::forward::{mat_view, matvec_view};
use crate::mimo2::config::Mimo2Config;
use crate::mimo2::ops::{
    apply_rope_partial, attention_head, moe_route, rms_norm, rope_inv_freq, sliding_window_start,
    swiglu,
};
use crate::mimo2::state::SlotState;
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

struct RunnerWeights {
    attn_norm: Vec<Vec<f32>>,
    ffn_norm: Vec<Vec<f32>>,
    output_norm: Vec<f32>,
    sinks: Vec<Option<Vec<f32>>>,
    router_bias: Vec<Option<Vec<f32>>>,
    /// NextN/MTP glue norms (validated and loaded, not executed by the
    /// text-only CPU runner).
    nextn_enorm: Vec<Option<Vec<f32>>>,
    nextn_hnorm: Vec<Option<Vec<f32>>>,
    layer_output_norm: Vec<Option<Vec<f32>>>,
}

impl RunnerWeights {
    fn load(gguf: &GgufFile, cfg: &Mimo2Config) -> Result<Self, EngineError> {
        let hidden = cfg.n_embd;
        let mut attn_norm = Vec::with_capacity(cfg.block_count);
        let mut ffn_norm = Vec::with_capacity(cfg.block_count);
        let mut sinks = Vec::with_capacity(cfg.block_count);
        let mut router_bias = Vec::with_capacity(cfg.block_count);
        let mut nextn_enorm = Vec::with_capacity(cfg.block_count);
        let mut nextn_hnorm = Vec::with_capacity(cfg.block_count);
        let mut layer_output_norm = Vec::with_capacity(cfg.block_count);
        for layer in 0..cfg.block_count {
            let p = format!("blk.{layer}.");
            attn_norm.push(read_vec(gguf, &format!("{p}attn_norm.weight"), hidden)?);
            ffn_norm.push(read_vec(gguf, &format!("{p}ffn_norm.weight"), hidden)?);
            if cfg.is_swa(layer) {
                sinks.push(Some(read_vec(
                    gguf,
                    &format!("{p}attn_sinks.weight"),
                    cfg.n_head,
                )?));
            } else {
                sinks.push(None);
            }
            if cfg.is_moe(layer) {
                router_bias.push(Some(read_vec(
                    gguf,
                    &format!("{p}exp_probs_b.bias"),
                    cfg.n_expert,
                )?));
            } else {
                router_bias.push(None);
            }
            if cfg.is_nextn(layer) {
                nextn_enorm.push(Some(read_vec(
                    gguf,
                    &format!("{p}nextn.enorm.weight"),
                    hidden,
                )?));
                nextn_hnorm.push(Some(read_vec(
                    gguf,
                    &format!("{p}nextn.hnorm.weight"),
                    hidden,
                )?));
                layer_output_norm.push(Some(read_vec(
                    gguf,
                    &format!("{p}layer_output_norm.weight"),
                    hidden,
                )?));
            } else {
                nextn_enorm.push(None);
                nextn_hnorm.push(None);
                layer_output_norm.push(None);
            }
        }
        let output_norm = read_vec(gguf, "output_norm.weight", hidden)?;
        Ok(Self {
            attn_norm,
            ffn_norm,
            output_norm,
            sinks,
            router_bias,
            nextn_enorm,
            nextn_hnorm,
            layer_output_norm,
        })
    }
}

/// CPU runner for one sequence slot of the MiMo-V2.6-Flash model.
pub struct Mimo2Runner {
    gguf: Arc<GgufFile>,
    cfg: Mimo2Config,
    capacity: usize,
    pos: usize,
    tokens: Vec<u32>,
    state: SlotState,
    logits: Vec<f32>,
    weights: RunnerWeights,
    inv_freq_full: Vec<f32>,
    inv_freq_swa: Vec<f32>,
}

impl Mimo2Runner {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: Mimo2Config,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "mimo2 context capacity must be positive".into(),
            ));
        }
        if cfg.text_layers > cfg.block_count
            || cfg.layer_kinds.len() < cfg.block_count
            || cfg.moe_layers.len() < cfg.block_count
        {
            return Err(EngineError::Inference(
                "mimo2 config block schedule is inconsistent".into(),
            ));
        }
        let weights = RunnerWeights::load(&gguf, &cfg)?;
        let inv_freq_full = rope_inv_freq(cfg.rope_theta, cfg.rope_dim);
        let inv_freq_swa = rope_inv_freq(cfg.rope_theta_swa, cfg.rope_dim);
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
            inv_freq_full,
            inv_freq_swa,
        })
    }

    pub fn reset(&mut self) {
        self.state.reset();
        self.pos = 0;
        self.tokens.clear();
    }

    /// Rewind to a previous position by replaying the retained token prefix.
    ///
    /// Returns an error when `pos` exceeds the current position or when a
    /// replay step fails; on a replay failure the runner is left reset at
    /// position 0 so callers never observe partially rewound state.
    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Inference(format!(
                "mimo2 rewind position {pos} exceeds current position {}",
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
                    "mimo2 rewind prefix of {pos} tokens is unavailable"
                ))
            })?
            .to_vec();
        self.reset();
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

    pub fn config(&self) -> &Mimo2Config {
        &self.cfg
    }

    /// Norm vectors of one NextN/MTP block (`enorm`, `hnorm`,
    /// `layer_output_norm`) for the deferred MTP phase; `None` for text
    /// layers. These tensors are validated and loaded but never executed by
    /// the text-only CPU runner.
    pub fn nextn_norm_weights(&self, layer: usize) -> Option<(&[f32], &[f32], &[f32])> {
        if !self.cfg.is_nextn(layer) {
            return None;
        }
        let e = self.weights.nextn_enorm.get(layer)?.as_deref()?;
        let h = self.weights.nextn_hnorm.get(layer)?.as_deref()?;
        let o = self.weights.layer_output_norm.get(layer)?.as_deref()?;
        Some((e, h, o))
    }

    /// Legacy snapshot trait label. Snapshots are unsupported for `mimo2`;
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
                "mimo2 position mismatch: expected {pos}, runner is at {}",
                self.pos
            )));
        }
        self.forward_inner(token, pos, true)?;
        Ok(&self.logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "mimo2 position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(EngineError::Inference(
                    "mimo2 prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("mimo2 position overflow".into()))?;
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
                "mimo2 position mismatch: expected {pos}, runner is at {}",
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
        let state = &mut self.state;
        let hidden = cfg.n_embd;
        let n_head = cfg.n_head;
        let hd = cfg.head_dim;
        let vhd = cfg.v_head_dim;

        let mut h = vec![0.0f32; hidden];
        {
            let view = mat_view(&gguf, "token_embd.weight")?;
            if view.cols != hidden {
                return Err(EngineError::Inference(format!(
                    "token_embd.weight has {} columns, expected {hidden}",
                    view.cols
                )));
            }
            let start = (token as usize)
                .checked_mul(view.row_bytes)
                .ok_or_else(|| EngineError::Inference("embedding row offset overflow".into()))?;
            let row = view
                .bytes
                .get(start..start + view.row_bytes)
                .ok_or_else(|| EngineError::Inference("embedding row out of range".into()))?;
            dequantize_row(view.ty, row, &mut h)?;
        }

        for layer in 0..cfg.text_layers {
            let p = format!("blk.{layer}.");
            // Attention block: pre-attention RMSNorm, fused QKV projection.
            let mut normed = vec![0.0f32; hidden];
            rms_norm(&h, &weights.attn_norm[layer], cfg.rms_eps, &mut normed);
            let qkv_rows = cfg.qkv_rows(layer);
            let mut qkv = vec![0.0f32; qkv_rows];
            mv(&gguf, &format!("{p}attn_qkv.weight"), 0, &normed, &mut qkv)?;

            let (q_rows, k_rows, v_rows) = cfg.qkv_layout(layer);
            let kv_heads = cfg.kv_heads(layer);
            let inv_freq = if cfg.is_swa(layer) {
                &self.inv_freq_swa
            } else {
                &self.inv_freq_full
            };
            {
                let q = &mut qkv[..q_rows];
                for h_idx in 0..n_head {
                    apply_rope_partial(&mut q[h_idx * hd..(h_idx + 1) * hd], hd, pos, inv_freq);
                }
            }
            {
                let k = &mut qkv[q_rows..q_rows + k_rows];
                for kh in 0..kv_heads {
                    apply_rope_partial(&mut k[kh * hd..(kh + 1) * hd], hd, pos, inv_freq);
                }
            }
            {
                let v = &mut qkv[q_rows + k_rows..q_rows + k_rows + v_rows];
                for x in v.iter_mut() {
                    *x *= cfg.value_scale;
                }
            }

            let k_slice = &qkv[q_rows..q_rows + k_rows];
            let v_slice = &qkv[q_rows + k_rows..q_rows + k_rows + v_rows];
            let is_swa = cfg.is_swa(layer);
            let span = cfg.swa_span;
            let window_start = if is_swa {
                sliding_window_start(pos, cfg.swa_prev)
            } else {
                0
            };
            let positions: Vec<usize> = (window_start..=pos).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            let group = n_head / kv_heads;
            let mut attn_out = vec![0.0f32; n_head * vhd];

            if is_swa {
                let st = state.swa[layer].as_mut().ok_or_else(|| {
                    EngineError::Inference(format!("mimo2: missing SWA state for layer {layer}"))
                })?;
                if span == 0 {
                    return Err(EngineError::Inference(
                        "mimo2: sliding-window span must be positive".into(),
                    ));
                }
                st.store(pos, span, k_slice, v_slice);
                let k_cache: &[f32] = &st.k;
                let v_cache: &[f32] = &st.v;
                let sinks = weights.sinks[layer].as_deref();
                for h_idx in 0..n_head {
                    let kvh = h_idx / group;
                    let qh = &qkv[h_idx * hd..(h_idx + 1) * hd];
                    let sink = sinks.map(|s| s[h_idx]);
                    let k_off = kvh * hd;
                    let v_off = kvh * vhd;
                    let out_h = &mut attn_out[h_idx * vhd..(h_idx + 1) * vhd];
                    attention_head(
                        qh,
                        &positions,
                        scale,
                        sink,
                        |j| {
                            let base = (j % span) * k_rows + k_off;
                            &k_cache[base..base + hd]
                        },
                        |j| {
                            let base = (j % span) * v_rows + v_off;
                            &v_cache[base..base + vhd]
                        },
                        out_h,
                    );
                }
            } else {
                let st = state.full[layer].as_mut().ok_or_else(|| {
                    EngineError::Inference(format!(
                        "mimo2: missing full-attention state for layer {layer}"
                    ))
                })?;
                st.store(pos, k_slice, v_slice)?;
                let k_cache: &[f32] = &st.k;
                let v_cache: &[f32] = &st.v;
                for h_idx in 0..n_head {
                    let kvh = h_idx / group;
                    let qh = &qkv[h_idx * hd..(h_idx + 1) * hd];
                    let k_off = kvh * hd;
                    let v_off = kvh * vhd;
                    let out_h = &mut attn_out[h_idx * vhd..(h_idx + 1) * vhd];
                    attention_head(
                        qh,
                        &positions,
                        scale,
                        None,
                        |j| {
                            let base = j * k_rows + k_off;
                            &k_cache[base..base + hd]
                        },
                        |j| {
                            let base = j * v_rows + v_off;
                            &v_cache[base..base + vhd]
                        },
                        out_h,
                    );
                }
            }
            let mut proj = vec![0.0f32; hidden];
            mv(
                &gguf,
                &format!("{p}attn_output.weight"),
                0,
                &attn_out,
                &mut proj,
            )?;
            for i in 0..hidden {
                h[i] += proj[i];
            }

            // Feed-forward block: pre-FFN RMSNorm, dense MLP or routed MoE.
            let mut normed2 = vec![0.0f32; hidden];
            rms_norm(&h, &weights.ffn_norm[layer], cfg.rms_eps, &mut normed2);
            if cfg.is_moe(layer) {
                let mut logits = vec![0.0f32; cfg.n_expert];
                mv(
                    &gguf,
                    &format!("{p}ffn_gate_inp.weight"),
                    0,
                    &normed2,
                    &mut logits,
                )?;
                let bias = weights.router_bias[layer].as_deref().ok_or_else(|| {
                    EngineError::Inference(format!("mimo2: missing router bias for layer {layer}"))
                })?;
                let mut top_idx = vec![0usize; cfg.n_expert_used];
                let mut top_w = vec![0.0f32; cfg.n_expert_used];
                moe_route(&logits, bias, cfg.n_expert_used, &mut top_idx, &mut top_w);
                let ff = cfg.n_ff_expert;
                let mut gate = vec![0.0f32; ff];
                let mut up = vec![0.0f32; ff];
                let mut act = vec![0.0f32; ff];
                let mut down = vec![0.0f32; hidden];
                for (rank, &expert) in top_idx.iter().enumerate() {
                    mv(
                        &gguf,
                        &format!("{p}ffn_gate_exps.weight"),
                        expert * ff,
                        &normed2,
                        &mut gate,
                    )?;
                    mv(
                        &gguf,
                        &format!("{p}ffn_up_exps.weight"),
                        expert * ff,
                        &normed2,
                        &mut up,
                    )?;
                    swiglu(&gate, &up, &mut act);
                    mv(
                        &gguf,
                        &format!("{p}ffn_down_exps.weight"),
                        expert * hidden,
                        &act,
                        &mut down,
                    )?;
                    let w = top_w[rank];
                    for i in 0..hidden {
                        h[i] += w * down[i];
                    }
                }
            } else {
                let ff = cfg.n_ff_dense;
                let mut gate = vec![0.0f32; ff];
                let mut up = vec![0.0f32; ff];
                let mut act = vec![0.0f32; ff];
                mv(
                    &gguf,
                    &format!("{p}ffn_gate.weight"),
                    0,
                    &normed2,
                    &mut gate,
                )?;
                mv(&gguf, &format!("{p}ffn_up.weight"), 0, &normed2, &mut up)?;
                swiglu(&gate, &up, &mut act);
                let mut down = vec![0.0f32; hidden];
                mv(&gguf, &format!("{p}ffn_down.weight"), 0, &act, &mut down)?;
                for i in 0..hidden {
                    h[i] += down[i];
                }
            }
        }

        let mut head_in = vec![0.0f32; hidden];
        rms_norm(&h, &weights.output_norm, cfg.rms_eps, &mut head_in);
        if need_logits {
            let view = mat_view(&gguf, "output.weight")?;
            matvec_view(&view, 0, &head_in, &mut self.logits)?;
        }
        self.pos = pos + 1;
        self.tokens.push(token);
        Ok(())
    }
}
