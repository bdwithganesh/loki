//! CPU forward pass for the Muse-Glimmer (`muse-glimmer`) dense text model.

use std::sync::Arc;

use loki_gguf::GgufFile;

use crate::config::{join_rotary_pairs, KvCacheType};
use crate::forward::{mat_view, matvec_view};
use crate::muse_glimmer::config::MuseGlimmerConfig;
use crate::muse_glimmer::ops::{
    rms_norm_heads_inplace, rms_norm_none, rope_interleaved_inplace, rope_inv_freq,
    sigmoid_mul_inplace, softcap_logits, swiglu_inplace, window_start,
};
use crate::muse_glimmer::state::SlotState;
use crate::prompt_images::PromptImages;
use crate::qwen4exp::ops::{rms_norm, softmax_inplace};
use crate::EngineError;

fn read_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>, EngineError> {
    let values = gguf.tensor_f32(name)?;
    if values.len() != expected {
        return Err(EngineError::Inference(format!(
            "muse-glimmer: tensor '{name}' has {} values, expected {expected}",
            values.len()
        )));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::Inference(format!(
            "muse-glimmer: tensor '{name}' contains non-finite values"
        )));
    }
    Ok(values)
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffw_norm: Vec<f32>,
}

struct RunnerWeights {
    layers: Vec<LayerWeights>,
    output_norm: Vec<f32>,
}

impl RunnerWeights {
    fn load(gguf: &GgufFile, cfg: &MuseGlimmerConfig) -> Result<Self, EngineError> {
        let hidden = cfg.n_embd;
        let hd = cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            let p = format!("blk.{layer}.");
            layers.push(LayerWeights {
                attn_norm: read_vec(gguf, &format!("{p}attn_norm.weight"), hidden)?,
                attn_q_norm: read_vec(gguf, &format!("{p}attn_q_norm.weight"), hd)?,
                attn_k_norm: read_vec(gguf, &format!("{p}attn_k_norm.weight"), hd)?,
                post_attention_norm: read_vec(
                    gguf,
                    &format!("{p}post_attention_norm.weight"),
                    hidden,
                )?,
                ffn_norm: read_vec(gguf, &format!("{p}ffn_norm.weight"), hidden)?,
                post_ffw_norm: read_vec(gguf, &format!("{p}post_ffw_norm.weight"), hidden)?,
            });
        }
        let output_norm = read_vec(gguf, "output_norm.weight", hidden)?;
        Ok(Self {
            layers,
            output_norm,
        })
    }
}

/// Reusable forward scratch buffers (allocated once per slot).
struct Scratch {
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    scores: Vec<f32>,
}

impl Scratch {
    fn new(cfg: &MuseGlimmerConfig, capacity: usize) -> Self {
        Self {
            x: vec![0.0; cfg.n_embd],
            h: vec![0.0; cfg.n_embd],
            q: vec![0.0; cfg.q_dim()],
            k: vec![0.0; cfg.kv_dim()],
            v: vec![0.0; cfg.kv_dim()],
            gate: vec![0.0; cfg.q_dim()],
            attn_out: vec![0.0; cfg.q_dim()],
            proj: vec![0.0; cfg.n_embd],
            ffn_gate: vec![0.0; cfg.n_ff],
            ffn_up: vec![0.0; cfg.n_ff],
            scores: vec![0.0; capacity],
        }
    }
}

fn mv(gguf: &GgufFile, name: &str, x: &[f32], out: &mut [f32]) -> Result<(), EngineError> {
    let view = mat_view(gguf, name)?;
    matvec_view(&view, 0, x, out)
}

/// CPU runner for one sequence slot of a Muse-Glimmer model.
///
/// `new` executes every layer (the unchanged CPU path). `new_range` builds a
/// CPU tail owning only layers `start_layer..n_layer` for a GPU-prefix hybrid
/// runner; it advances in lockstep with the GPU tier and reads the hidden
/// residual stream through [`Self::forward_from_hidden`].
pub struct MuseGlimmerRunner {
    gguf: Arc<GgufFile>,
    cfg: MuseGlimmerConfig,
    capacity: usize,
    start_layer: usize,
    state: SlotState,
    logits: Vec<f32>,
    inv_freq: Vec<f32>,
    weights: RunnerWeights,
    scratch: Scratch,
    /// Image rows of the current prompt.
    images: PromptImages,
}

impl MuseGlimmerRunner {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: MuseGlimmerConfig,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        Self::new_range(gguf, cfg, capacity, 0)
    }

    /// Build a runner for layers `start_layer..n_layer`. `start_layer == 0`
    /// is the full CPU runner (identical to [`Self::new`]); a positive value
    /// is the CPU tail of a hybrid runner.
    pub fn new_range(
        gguf: Arc<GgufFile>,
        cfg: MuseGlimmerConfig,
        capacity: usize,
        start_layer: usize,
    ) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "muse-glimmer context capacity must be positive".into(),
            ));
        }
        if start_layer > cfg.n_layer {
            return Err(EngineError::Inference(format!(
                "muse-glimmer CPU tail start layer {start_layer} exceeds layer count {}",
                cfg.n_layer
            )));
        }
        cfg.validate_tensors(&gguf)?;
        let weights = RunnerWeights::load(&gguf, &cfg)?;
        let inv_freq = rope_inv_freq(cfg.rope_theta, cfg.rope_dim);
        let logits = vec![0.0f32; cfg.n_vocab];
        let state = SlotState::try_new_range(&cfg, capacity, start_layer, cfg.n_layer)?;
        let scratch = Scratch::new(&cfg, capacity);
        Ok(Self {
            gguf,
            cfg,
            capacity,
            start_layer,
            state,
            logits,
            inv_freq,
            weights,
            scratch,
            images: PromptImages::default(),
        })
    }

    pub fn reset(&mut self) {
        self.state.reset();
        self.images = PromptImages::default();
    }

    /// Check whether a rewind to `pos` is accepted without mutating state.
    pub(crate) fn check_rewind(&self, pos: usize) -> Result<(), EngineError> {
        self.state.check_rewind(pos)
    }

    /// Rewind to `pos`, retaining the KV cache. Full-attention layers keep all
    /// positions; sliding layers refuse rewinds older than their retained ring
    /// (`UnsupportedFeature`). On error the position is unchanged.
    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        self.state.rewind(pos)?;
        self.images.truncate(pos);
        Ok(())
    }

    pub fn position(&self) -> usize {
        self.state.pos
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Make room for `capacity` positions, keeping the current sequence.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity == self.capacity || capacity < self.state.pos {
            return Ok(());
        }
        let more = self
            .state_bytes_at(capacity)
            .saturating_sub(self.state_bytes_at(self.capacity));
        crate::context::require_host_memory(more as u64)?;
        // While shrinking, some layers may already be small.
        self.capacity = self.capacity.min(capacity);
        self.state.resize(&self.cfg, capacity)?;
        self.scratch.scores = vec![0.0; capacity];
        self.capacity = capacity;
        Ok(())
    }

    pub fn config(&self) -> &MuseGlimmerConfig {
        &self.cfg
    }

    /// Legacy snapshot trait label. Snapshots are unsupported for
    /// `muse-glimmer`; the actual KV cache is stored and reported as `f32`
    /// (see [`Self::kv_type_label`]).
    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F16
    }

    /// Actual KV-cache element type reported to callers and `/props`.
    pub fn kv_type_label(&self) -> &'static str {
        "f32"
    }

    pub fn kv_bytes(&self) -> usize {
        SlotState::byte_size_range(&self.cfg, self.capacity, self.start_layer, self.cfg.n_layer)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        SlotState::byte_size_range(&self.cfg, capacity, self.start_layer, self.cfg.n_layer)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        if pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "muse-glimmer position mismatch: expected {pos}, runner is at {}",
                self.state.pos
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
        if start_pos != 0 || self.state.pos != 0 {
            return Err(EngineError::Inference(
                "muse-glimmer images need a prompt that starts at position 0".into(),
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
        if start_pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "muse-glimmer position mismatch: expected {start_pos}, runner is at {}",
                self.state.pos
            )));
        }
        if tokens.is_empty() {
            if need_last_logits {
                return Err(EngineError::Inference(
                    "muse-glimmer prefill of zero tokens cannot produce logits".into(),
                ));
            }
            return Ok(None);
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("muse-glimmer position overflow".into()))?;
        if end > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        // Validate the whole batch before mutating any KV state so an invalid
        // mid-batch token leaves the runner position and cache untouched.
        for &token in tokens {
            if token as usize >= self.cfg.n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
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
        if start_pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "muse-glimmer position mismatch: expected {start_pos}, runner is at {}",
                self.state.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("muse-glimmer position overflow".into()))?;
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
            .ok_or_else(|| EngineError::Inference("muse-glimmer verify size overflow".into()))?;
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
        if pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "muse-glimmer position mismatch: expected {pos}, runner is at {}",
                self.state.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        let gguf = Arc::clone(&self.gguf);
        // Embedding lookup followed by a weightless RMS norm (no gain).
        let embed = gguf
            .tensor_row_f32("token_embd.weight", token as usize)
            .map_err(|e| {
                EngineError::Inference(format!(
                    "muse-glimmer: embedding lookup for token {token} failed: {e}"
                ))
            })?;
        if embed.len() != self.cfg.n_embd {
            return Err(EngineError::Inference(format!(
                "muse-glimmer: embedding row has {} values, expected {}",
                embed.len(),
                self.cfg.n_embd
            )));
        }
        let embed = self.images.row(pos).unwrap_or(&embed);
        rms_norm_none(embed, self.cfg.rms_eps, &mut self.scratch.x);
        self.run_layers_from_x(pos, need_logits)?;
        Ok(())
    }

    /// Execute the CPU-tail layers starting from a pre-computed residual
    /// stream (the GPU prefix output in a hybrid runner). The runner must be
    /// positioned at `pos`; on success the position advances to `pos + 1`.
    pub(crate) fn forward_from_hidden(
        &mut self,
        hidden: &[f32],
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        if hidden.len() != self.cfg.n_embd {
            return Err(EngineError::Inference(format!(
                "muse-glimmer: hidden input has {} values, expected {}",
                hidden.len(),
                self.cfg.n_embd
            )));
        }
        if pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "muse-glimmer position mismatch: expected {pos}, runner is at {}",
                self.state.pos
            )));
        }
        if pos >= self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.capacity,
            });
        }
        self.scratch.x.copy_from_slice(hidden);
        self.run_layers_from_x(pos, need_logits)
    }

    fn run_layers_from_x(&mut self, pos: usize, need_logits: bool) -> Result<(), EngineError> {
        let gguf = Arc::clone(&self.gguf);
        let cfg = &self.cfg;
        let start_layer = self.start_layer;
        let state = &mut self.state;
        let weights = &self.weights;
        let logits = &mut self.logits;
        let inv_freq = &self.inv_freq;
        let Scratch {
            x,
            h,
            q,
            k,
            v,
            gate,
            attn_out,
            proj,
            ffn_gate,
            ffn_up,
            scores,
        } = &mut self.scratch;

        let hidden = cfg.n_embd;
        let hd = cfg.head_dim;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let kv_dim = cfg.kv_dim();
        let group = n_head / n_head_kv;
        let rms_eps = cfg.rms_eps;
        let post_eps = cfg.post_norm_eps;
        let scale = 1.0 / (hd as f32).sqrt();

        for layer in start_layer..cfg.n_layer {
            let p = format!("blk.{layer}.");
            let lw = &weights.layers[layer];
            let sliding = cfg.sliding[layer];

            // Pre-attention RMSNorm (centered gain stored as 1 + w).
            rms_norm(x, &lw.attn_norm, rms_eps, h);

            // Q/K/V projections.
            mv(&gguf, &format!("{p}attn_q.weight"), h, q)?;
            mv(&gguf, &format!("{p}attn_k.weight"), h, k)?;
            mv(&gguf, &format!("{p}attn_v.weight"), h, v)?;
            if cfg.source_rotary_split_half {
                for head in q.chunks_exact_mut(hd).chain(k.chunks_exact_mut(hd)) {
                    join_rotary_pairs(head, 1);
                }
            }

            // Per-head scaleless QK norm with stored gain vectors (the query
            // gain absorbs qk_scale_factor = 3.87; the key gain is 1.0).
            rms_norm_heads_inplace(q, n_head, hd, &lw.attn_q_norm, rms_eps);
            rms_norm_heads_inplace(k, n_head_kv, hd, &lw.attn_k_norm, rms_eps);

            // Sliding layers use interleaved RoPE; full-attention layers are NoPE.
            if sliding {
                rope_interleaved_inplace(q, n_head, hd, pos, inv_freq);
                rope_interleaved_inplace(k, n_head_kv, hd, pos, inv_freq);
            }

            state.store(pos, layer, k, v);
            let layer_kv = &state.layers[layer - start_layer];

            // Output gate projection from the pre-attention normed input.
            mv(&gguf, &format!("{p}attn_gate.weight"), h, gate)?;

            let start = if sliding {
                window_start(pos, cfg.sliding_window)
            } else {
                0
            };
            let len = pos - start + 1;
            if len > scores.len() {
                return Err(EngineError::Inference(
                    "muse-glimmer: attention span exceeds scratch buffer".into(),
                ));
            }
            for head in 0..n_head {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                for (idx, j) in (start..=pos).enumerate() {
                    let slot = layer_kv.slot(j);
                    let base = slot * kv_dim + kvh * hd;
                    let kvec = &layer_kv.k[base..base + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * kvec[d];
                    }
                    scores[idx] = dot * scale;
                }
                softmax_inplace(&mut scores[..len]);
                let out = &mut attn_out[head * hd..(head + 1) * hd];
                out.fill(0.0);
                for (idx, j) in (start..=pos).enumerate() {
                    let slot = layer_kv.slot(j);
                    let base = slot * kv_dim + kvh * hd;
                    let vvec = &layer_kv.v[base..base + hd];
                    let w = scores[idx];
                    for d in 0..hd {
                        out[d] += w * vvec[d];
                    }
                }
            }
            sigmoid_mul_inplace(attn_out, gate);
            mv(&gguf, &format!("{p}attn_output.weight"), attn_out, proj)?;

            // Post-attention RMSNorm (eps 1e-8) then residual add.
            rms_norm(proj, &lw.post_attention_norm, post_eps, h);
            for i in 0..hidden {
                x[i] += h[i];
            }

            // Pre-FFN RMSNorm, SwiGLU MLP, post-FFN RMSNorm (eps 1e-8), residual.
            rms_norm(x, &lw.ffn_norm, rms_eps, h);
            mv(&gguf, &format!("{p}ffn_gate.weight"), h, ffn_gate)?;
            mv(&gguf, &format!("{p}ffn_up.weight"), h, ffn_up)?;
            swiglu_inplace(ffn_gate, ffn_up);
            mv(&gguf, &format!("{p}ffn_down.weight"), ffn_gate, proj)?;
            rms_norm(proj, &lw.post_ffw_norm, post_eps, h);
            for i in 0..hidden {
                x[i] += h[i];
            }
        }

        if need_logits {
            rms_norm(x, &weights.output_norm, rms_eps, h);
            mv(&gguf, "output.weight", h, logits)?;
            match (cfg.logit_scale, cfg.final_logit_softcap) {
                (Some(m), Some(cap)) => softcap_logits(logits, m, cap),
                (Some(m), None) => {
                    for value in logits.iter_mut() {
                        *value *= m;
                    }
                }
                (None, Some(cap)) => {
                    for value in logits.iter_mut() {
                        *value = cap * (*value / cap).tanh();
                    }
                }
                (None, None) => {}
            }
        }
        state.pos = pos + 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runner_rejects_zero_capacity() {
        let cfg = super::super::config::tests::tiny_config();
        let mut b = loki_gguf::GgufBuilder::new();
        for (k, v) in super::super::config::tests::tiny_metadata(&cfg, &[], None, None) {
            b.add_metadata(k, v);
        }
        let gguf = Arc::new(GgufFile::from_bytes(b.build().unwrap()).unwrap());
        let err = MuseGlimmerRunner::new(gguf, cfg, 0).err().expect("err");
        assert!(err.to_string().contains("capacity must be positive"));
    }
}
