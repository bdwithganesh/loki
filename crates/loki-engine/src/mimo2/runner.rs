//! CPU forward pass for the MiMo-V2.6-Flash (`mimo2`) architecture.

use std::sync::Arc;

use loki_gguf::{quant::dequantize_row, GgufFile};

use crate::config::KvCacheType;
use crate::forward::{mat_view, matvec_view};
use crate::keeps::{as_bytes, HostRows, InMemory, Marks};
use crate::mimo2::config::Mimo2Config;
use crate::mimo2::ops::{
    apply_rope_partial, attention_head, moe_route, rms_norm, rope_inv_freq, sliding_window_start,
    swiglu,
};
use crate::mimo2::state::SlotState;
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

fn invalid_cfg(msg: &str) -> EngineError {
    EngineError::Inference(format!("mimo2 config: {msg}"))
}

/// Validate a runner configuration before weight loading or state allocation.
///
/// Hand-built configurations (for example in tests or tooling) must satisfy
/// the invariants the runner relies on: positive dimensions, non-zero KV head
/// counts dividing the query head count, an even rotary span within the head
/// dimension, a sliding ring matching `swa_prev + 1`, and usable expert counts
/// for MoE layers.
pub(crate) fn validate_runner_config(cfg: &Mimo2Config) -> Result<(), EngineError> {
    if cfg.n_embd == 0
        || cfg.n_vocab == 0
        || cfg.n_head == 0
        || cfg.head_dim == 0
        || cfg.v_head_dim == 0
    {
        return Err(invalid_cfg(
            "hidden, vocab, head and head dimensions must be positive",
        ));
    }
    if cfg.kv_full == 0 || cfg.kv_swa == 0 {
        return Err(invalid_cfg("KV head counts must be positive"));
    }
    if cfg.n_head % cfg.kv_full != 0 || cfg.n_head % cfg.kv_swa != 0 {
        return Err(invalid_cfg(
            "query head count must be divisible by full and sliding KV head counts",
        ));
    }
    if cfg.rope_dim > cfg.head_dim || cfg.rope_dim % 2 != 0 {
        return Err(invalid_cfg(
            "rotary dimension must be even and no larger than the head dimension",
        ));
    }
    if !(cfg.rope_theta.is_finite() && cfg.rope_theta > 0.0)
        || !(cfg.rope_theta_swa.is_finite() && cfg.rope_theta_swa > 0.0)
    {
        return Err(invalid_cfg("RoPE theta values must be finite and positive"));
    }
    if !cfg.rms_eps.is_finite() || cfg.rms_eps < 0.0 {
        return Err(invalid_cfg("RMS epsilon must be finite and non-negative"));
    }
    if !cfg.value_scale.is_finite() {
        return Err(invalid_cfg("value scale must be finite"));
    }
    if cfg.swa_span == 0 || cfg.swa_prev.checked_add(1) != Some(cfg.swa_span) {
        return Err(invalid_cfg(
            "sliding-window span must equal the previous-token count + 1",
        ));
    }
    if cfg.text_layers > cfg.block_count
        || cfg.layer_kinds.len() < cfg.block_count
        || cfg.moe_layers.len() < cfg.block_count
    {
        return Err(invalid_cfg("block schedule is inconsistent"));
    }
    for layer in 0..cfg.text_layers {
        if cfg.is_moe(layer) {
            if cfg.n_expert == 0 || cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_expert {
                return Err(invalid_cfg(
                    "MoE expert count and used-expert count are invalid",
                ));
            }
            if cfg.n_ff_expert == 0 {
                return Err(invalid_cfg("expert feed-forward width must be positive"));
            }
        } else if cfg.n_ff_dense == 0 {
            return Err(invalid_cfg("dense feed-forward width must be positive"));
        }
    }
    Ok(())
}

/// Preformatted tensor names for one layer (avoids `format!` in the token
/// hot loop).
struct LayerTensorNames {
    attn_qkv: String,
    attn_output: String,
    ffn_gate_inp: String,
    ffn_gate_exps: String,
    ffn_up_exps: String,
    ffn_down_exps: String,
    ffn_gate: String,
    ffn_up: String,
    ffn_down: String,
    nextn_enorm: String,
    nextn_hnorm: String,
    layer_output_norm: String,
}

impl LayerTensorNames {
    fn new(layer: usize) -> Self {
        let p = format!("blk.{layer}.");
        Self {
            attn_qkv: format!("{p}attn_qkv.weight"),
            attn_output: format!("{p}attn_output.weight"),
            ffn_gate_inp: format!("{p}ffn_gate_inp.weight"),
            ffn_gate_exps: format!("{p}ffn_gate_exps.weight"),
            ffn_up_exps: format!("{p}ffn_up_exps.weight"),
            ffn_down_exps: format!("{p}ffn_down_exps.weight"),
            ffn_gate: format!("{p}ffn_gate.weight"),
            ffn_up: format!("{p}ffn_up.weight"),
            ffn_down: format!("{p}ffn_down.weight"),
            nextn_enorm: format!("{p}nextn.enorm.weight"),
            nextn_hnorm: format!("{p}nextn.hnorm.weight"),
            layer_output_norm: format!("{p}layer_output_norm.weight"),
        }
    }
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
    layer_names: Vec<LayerTensorNames>,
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
        let mut layer_names = Vec::with_capacity(cfg.block_count);
        for layer in 0..cfg.block_count {
            let p = format!("blk.{layer}.");
            let names = LayerTensorNames::new(layer);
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
                nextn_enorm.push(Some(read_vec(gguf, &names.nextn_enorm, hidden)?));
                nextn_hnorm.push(Some(read_vec(gguf, &names.nextn_hnorm, hidden)?));
                layer_output_norm.push(Some(read_vec(gguf, &names.layer_output_norm, hidden)?));
            } else {
                nextn_enorm.push(None);
                nextn_hnorm.push(None);
                layer_output_norm.push(None);
            }
            layer_names.push(names);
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
            layer_names,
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
    /// Image rows of the current prompt.
    images: PromptImages,
}

impl InMemory for Mimo2Runner {
    fn rows(&mut self) -> Vec<HostRows<'_>> {
        let cfg = &self.cfg;
        let layers = self.state.full.iter_mut().enumerate();
        let rows = layers.filter_map(|(layer, rows)| {
            let (rows, heads) = (rows.as_mut()?, cfg.kv_heads(layer));
            Some([
                HostRows::Growing(&mut rows.k, heads * cfg.head_dim, 1),
                HostRows::Growing(&mut rows.v, heads * cfg.v_head_dim, 1),
            ])
        });
        rows.flatten().collect()
    }

    /// Before a window has wrapped around, only its first rows count.
    fn state(&mut self, pos: usize, _marks: Marks) -> Option<Vec<&mut [u8]>> {
        let cfg = &self.cfg;
        let rows = self.capacity.min(cfg.swa_span).min(pos);
        let [k, v] = [cfg.head_dim, cfg.v_head_dim].map(|dim| rows * cfg.kv_swa * dim);
        let layers = self.state.swa.iter_mut().flatten();
        let parts =
            layers.flat_map(|ring| [as_bytes(&mut ring.k[..k]), as_bytes(&mut ring.v[..v])]);
        Some(parts.collect())
    }

    fn at(&self) -> usize {
        self.pos
    }

    fn go_on(&mut self, tokens: &[u32], _marks: Marks) {
        self.pos = tokens.len();
        self.tokens = tokens.to_vec();
        self.images = PromptImages::default();
    }

    fn winds_back(&self, _pos: usize) -> bool {
        false
    }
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
        validate_runner_config(&cfg)?;
        let weights = RunnerWeights::load(&gguf, &cfg)?;
        let inv_freq_full = rope_inv_freq(cfg.rope_theta, cfg.rope_dim);
        let inv_freq_swa = rope_inv_freq(cfg.rope_theta_swa, cfg.rope_dim);
        let logits = vec![0.0f32; cfg.n_vocab];
        let state = SlotState::try_new_for_capacity(&cfg, capacity)?;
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
            images: PromptImages::default(),
        })
    }

    pub fn reset(&mut self) {
        self.state.reset();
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
            self.state.resize(&self.cfg, capacity);
            self.capacity = capacity;
        }
        Ok(())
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

    /// KV-cache element type: this runner always stores f32 K/V rows.
    pub fn kv_type(&self) -> KvCacheType {
        KvCacheType::F32
    }

    /// KV-cache element type label reported to callers and `/props`.
    pub fn kv_type_label(&self) -> &'static str {
        "f32"
    }

    pub fn kv_bytes(&self) -> usize {
        self.state.byte_size(&self.cfg, self.capacity)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        self.state.byte_size(&self.cfg, capacity)
    }

    /// Exact CPU KV bytes for layers `start_layer..text_layers` only (used by
    /// the GPU-prefix + CPU-tail hybrid runner so reported KV bytes match the
    /// layers the CPU actually executes).
    pub fn state_bytes_from_layer(&self, capacity: usize, start_layer: usize) -> usize {
        self.state
            .byte_size_from_layer(&self.cfg, capacity, start_layer)
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Retained token prefix (used by hybrid rewind coordination).
    #[cfg(feature = "gpu")]
    pub(crate) fn tokens_snapshot(&self) -> &[u32] {
        &self.tokens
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
                "mimo2 images need a prompt that starts at position 0".into(),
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
                "mimo2 position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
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
        for &token in tokens {
            if token as usize >= self.cfg.n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let n_vocab = self.cfg.n_vocab;
        let out_len = tokens
            .len()
            .checked_mul(n_vocab)
            .ok_or_else(|| EngineError::Inference("mimo2 verify size overflow".into()))?;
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
        let hidden = self.cfg.n_embd;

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
        if let Some(row) = self.images.row(pos) {
            h.copy_from_slice(row);
        }
        self.forward_layers(h, token, pos, 0, need_logits)
    }

    /// Execute only layers `start_layer..text_layers` from an externally
    /// supplied hidden state (GPU-prefix + CPU-tail hybrid execution).
    ///
    /// The caller must pass the exact residual-stream hidden state after
    /// layers `0..start_layer`; this runner owns the CPU KV state for the
    /// layers it executes. Position/token bookkeeping and logits semantics are
    /// identical to [`Self::forward_token`].
    #[cfg(feature = "gpu")]
    pub(crate) fn forward_tail_from_hidden(
        &mut self,
        h: Vec<f32>,
        token: u32,
        pos: usize,
        start_layer: usize,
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
        if start_layer > self.cfg.text_layers {
            return Err(EngineError::Inference(format!(
                "mimo2 start layer {start_layer} exceeds text layers {}",
                self.cfg.text_layers
            )));
        }
        if h.len() != self.cfg.n_embd {
            return Err(EngineError::Inference(format!(
                "mimo2 hybrid hidden state has {} values, expected {}",
                h.len(),
                self.cfg.n_embd
            )));
        }
        self.forward_layers(h, token, pos, start_layer, need_logits)
    }

    fn forward_layers(
        &mut self,
        mut h: Vec<f32>,
        token: u32,
        pos: usize,
        start_layer: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        let gguf = Arc::clone(&self.gguf);
        let cfg = &self.cfg;
        let weights = &self.weights;
        let state = &mut self.state;
        let hidden = cfg.n_embd;
        let n_head = cfg.n_head;
        let hd = cfg.head_dim;
        let vhd = cfg.v_head_dim;

        // Reusable scratch buffers: cleared and resized per use so their
        // allocations are retained across layers/tokens. Every buffer is
        // fully overwritten before being read.
        let mut normed = Vec::new();
        let mut qkv = Vec::new();
        let mut attn_out = Vec::new();
        let mut attn_scores = Vec::new();
        let mut proj = Vec::new();
        let mut normed2 = Vec::new();
        let mut router_logits = Vec::new();
        let mut top_idx = Vec::new();
        let mut top_w = Vec::new();
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut act = Vec::new();
        let mut down = Vec::new();

        for layer in start_layer..cfg.text_layers {
            let names = &weights.layer_names[layer];
            // Attention block: pre-attention RMSNorm, fused QKV projection.
            normed.clear();
            normed.resize(hidden, 0.0);
            rms_norm(&h, &weights.attn_norm[layer], cfg.rms_eps, &mut normed);
            let qkv_rows = cfg.qkv_rows(layer);
            qkv.clear();
            qkv.resize(qkv_rows, 0.0);
            mv(&gguf, &names.attn_qkv, 0, &normed, &mut qkv)?;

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
            let scale = 1.0 / (hd as f32).sqrt();
            let group = n_head / kv_heads;
            attn_out.clear();
            attn_out.resize(n_head * vhd, 0.0);

            if is_swa {
                let st = state.swa[layer].as_mut().ok_or_else(|| {
                    EngineError::Inference(format!("mimo2: missing SWA state for layer {layer}"))
                })?;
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
                        window_start..=pos,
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
                        &mut attn_scores,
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
                        window_start..=pos,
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
                        &mut attn_scores,
                    );
                }
            }
            proj.clear();
            proj.resize(hidden, 0.0);
            mv(&gguf, &names.attn_output, 0, &attn_out, &mut proj)?;
            for i in 0..hidden {
                h[i] += proj[i];
            }

            // Feed-forward block: pre-FFN RMSNorm, dense MLP or routed MoE.
            normed2.clear();
            normed2.resize(hidden, 0.0);
            rms_norm(&h, &weights.ffn_norm[layer], cfg.rms_eps, &mut normed2);
            if cfg.is_moe(layer) {
                router_logits.clear();
                router_logits.resize(cfg.n_expert, 0.0);
                mv(&gguf, &names.ffn_gate_inp, 0, &normed2, &mut router_logits)?;
                let bias = weights.router_bias[layer].as_deref().ok_or_else(|| {
                    EngineError::Inference(format!("mimo2: missing router bias for layer {layer}"))
                })?;
                top_idx.clear();
                top_idx.resize(cfg.n_expert_used, 0);
                top_w.clear();
                top_w.resize(cfg.n_expert_used, 0.0);
                moe_route(
                    &router_logits,
                    bias,
                    cfg.n_expert_used,
                    &mut top_idx,
                    &mut top_w,
                );
                let ff = cfg.n_ff_expert;
                gate.clear();
                gate.resize(ff, 0.0);
                up.clear();
                up.resize(ff, 0.0);
                act.clear();
                act.resize(ff, 0.0);
                down.clear();
                down.resize(hidden, 0.0);
                for (rank, &expert) in top_idx.iter().enumerate() {
                    mv(
                        &gguf,
                        &names.ffn_gate_exps,
                        expert * ff,
                        &normed2,
                        &mut gate,
                    )?;
                    mv(&gguf, &names.ffn_up_exps, expert * ff, &normed2, &mut up)?;
                    swiglu(&gate, &up, &mut act);
                    mv(
                        &gguf,
                        &names.ffn_down_exps,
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
                gate.clear();
                gate.resize(ff, 0.0);
                up.clear();
                up.resize(ff, 0.0);
                act.clear();
                act.resize(ff, 0.0);
                mv(&gguf, &names.ffn_gate, 0, &normed2, &mut gate)?;
                mv(&gguf, &names.ffn_up, 0, &normed2, &mut up)?;
                swiglu(&gate, &up, &mut act);
                down.clear();
                down.resize(hidden, 0.0);
                mv(&gguf, &names.ffn_down, 0, &act, &mut down)?;
                for i in 0..hidden {
                    h[i] += down[i];
                }
            }
        }

        normed.clear();
        normed.resize(hidden, 0.0);
        rms_norm(&h, &weights.output_norm, cfg.rms_eps, &mut normed);
        if need_logits {
            let view = mat_view(&gguf, "output.weight")?;
            matvec_view(&view, 0, &normed, &mut self.logits)?;
        }
        self.pos = pos + 1;
        self.tokens.push(token);
        Ok(())
    }
}
