//! CPU forward pass for the Muse-Glimmer (`muse-glimmer`) dense text model.

use std::sync::Arc;

use loki_gguf::GgufFile;

use crate::config::{join_rotary_pairs, KvCacheType};
use crate::cpu_attention::{self, Attention, Cached};
use crate::cpu_products::{multiply, Inputs};
use crate::forward::{add_in_place, mat_view, Rotations, Vectors, CPU_BATCH_MAX};
use crate::keeps::{as_bytes, HostRows, InMemory, Marks};
use crate::muse_glimmer::config::MuseGlimmerConfig;
use crate::muse_glimmer::ops::{
    rms_norm_heads_inplace, rms_norm_none, rope_inv_freq, sigmoid_mul_inplace, softcap_logits,
    swiglu_inplace,
};
use crate::muse_glimmer::state::SlotState;
use crate::par::parallel_for;
use crate::prompt_images::PromptImages;
use crate::qwen4exp::ops::rms_norm;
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

/// Activations of a pass, `[token][value]` each. They grow with the longest one.
#[derive(Default)]
struct Scratch {
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    inputs: Inputs,
    rotations: Rotations,
    attention: cpu_attention::Scratch,
}

impl Scratch {
    fn reserve(&mut self, cfg: &MuseGlimmerConfig, tokens: usize) {
        for (buffer, len) in [
            (&mut self.x, cfg.n_embd),
            (&mut self.h, cfg.n_embd),
            (&mut self.q, cfg.q_dim()),
            (&mut self.k, cfg.kv_dim()),
            (&mut self.v, cfg.kv_dim()),
            (&mut self.gate, cfg.q_dim()),
            (&mut self.attn, cfg.q_dim()),
            (&mut self.proj, cfg.n_embd),
            (&mut self.ffn_gate, cfg.n_ff),
            (&mut self.ffn_up, cfg.n_ff),
        ] {
            if buffer.len() < tokens * len {
                buffer.resize(tokens * len, 0.0);
            }
        }
    }
}

/// `out[token] = matrix * input[token]` for matrices with the same input, which
/// `fill(token, input)` computes from what is left of `input`.
fn products(
    gguf: &GgufFile,
    inputs: &mut Inputs,
    names: &[&str],
    outs: &mut [&mut [f32]],
    input: &mut [f32],
    count: usize,
    fill: &(dyn Fn(usize, &mut [f32]) + Sync),
) -> Result<(), EngineError> {
    let views = names
        .iter()
        .map(|name| mat_view(gguf, name))
        .collect::<Result<Vec<_>, _>>()?;
    inputs.prepare(&views, count);
    let len = input.len() / count;
    let (vectors, prepared) = (Vectors::new(input, len), &*inputs);
    parallel_for(count, |token| {
        // SAFETY: every task has its own token.
        unsafe {
            let input = vectors.get(token);
            fill(token, input);
            prepared.set(token, input);
        }
    });
    let outs = outs.iter_mut().map(|out| &mut **out);
    let mut pairs: Vec<_> = views.into_iter().zip(outs).collect();
    multiply(&mut pairs, inputs)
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

impl InMemory for MuseGlimmerRunner {
    fn rows(&mut self) -> Vec<HostRows<'_>> {
        let width = self.cfg.kv_dim() * 4;
        let layers = self.state.layers.iter_mut().filter(|layer| !layer.sliding);
        let rows = layers.flat_map(|layer| {
            [
                HostRows::Fixed(as_bytes(&mut layer.k), width),
                HostRows::Fixed(as_bytes(&mut layer.v), width),
            ]
        });
        rows.collect()
    }

    /// Before a window has wrapped around, only its first rows count.
    fn state(&mut self, _pos: usize, [high_water, ..]: Marks) -> Option<Vec<&mut [u8]>> {
        let width = self.cfg.kv_dim();
        let layers = self.state.layers.iter_mut().filter(|layer| layer.sliding);
        let parts = layers.flat_map(|layer| {
            let numbers = layer.ring_len.min(high_water as usize) * width;
            [
                as_bytes(&mut layer.k[..numbers]),
                as_bytes(&mut layer.v[..numbers]),
            ]
        });
        Some(parts.collect())
    }

    /// The last position ever written, which says what the windows still hold.
    fn marks(&self) -> Marks {
        [self.state.high_water as u32, 0, 0]
    }

    fn at(&self) -> usize {
        self.state.pos
    }

    fn go_on(&mut self, tokens: &[u32], [high_water, ..]: Marks) {
        self.state.pos = tokens.len();
        self.state.high_water = high_water as usize;
        self.images = PromptImages::default();
    }

    fn winds_back(&self, pos: usize) -> bool {
        self.check_rewind(pos).is_ok()
    }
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
        let mut scratch = Scratch::default();
        scratch.reserve(&cfg, 1);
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
        let mut pos = start_pos;
        let mut last_len = 0;
        for chunk in tokens.chunks(self.chunk()) {
            if !self.pass(chunk, pos)? {
                return Ok(None);
            }
            pos += chunk.len();
            last_len = chunk.len();
        }
        if !need_last_logits {
            return Ok(None);
        }
        self.last_logits(last_len - 1)?;
        Ok(Some(self.logits.clone()))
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
        let size = self.chunk();
        let mut pos = start_pos;
        for (chunk, logits) in tokens.chunks(size).zip(rows.chunks_mut(size * n_vocab)) {
            self.pass(chunk, pos)?;
            self.head(0, chunk.len(), logits)?;
            pos += chunk.len();
        }
        Ok(rows)
    }

    /// Tokens that go through the layers together at most. The ring of a sliding layer
    /// keeps the window of the first one while the last one is stored.
    fn chunk(&self) -> usize {
        let rings = self.state.layers.iter();
        rings
            .filter(|layer| layer.sliding && layer.ring_len < self.capacity)
            .map(|layer| layer.ring_len - layer.window + 1)
            .fold(CPU_BATCH_MAX, usize::min)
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
        self.pass(&[token], pos)?;
        if need_logits {
            self.last_logits(0)?;
        }
        Ok(())
    }

    /// Run `tokens` from position `pos` on through the layers. `false` if the request
    /// was cancelled: the position is as before then.
    fn pass(&mut self, tokens: &[u32], pos: usize) -> Result<bool, EngineError> {
        self.scratch.reserve(&self.cfg, tokens.len());
        let rows = self.scratch.x.chunks_exact_mut(self.cfg.n_embd);
        for (i, (&token, row)) in tokens.iter().zip(rows).enumerate() {
            // Embedding lookup followed by a weightless RMS norm (no gain).
            let embed = self
                .gguf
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
            let embed = self.images.row(pos + i).unwrap_or(&embed);
            rms_norm_none(embed, self.cfg.rms_eps, row);
        }
        self.run_layers(tokens.len(), pos)
    }

    /// Run the layers of a CPU tail for the hidden states `[token][n_embd]` that the GPU
    /// computed for the tokens from position `pos` on. `false` if the request was
    /// cancelled.
    pub(crate) fn forward_from_hidden(
        &mut self,
        hidden: &[f32],
        pos: usize,
        need_last_logits: bool,
    ) -> Result<bool, EngineError> {
        let n_embd = self.cfg.n_embd;
        let count = hidden.len() / n_embd;
        if count == 0 || hidden.len() != count * n_embd {
            return Err(EngineError::Inference(format!(
                "muse-glimmer: hidden input has {} values, expected {n_embd} per token",
                hidden.len(),
            )));
        }
        if pos != self.state.pos {
            return Err(EngineError::Inference(format!(
                "muse-glimmer position mismatch: expected {pos}, runner is at {}",
                self.state.pos
            )));
        }
        if pos + count > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + count,
                capacity: self.capacity,
            });
        }
        let mut pos = pos;
        let mut last_len = 0;
        for rows in hidden.chunks(self.chunk() * n_embd) {
            let count = rows.len() / n_embd;
            self.scratch.reserve(&self.cfg, count);
            self.scratch.x[..rows.len()].copy_from_slice(rows);
            if !self.run_layers(count, pos)? {
                return Ok(false);
            }
            pos += count;
            last_len = count;
        }
        if need_last_logits {
            self.last_logits(last_len - 1)?;
        }
        Ok(true)
    }

    /// Run the hidden states of `count` tokens in `scratch.x` through the layers.
    /// `false` if the request was cancelled: the position is as before then.
    fn run_layers(&mut self, count: usize, pos: usize) -> Result<bool, EngineError> {
        let gguf = &*self.gguf;
        let (cfg, state) = (&self.cfg, &mut self.state);
        let Scratch {
            x,
            h,
            q,
            k,
            v,
            gate,
            attn,
            proj,
            ffn_gate,
            ffn_up,
            inputs,
            rotations,
            attention,
        } = &mut self.scratch;
        let (hidden, ff) = (cfg.n_embd, cfg.n_ff);
        let (q_dim, kv_dim, head_dim) = (cfg.q_dim(), cfg.kv_dim(), cfg.head_dim);
        let (h, proj) = (&mut h[..count * hidden], &mut proj[..count * hidden]);
        let (q, attn) = (&mut q[..count * q_dim], &mut attn[..count * q_dim]);
        let (k, v) = (&mut k[..count * kv_dim], &mut v[..count * kv_dim]);
        let gate = &mut gate[..count * q_dim];
        let (ffn_gate, ffn_up) = (&mut ffn_gate[..count * ff], &mut ffn_up[..count * ff]);
        let (eps, post_eps) = (cfg.rms_eps, cfg.post_norm_eps);
        rotations.set(&self.inv_freq, 1.0, pos, count);

        // SAFETY of all uses of `Vectors`: every task has its own token.
        let x = Vectors::new(&mut x[..count * hidden], hidden);
        for layer in self.start_layer..cfg.n_layer {
            // On a slow processor, a pass takes seconds.
            if count > 1 && crate::cancel::requested() {
                return Ok(false);
            }
            let name = |part: &str| format!("blk.{layer}.{part}.weight");
            let gains = &self.weights.layers[layer];
            let sliding = cfg.sliding[layer];
            products(
                gguf,
                inputs,
                &[
                    &name("attn_q"),
                    &name("attn_k"),
                    &name("attn_v"),
                    &name("attn_gate"),
                ],
                &mut [q, k, v, gate],
                h,
                count,
                &|token, h| rms_norm(unsafe { x.get(token) }, &gains.attn_norm, eps, h),
            )?;
            {
                let (q, k) = (Vectors::new(q, q_dim), Vectors::new(k, kv_dim));
                parallel_for(count, |token| {
                    let (q, k) = unsafe { (q.get(token), k.get(token)) };
                    if cfg.source_rotary_split_half {
                        let heads = q.chunks_exact_mut(head_dim);
                        for head in heads.chain(k.chunks_exact_mut(head_dim)) {
                            join_rotary_pairs(head, 1);
                        }
                    }
                    // The query gain absorbs qk_scale_factor = 3.87; the key gain is 1.
                    rms_norm_heads_inplace(q, cfg.n_head, head_dim, &gains.attn_q_norm, eps);
                    rms_norm_heads_inplace(k, cfg.n_head_kv, head_dim, &gains.attn_k_norm, eps);
                    // Layers with full attention do not know the positions.
                    if sliding {
                        rotations.apply(q, token, head_dim, true);
                        rotations.apply(k, token, head_dim, true);
                    }
                });
            }
            let rows = k.chunks_exact(kv_dim).zip(v.chunks_exact(kv_dim));
            for (token, (k, v)) in rows.enumerate() {
                state.store(pos + token, layer, k, v);
            }
            let cache = &state.layers[layer - self.start_layer];
            let attend = Attention {
                keys: Cached::F32(&cache.k),
                values: Cached::F32(&cache.v),
                heads: cfg.n_head,
                kv_heads: cfg.n_head_kv,
                key_len: head_dim,
                value_len: head_dim,
                rows: cache.ring_len,
                window: if sliding { cache.window } else { usize::MAX },
            };
            attend.run(q, pos, attn, attention);
            let gate = Vectors::new(gate, q_dim);
            products(
                gguf,
                inputs,
                &[&name("attn_output")],
                &mut [proj],
                attn,
                count,
                &|token, attn| sigmoid_mul_inplace(attn, unsafe { gate.get(token) }),
            )?;
            {
                let proj = Vectors::new(proj, hidden);
                products(
                    gguf,
                    inputs,
                    &[&name("ffn_gate"), &name("ffn_up")],
                    &mut [ffn_gate, ffn_up],
                    h,
                    count,
                    &|token, h| {
                        let (x, proj) = unsafe { (x.get(token), proj.get(token)) };
                        rms_norm(proj, &gains.post_attention_norm, post_eps, h);
                        add_in_place(x, h);
                        rms_norm(x, &gains.ffn_norm, eps, h);
                    },
                )?;
            }
            let up = Vectors::new(ffn_up, ff);
            products(
                gguf,
                inputs,
                &[&name("ffn_down")],
                &mut [proj],
                ffn_gate,
                count,
                &|token, gate| swiglu_inplace(gate, unsafe { up.get(token) }),
            )?;
            let (h, proj) = (Vectors::new(h, hidden), Vectors::new(proj, hidden));
            parallel_for(count, |token| {
                let (x, h, proj) = unsafe { (x.get(token), h.get(token), proj.get(token)) };
                rms_norm(proj, &gains.post_ffw_norm, post_eps, h);
                add_in_place(x, h);
            });
        }
        state.pos = pos + count;
        Ok(true)
    }

    /// Logits after the token at `index` of the last pass.
    fn last_logits(&mut self, index: usize) -> Result<(), EngineError> {
        let mut logits = std::mem::take(&mut self.logits);
        let result = self.head(index, 1, &mut logits);
        self.logits = logits;
        result
    }

    /// Logits of `count` tokens of the last pass from `first` on.
    fn head(&mut self, first: usize, count: usize, logits: &mut [f32]) -> Result<(), EngineError> {
        let cfg = &self.cfg;
        let Scratch { x, h, inputs, .. } = &mut self.scratch;
        let x = &x[first * cfg.n_embd..][..count * cfg.n_embd];
        products(
            &self.gguf,
            inputs,
            &["output.weight"],
            &mut [&mut *logits],
            &mut h[..count * cfg.n_embd],
            count,
            &|token, h| {
                let x = &x[token * cfg.n_embd..][..cfg.n_embd];
                rms_norm(x, &self.weights.output_norm, cfg.rms_eps, h);
            },
        )?;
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
