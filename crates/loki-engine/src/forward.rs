//! CPU forward pass for llama-family dense and MoE transformer models.

use std::cmp::Ordering;
use std::f64::consts::PI;
use std::sync::Arc;

use half::f16;
use loki_gguf::quant::dot_row;
use loki_gguf::{GgmlType, GgufFile};
use rayon::prelude::*;

use crate::config::{ModelConfig, RopeScaling};
use crate::weights::{layer_flags, load_optional_vector, load_vector, validate_model, LayerFlags};
use crate::EngineError;

/// Hard ceiling on KV cache allocation (bytes) to reject absurd `--ctx-size` values.
const MAX_KV_BYTES: usize = 64 * 1024 * 1024 * 1024;

/// Per-layer KV cache stored in f16 for memory efficiency.
pub struct KvCache {
    capacity: usize,
    k_dim: usize,
    v_dim: usize,
    k: Vec<f16>,
    v: Vec<f16>,
    pos: usize,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig, capacity: usize) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "KV cache capacity must be positive".into(),
            ));
        }
        let k_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let overflow = || EngineError::Inference("KV cache size overflow".to_string());
        let k_len = cfg
            .n_layer
            .checked_mul(capacity)
            .and_then(|x| x.checked_mul(k_dim))
            .ok_or_else(overflow)?;
        let v_len = cfg
            .n_layer
            .checked_mul(capacity)
            .and_then(|x| x.checked_mul(v_dim))
            .ok_or_else(overflow)?;
        let bytes = k_len
            .checked_add(v_len)
            .and_then(|x| x.checked_mul(2))
            .ok_or_else(overflow)?;
        if bytes > MAX_KV_BYTES {
            return Err(EngineError::Inference(format!(
                "KV cache would need {} MiB, above the {} MiB limit; reduce context_size",
                bytes / (1024 * 1024),
                MAX_KV_BYTES / (1024 * 1024)
            )));
        }
        Ok(Self {
            capacity,
            k_dim,
            v_dim,
            k: vec![f16::ZERO; k_len],
            v: vec![f16::ZERO; v_len],
            pos: 0,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    pub fn len(&self) -> usize {
        self.pos
    }

    pub fn is_empty(&self) -> bool {
        self.pos == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * 2
    }

    fn k_layer_base(&self, layer: usize) -> usize {
        layer * self.capacity * self.k_dim
    }

    fn v_layer_base(&self, layer: usize) -> usize {
        layer * self.capacity * self.v_dim
    }
}

struct Layer1D {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    o_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
}

struct Scratch {
    x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    attn_out: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_act: Vec<f32>,
    ffn_out: Vec<f32>,
    expert_tmp: Vec<f32>,
    router: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
}

impl Scratch {
    fn new(cfg: &ModelConfig, capacity: usize) -> Self {
        let ff = if cfg.is_moe() {
            cfg.n_ff_expert
        } else {
            cfg.n_ff
        };
        Self {
            x: vec![0.0; cfg.n_embd],
            norm: vec![0.0; cfg.n_embd],
            q: vec![0.0; cfg.q_dim()],
            k: vec![0.0; cfg.kv_dim()],
            v: vec![0.0; cfg.n_head_kv * cfg.value_len],
            attn: vec![0.0; cfg.o_dim()],
            attn_out: vec![0.0; cfg.n_embd],
            ffn_gate: vec![0.0; ff],
            ffn_up: vec![0.0; ff],
            ffn_act: vec![0.0; ff],
            ffn_out: vec![0.0; cfg.n_embd],
            expert_tmp: vec![0.0; cfg.n_embd.max(ff)],
            router: vec![0.0; cfg.n_expert.max(1)],
            logits: vec![0.0; cfg.n_vocab],
            scores: vec![0.0; capacity],
        }
    }
}

/// Mutable inference state for one loaded model (weights + KV cache + scratch).
pub struct Runner {
    gguf: Arc<GgufFile>,
    cfg: ModelConfig,
    kv: KvCache,
    layers: Vec<Layer1D>,
    output_norm: Vec<f32>,
    rope_freqs: Vec<f32>,
    rope_attn_factor: f32,
    tied_output: bool,
    scratch: Scratch,
}

impl Runner {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: ModelConfig,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        validate_model(&gguf, &cfg)?;
        let (rope_freqs, rope_attn_factor) = build_rope_freqs(&cfg);
        let kv = KvCache::new(&cfg, capacity)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let flags: LayerFlags = layer_flags(&gguf, l, &cfg);
            layers.push(Layer1D {
                attn_norm: load_vector(&gguf, &p("attn_norm.weight"), cfg.n_embd)?,
                ffn_norm: load_vector(&gguf, &p("ffn_norm.weight"), cfg.n_embd)?,
                q_bias: load_optional_vector(&gguf, &p("attn_q.bias"), cfg.q_dim(), flags.q_bias)?,
                k_bias: load_optional_vector(
                    &gguf,
                    &p("attn_k.bias"),
                    cfg.n_head_kv * cfg.key_len,
                    flags.k_bias,
                )?,
                v_bias: load_optional_vector(
                    &gguf,
                    &p("attn_v.bias"),
                    cfg.n_head_kv * cfg.value_len,
                    flags.v_bias,
                )?,
                o_bias: load_optional_vector(
                    &gguf,
                    &p("attn_output.bias"),
                    cfg.n_embd,
                    flags.o_bias,
                )?,
                q_norm: load_optional_vector(
                    &gguf,
                    &p("attn_q_norm.weight"),
                    cfg.key_len,
                    flags.q_norm,
                )?,
                k_norm: load_optional_vector(
                    &gguf,
                    &p("attn_k_norm.weight"),
                    cfg.key_len,
                    flags.k_norm,
                )?,
            });
        }
        let output_norm = load_vector(&gguf, "output_norm.weight", cfg.n_embd)?;
        let tied_output = gguf.tensor("output.weight").is_none();
        let scratch = Scratch::new(&cfg, capacity);
        Ok(Self {
            gguf,
            cfg,
            kv,
            layers,
            output_norm,
            rope_freqs,
            rope_attn_factor,
            tied_output,
            scratch,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn reset(&mut self) {
        self.kv.reset();
    }

    /// Rewind the KV position to reuse a cached prefix (`pos <= current position`).
    pub fn rewind(&mut self, pos: usize) {
        self.kv.pos = pos.min(self.kv.pos);
    }

    pub fn capacity(&self) -> usize {
        self.kv.capacity()
    }

    pub fn position(&self) -> usize {
        self.kv.len()
    }

    pub fn kv_bytes(&self) -> usize {
        self.kv.bytes()
    }

    /// Run one token through the network at absolute position `pos`.
    ///
    /// Returns the logits for the next token. Positions must be fed sequentially
    /// starting at 0 after [`Runner::reset`].
    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        self.forward_inner(token, pos, true)?;
        Ok(&self.scratch.logits)
    }

    /// Prefill a token that is not the last prompt token: updates the KV cache
    /// and hidden state but skips the output norm and vocabulary projection.
    pub fn forward_token_no_logits(&mut self, token: u32, pos: usize) -> Result<(), EngineError> {
        self.forward_inner(token, pos, false)
    }

    /// Run the CPU-resident prefix layers `0..n_layers` for `token` at `pos`
    /// and return the residual hidden state (`n_embd` values) before the next
    /// layer's attention RMSNorm. Does not run the output norm/head.
    ///
    /// Used by hybrid CPU/GPU offload: the CPU updates the KV cache for the
    /// prefix layers only, and the GPU continues from the returned hidden state.
    pub fn forward_prefix_hidden(
        &mut self,
        token: u32,
        pos: usize,
        n_layers: usize,
    ) -> Result<Vec<f32>, EngineError> {
        self.validate_token_pos(token, pos)?;
        if n_layers > self.cfg.n_layer {
            return Err(EngineError::Inference(format!(
                "requested {n_layers} prefix layers but the model has {}",
                self.cfg.n_layer
            )));
        }
        forward_layers(
            self.gguf.as_ref(),
            &self.cfg,
            &mut self.kv,
            &self.layers[..n_layers],
            &self.rope_freqs,
            self.rope_attn_factor,
            &mut self.scratch,
            token,
            pos,
        )?;
        Ok(self.scratch.x[..self.cfg.n_embd].to_vec())
    }

    fn validate_token_pos(&self, token: u32, pos: usize) -> Result<(), EngineError> {
        if token as usize >= self.cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos != self.kv.pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {pos}",
                self.kv.pos
            )));
        }
        if pos >= self.kv.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.kv.capacity,
            });
        }
        Ok(())
    }

    fn forward_inner(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        self.validate_token_pos(token, pos)?;
        forward_impl(
            self.gguf.as_ref(),
            &self.cfg,
            &mut self.kv,
            &self.layers,
            &self.output_norm,
            &self.rope_freqs,
            self.rope_attn_factor,
            self.tied_output,
            &mut self.scratch,
            token,
            pos,
            need_logits,
        )
    }
}

pub(crate) fn build_rope_freqs(cfg: &ModelConfig) -> (Vec<f32>, f32) {
    let base = cfg.rope_freq_base as f64;
    let n_pairs = cfg.rope_dim / 2;
    let dim = cfg.rope_dim as f64;
    let mut freqs = Vec::with_capacity(n_pairs);
    let mut attn_factor = 1.0f32;

    match &cfg.rope_scaling {
        RopeScaling::None => {
            for i in 0..n_pairs {
                freqs.push(base.powf(-2.0 * i as f64 / dim) as f32);
            }
        }
        RopeScaling::Linear { factor } => {
            let f = *factor as f64;
            for i in 0..n_pairs {
                freqs.push((base.powf(-2.0 * i as f64 / dim) / f) as f32);
            }
        }
        RopeScaling::Yarn {
            factor,
            original_context_length,
            beta_fast,
            beta_slow,
            log_multiplier: _,
            attn_factor: af,
        } => {
            let corr = |num_rot: f32| -> f64 {
                let n_ctx = *original_context_length as f64;
                let ln_base = base.ln();
                if ln_base.abs() < 1e-12 {
                    return 0.0;
                }
                (dim * (n_ctx / (num_rot as f64 * 2.0 * PI)).ln()) / (2.0 * ln_base)
            };
            let low = corr(*beta_fast).floor();
            let mut high = corr(*beta_slow).ceil();
            if (high - low).abs() < 0.001 {
                high += 0.001;
            }
            let f = *factor as f64;
            for i in 0..n_pairs {
                let inv = base.powf(-2.0 * i as f64 / dim);
                let gamma = if high > low {
                    ((i as f64 - low) / (high - low)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                // High-frequency dims extrapolate, low-frequency dims interpolate.
                let scale = (1.0 - gamma) + gamma / f;
                freqs.push((inv * scale) as f32);
            }
            if let Some(a) = af {
                attn_factor = *a;
            }
        }
    }
    (freqs, attn_factor)
}

struct MatView<'a> {
    bytes: &'a [u8],
    rows: usize,
    cols: usize,
    ty: GgmlType,
    row_bytes: usize,
}

fn mat_view<'a>(gguf: &'a GgufFile, name: &str) -> Result<MatView<'a>, EngineError> {
    let (info, bytes, rows, cols) = gguf.matrix(name)?;
    let bs = info.ty.block_size();
    let ts = info.ty.type_size();
    if cols % bs != 0 {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' has {cols} columns, not a multiple of block size {bs}"
        )));
    }
    let row_bytes = cols / bs * ts;
    Ok(MatView {
        bytes,
        rows,
        cols,
        ty: info.ty,
        row_bytes,
    })
}

fn matvec_view(
    view: &MatView<'_>,
    row_start: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    if x.len() != view.cols {
        return Err(EngineError::Inference(format!(
            "matvec input length {} does not match columns {}",
            x.len(),
            view.cols
        )));
    }
    if row_start + out.len() > view.rows {
        return Err(EngineError::Inference(format!(
            "matvec rows {row_start}..{} exceed matrix rows {}",
            row_start + out.len(),
            view.rows
        )));
    }
    let ty = view.ty;
    let rb = view.row_bytes;
    let bytes = view.bytes;
    let compute = |o: usize, dst: &mut f32| -> Result<(), EngineError> {
        let start = (row_start + o) * rb;
        let row = &bytes[start..start + rb];
        *dst = dot_row(ty, row, x)?;
        Ok(())
    };
    // Small matrices are faster serially: waking the Rayon pool costs about a
    // millisecond, while a layer matrix of a 100M-parameter model is ~0.5 ms
    // of work. Only large projections (e.g. the vocab head) pay for threads.
    let work_bytes = out.len().saturating_mul(view.row_bytes);
    if work_bytes >= 4 * 1024 * 1024 {
        out.par_iter_mut()
            .enumerate()
            .try_for_each(|(o, dst)| compute(o, dst))?;
    } else {
        for (o, dst) in out.iter_mut().enumerate() {
            compute(o, dst)?;
        }
    }
    Ok(())
}

fn matvec(gguf: &GgufFile, name: &str, x: &[f32], out: &mut [f32]) -> Result<(), EngineError> {
    let view = mat_view(gguf, name)?;
    if out.len() != view.rows {
        return Err(EngineError::Inference(format!(
            "matvec '{name}': output length {} does not match rows {}",
            out.len(),
            view.rows
        )));
    }
    matvec_view(&view, 0, x, out)
}

fn add_in_place(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b.iter()) {
        *x += *y;
    }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * w[i];
    }
}

fn rmsnorm_heads_inplace(x: &mut [f32], n_heads: usize, head_dim: usize, w: &[f32], eps: f32) {
    for h in 0..n_heads {
        let hs = &mut x[h * head_dim..(h + 1) * head_dim];
        let mut ss = 0f32;
        for &v in hs.iter() {
            ss += v * v;
        }
        let scale = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for i in 0..head_dim {
            hs[i] = hs[i] * scale * w[i];
        }
    }
}

fn softmax_in_place(v: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for &x in v.iter() {
        if x > m {
            m = x;
        }
    }
    if !m.is_finite() {
        v.fill(0.0);
        return;
    }
    let mut s = 0f32;
    for x in v.iter_mut() {
        let e = (*x - m).exp();
        *x = e;
        s += e;
    }
    if s > 0.0 {
        let inv = 1.0 / s;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn apply_rope(
    v: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freqs: &[f32],
    attn_factor: f32,
) {
    let half = rope_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let theta = pos as f64 * freqs[i] as f64;
            let (sin, cos) = theta.sin_cos();
            let c = cos as f32 * attn_factor;
            let s = sin as f32 * attn_factor;
            let x0 = v[base + i];
            let x1 = v[base + i + half];
            v[base + i] = x0 * c - x1 * s;
            v[base + i + half] = x0 * s + x1 * c;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attention(
    q: &[f32],
    k_cache: &[f16],
    v_cache: &[f16],
    cfg: &ModelConfig,
    pos: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let n_head = cfg.n_head;
    let group = cfg.gqa_group();
    let kd = cfg.key_len;
    let vd = cfg.value_len;
    let k_dim = cfg.n_head_kv * kd;
    let v_dim = cfg.n_head_kv * vd;
    let scale = 1.0 / (kd as f32).sqrt();
    let n = pos + 1;

    for h in 0..n_head {
        let kvh = h / group;
        let qh = &q[h * kd..(h + 1) * kd];
        for t in 0..n {
            let k_off = t * k_dim + kvh * kd;
            let mut dot = 0f32;
            for i in 0..kd {
                dot += qh[i] * k_cache[k_off + i].to_f32();
            }
            scores[t] = dot * scale;
        }
        softmax_in_place(&mut scores[..n]);

        let oh = &mut out[h * vd..(h + 1) * vd];
        oh.fill(0.0);
        for t in 0..n {
            let w = scores[t];
            if w == 0.0 {
                continue;
            }
            let v_off = t * v_dim + kvh * vd;
            for i in 0..vd {
                oh[i] += w * v_cache[v_off + i].to_f32();
            }
        }
    }
}

/// Embed `token` and run `layers` sequentially, updating the KV cache.
///
/// `layers` is always a prefix of the model's layers so the enumerate index
/// matches the absolute layer number used in tensor names.
#[allow(clippy::too_many_arguments)]
fn forward_layers(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    kv: &mut KvCache,
    layers: &[Layer1D],
    rope_freqs: &[f32],
    rope_attn_factor: f32,
    scratch: &mut Scratch,
    token: u32,
    pos: usize,
) -> Result<(), EngineError> {
    let n_embd = cfg.n_embd;
    let embed = gguf.tensor_row_f32("token_embd.weight", token as usize)?;
    if embed.len() != n_embd {
        return Err(EngineError::Inference(
            "embedding row has unexpected length".into(),
        ));
    }
    scratch.x[..n_embd].copy_from_slice(&embed);

    for (l, layer) in layers.iter().enumerate() {
        let lp = format!("blk.{l}.");
        let k_len = cfg.n_head_kv * cfg.key_len;
        let v_len = cfg.n_head_kv * cfg.value_len;

        // --- Attention block ---
        rmsnorm(
            &scratch.x[..n_embd],
            &layer.attn_norm,
            cfg.rms_eps,
            &mut scratch.norm[..n_embd],
        );
        matvec(
            gguf,
            &format!("{lp}attn_q.weight"),
            &scratch.norm[..n_embd],
            &mut scratch.q,
        )?;
        if let Some(b) = &layer.q_bias {
            add_in_place(&mut scratch.q, b);
        }
        matvec(
            gguf,
            &format!("{lp}attn_k.weight"),
            &scratch.norm[..n_embd],
            &mut scratch.k[..k_len],
        )?;
        if let Some(b) = &layer.k_bias {
            add_in_place(&mut scratch.k[..k_len], b);
        }
        matvec(
            gguf,
            &format!("{lp}attn_v.weight"),
            &scratch.norm[..n_embd],
            &mut scratch.v[..v_len],
        )?;
        if let Some(b) = &layer.v_bias {
            add_in_place(&mut scratch.v[..v_len], b);
        }
        if let Some(w) = &layer.q_norm {
            rmsnorm_heads_inplace(&mut scratch.q, cfg.n_head, cfg.key_len, w, cfg.rms_eps);
        }
        if let Some(w) = &layer.k_norm {
            rmsnorm_heads_inplace(
                &mut scratch.k[..k_len],
                cfg.n_head_kv,
                cfg.key_len,
                w,
                cfg.rms_eps,
            );
        }
        apply_rope(
            &mut scratch.q,
            cfg.n_head,
            cfg.key_len,
            cfg.rope_dim,
            pos,
            rope_freqs,
            rope_attn_factor,
        );
        apply_rope(
            &mut scratch.k[..k_len],
            cfg.n_head_kv,
            cfg.key_len,
            cfg.rope_dim,
            pos,
            rope_freqs,
            rope_attn_factor,
        );

        {
            let k_base = kv.k_layer_base(l) + pos * kv.k_dim;
            let v_base = kv.v_layer_base(l) + pos * kv.v_dim;
            for i in 0..kv.k_dim {
                kv.k[k_base + i] = f16::from_f32(scratch.k[i]);
            }
            for i in 0..kv.v_dim {
                kv.v[v_base + i] = f16::from_f32(scratch.v[i]);
            }
        }
        {
            let k_start = kv.k_layer_base(l);
            let k_end = k_start + kv.capacity * kv.k_dim;
            let v_start = kv.v_layer_base(l);
            let v_end = v_start + kv.capacity * kv.v_dim;
            attention(
                &scratch.q,
                &kv.k[k_start..k_end],
                &kv.v[v_start..v_end],
                cfg,
                pos,
                &mut scratch.scores,
                &mut scratch.attn,
            );
        }
        matvec(
            gguf,
            &format!("{lp}attn_output.weight"),
            &scratch.attn,
            &mut scratch.attn_out[..n_embd],
        )?;
        if let Some(b) = &layer.o_bias {
            add_in_place(&mut scratch.attn_out[..n_embd], b);
        }
        for i in 0..n_embd {
            scratch.x[i] += scratch.attn_out[i];
        }

        // --- Feed-forward block ---
        rmsnorm(
            &scratch.x[..n_embd],
            &layer.ffn_norm,
            cfg.rms_eps,
            &mut scratch.norm[..n_embd],
        );
        if cfg.is_moe() {
            let ne = cfg.n_expert;
            let ffe = cfg.n_ff_expert;
            matvec(
                gguf,
                &format!("{lp}ffn_gate_inp.weight"),
                &scratch.norm[..n_embd],
                &mut scratch.router[..ne],
            )?;
            softmax_in_place(&mut scratch.router[..ne]);
            let mut ranked: Vec<(usize, f32)> =
                scratch.router[..ne].iter().copied().enumerate().collect();
            ranked.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
            let topk = cfg.n_expert_used.min(ne);
            ranked.truncate(topk);
            let wsum: f32 = ranked.iter().map(|&(_, w)| w).sum();
            if wsum > 0.0 {
                for item in ranked.iter_mut() {
                    item.1 /= wsum;
                }
            }
            scratch.ffn_out[..n_embd].fill(0.0);
            let gate_view = mat_view(gguf, &format!("{lp}ffn_gate_exps.weight"))?;
            let up_view = mat_view(gguf, &format!("{lp}ffn_up_exps.weight"))?;
            let down_view = mat_view(gguf, &format!("{lp}ffn_down_exps.weight"))?;
            for (e, w) in ranked {
                matvec_view(
                    &gate_view,
                    e * ffe,
                    &scratch.norm[..n_embd],
                    &mut scratch.ffn_gate[..ffe],
                )?;
                matvec_view(
                    &up_view,
                    e * ffe,
                    &scratch.norm[..n_embd],
                    &mut scratch.ffn_up[..ffe],
                )?;
                for i in 0..ffe {
                    scratch.ffn_act[i] = silu(scratch.ffn_gate[i]) * scratch.ffn_up[i];
                }
                matvec_view(
                    &down_view,
                    e * n_embd,
                    &scratch.ffn_act[..ffe],
                    &mut scratch.expert_tmp[..n_embd],
                )?;
                for i in 0..n_embd {
                    scratch.ffn_out[i] += w * scratch.expert_tmp[i];
                }
            }
            for i in 0..n_embd {
                scratch.x[i] += scratch.ffn_out[i];
            }
        } else {
            let ff = cfg.n_ff;
            matvec(
                gguf,
                &format!("{lp}ffn_gate.weight"),
                &scratch.norm[..n_embd],
                &mut scratch.ffn_gate[..ff],
            )?;
            matvec(
                gguf,
                &format!("{lp}ffn_up.weight"),
                &scratch.norm[..n_embd],
                &mut scratch.ffn_up[..ff],
            )?;
            for i in 0..ff {
                scratch.ffn_act[i] = silu(scratch.ffn_gate[i]) * scratch.ffn_up[i];
            }
            matvec(
                gguf,
                &format!("{lp}ffn_down.weight"),
                &scratch.ffn_act[..ff],
                &mut scratch.ffn_out[..n_embd],
            )?;
            for i in 0..n_embd {
                scratch.x[i] += scratch.ffn_out[i];
            }
        }
    }
    kv.pos = pos + 1;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_impl(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    kv: &mut KvCache,
    layers: &[Layer1D],
    output_norm: &[f32],
    rope_freqs: &[f32],
    rope_attn_factor: f32,
    tied_output: bool,
    scratch: &mut Scratch,
    token: u32,
    pos: usize,
    need_logits: bool,
) -> Result<(), EngineError> {
    forward_layers(
        gguf,
        cfg,
        kv,
        layers,
        rope_freqs,
        rope_attn_factor,
        scratch,
        token,
        pos,
    )?;
    if !need_logits {
        return Ok(());
    }
    let n_embd = cfg.n_embd;

    // --- Output head ---
    rmsnorm(
        &scratch.x[..n_embd],
        output_norm,
        cfg.rms_eps,
        &mut scratch.norm[..n_embd],
    );
    let out_name = if tied_output {
        "token_embd.weight"
    } else {
        "output.weight"
    };
    matvec(
        gguf,
        out_name,
        &scratch.norm[..n_embd],
        &mut scratch.logits[..cfg.n_vocab],
    )?;
    if let Some(s) = cfg.logit_scale {
        for l in scratch.logits.iter_mut() {
            *l *= s;
        }
    }
    if let Some(cap) = cfg.final_logit_softcap {
        for l in scratch.logits.iter_mut() {
            *l = cap * (*l / cap).tanh();
        }
    }
    Ok(())
}
