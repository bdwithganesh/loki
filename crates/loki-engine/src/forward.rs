//! CPU forward pass for llama-family dense and MoE transformer models.

use std::cmp::Ordering;
use std::f64::consts::PI;
use std::sync::Arc;

use half::f16;
use loki_gguf::quant::{dequantize_row, dot_row};
use loki_gguf::{GgmlType, GgufFile};
use rayon::prelude::*;

use crate::config::{ModelConfig, RopeScaling};
use crate::weights::{layer_flags, load_optional_vector, load_vector, validate_model, LayerFlags};
use crate::EngineError;

/// Hard ceiling on KV cache allocation (bytes) to reject absurd `--ctx-size` values.
const MAX_KV_BYTES: usize = 64 * 1024 * 1024 * 1024;

/// Maximum number of prompt tokens processed together by the CPU prefill path.
pub(crate) const CPU_BATCH_MAX: usize = 32;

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
    attn_k_f32: Vec<f32>,
    attn_v_f32: Vec<f32>,
}

/// Activations for one chunk of up to [`CPU_BATCH_MAX`] prompt tokens.
/// Every buffer is laid out token-major: `[batch, row_dim]`.
struct BatchScratch {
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
    scores: Vec<f32>,
    attn_k_f32: Vec<f32>,
    attn_v_f32: Vec<f32>,
}

impl BatchScratch {
    fn new(cfg: &ModelConfig, capacity: usize) -> Self {
        let b = CPU_BATCH_MAX;
        let kv_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        Self {
            x: vec![0.0; b * cfg.n_embd],
            norm: vec![0.0; b * cfg.n_embd],
            q: vec![0.0; b * cfg.q_dim()],
            k: vec![0.0; b * kv_dim],
            v: vec![0.0; b * v_dim],
            attn: vec![0.0; b * cfg.o_dim()],
            attn_out: vec![0.0; b * cfg.n_embd],
            ffn_gate: vec![0.0; b * cfg.n_ff],
            ffn_up: vec![0.0; b * cfg.n_ff],
            ffn_act: vec![0.0; b * cfg.n_ff],
            ffn_out: vec![0.0; b * cfg.n_embd],
            scores: vec![0.0; capacity],
            attn_k_f32: vec![0.0; capacity * cfg.key_len],
            attn_v_f32: vec![0.0; capacity * cfg.value_len],
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn has_avx2_fma() -> bool {
    false
}

/// Whether `dot_row` dispatches to the fused SIMD dequant+dot kernels.
#[inline]
fn dot_row_uses_simd(ty: GgmlType) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        matches!(
            ty,
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q6_K
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ty;
        false
    }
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
            attn_k_f32: vec![0.0; capacity * cfg.key_len],
            attn_v_f32: vec![0.0; capacity * cfg.value_len],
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
    batch_scratch: Option<BatchScratch>,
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
            batch_scratch: None,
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

    fn validate_batch(&self, tokens: &[u32], start_pos: usize) -> Result<usize, EngineError> {
        if start_pos != self.kv.pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {start_pos}",
                self.kv.pos
            )));
        }
        for &token in tokens {
            if token as usize >= self.cfg.n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        let end = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| EngineError::Inference("KV cache position overflow".to_string()))?;
        if end > self.kv.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.kv.capacity,
            });
        }
        Ok(end)
    }

    /// Batched CPU prompt prefill for dense models.
    ///
    /// Processes `tokens` in chunks of up to [`CPU_BATCH_MAX`], reusing each
    /// dequantized weight row across all tokens in the chunk. Returns the final
    /// token's logits when `need_last_logits` is true. MoE models fall back to
    /// the sequential token loop.
    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        self.validate_batch(tokens, start_pos)?;
        if tokens.is_empty() {
            return Ok(None);
        }
        if self.cfg.is_moe() {
            let mut last = None;
            for (i, &token) in tokens.iter().enumerate() {
                let want = need_last_logits && i + 1 == tokens.len();
                self.forward_inner(token, start_pos + i, want)?;
                if want {
                    last = Some(self.scratch.logits[..self.cfg.n_vocab].to_vec());
                }
            }
            return Ok(last);
        }

        let n_embd = self.cfg.n_embd;
        let Runner {
            gguf,
            cfg,
            kv,
            layers,
            output_norm,
            rope_freqs,
            rope_attn_factor,
            tied_output,
            scratch,
            batch_scratch,
        } = self;
        if batch_scratch.is_none() {
            *batch_scratch = Some(BatchScratch::new(cfg, kv.capacity));
        }
        let bs = batch_scratch.as_mut().unwrap();
        let gguf: &GgufFile = gguf;
        let cfg: &ModelConfig = cfg;
        let layers: &[Layer1D] = layers;
        let rope_freqs: &[f32] = rope_freqs;

        let mut pos = start_pos;
        let mut idx = 0usize;
        let mut last_len = 0usize;
        while idx < tokens.len() {
            let b = (tokens.len() - idx).min(CPU_BATCH_MAX);
            run_batch_chunk(
                gguf,
                cfg,
                kv,
                layers,
                rope_freqs,
                *rope_attn_factor,
                bs,
                &tokens[idx..idx + b],
                pos,
            )?;
            pos += b;
            idx += b;
            last_len = b;
        }

        if need_last_logits {
            let last_off = (last_len - 1) * n_embd;
            scratch.x[..n_embd].copy_from_slice(&bs.x[last_off..last_off + n_embd]);
            output_head_from_scratch(gguf, cfg, output_norm, *tied_output, scratch)?;
            Ok(Some(scratch.logits[..cfg.n_vocab].to_vec()))
        } else {
            Ok(None)
        }
    }

    /// Batched CPU prefix for hybrid offload: embeds `tokens`, runs layers
    /// `0..n_layers` (updating the CPU KV cache) and returns flattened
    /// `[tokens, n_embd]` residual hidden states for the GPU suffix.
    /// MoE models fall back to the sequential per-token prefix path.
    pub fn forward_prefix_hidden_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        n_layers: usize,
    ) -> Result<Vec<f32>, EngineError> {
        self.validate_batch(tokens, start_pos)?;
        if n_layers > self.cfg.n_layer {
            return Err(EngineError::Inference(format!(
                "requested {n_layers} prefix layers but the model has {}",
                self.cfg.n_layer
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let n_embd = self.cfg.n_embd;
        if self.cfg.is_moe() {
            let mut out = Vec::with_capacity(tokens.len() * n_embd);
            for (i, &token) in tokens.iter().enumerate() {
                let hidden = self.forward_prefix_hidden(token, start_pos + i, n_layers)?;
                out.extend_from_slice(&hidden);
            }
            return Ok(out);
        }

        let out_len = tokens.len().checked_mul(n_embd).ok_or_else(|| {
            EngineError::Inference("prefix hidden output size overflow".to_string())
        })?;
        let mut out = vec![0.0f32; out_len];
        let Runner {
            gguf,
            cfg,
            kv,
            layers,
            rope_freqs,
            rope_attn_factor,
            batch_scratch,
            ..
        } = self;
        if batch_scratch.is_none() {
            *batch_scratch = Some(BatchScratch::new(cfg, kv.capacity));
        }
        let bs = batch_scratch.as_mut().unwrap();
        let gguf: &GgufFile = gguf;
        let cfg: &ModelConfig = cfg;
        let rope_freqs: &[f32] = rope_freqs;

        let mut idx = 0usize;
        let mut pos = start_pos;
        while idx < tokens.len() {
            let b = (tokens.len() - idx).min(CPU_BATCH_MAX);
            run_batch_chunk(
                gguf,
                cfg,
                kv,
                &layers[..n_layers],
                rope_freqs,
                *rope_attn_factor,
                bs,
                &tokens[idx..idx + b],
                pos,
            )?;
            out[idx * n_embd..(idx + b) * n_embd].copy_from_slice(&bs.x[..b * n_embd]);
            idx += b;
            pos += b;
        }
        Ok(out)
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

#[derive(Clone, Copy)]
struct MatView<'a> {
    bytes: &'a [u8],
    rows: usize,
    cols: usize,
    ty: GgmlType,
    row_bytes: usize,
}

struct SendPtr(*mut f32);
// SAFETY: callers guarantee each parallel task writes a unique, live index.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[inline]
    unsafe fn write(&self, idx: usize, value: f32) {
        *self.0.add(idx) = value;
    }
}

/// Minimum weight bytes in a projection before row-parallel execution on the
/// low-latency decode pool. Below this, waking workers costs more than the
/// serial row loop (tiny K/V projections, small models' short matrices).
const PARALLEL_MIN_BYTES: usize = 128 * 1024;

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
    let work_bytes = out.len().saturating_mul(rb);
    if work_bytes >= PARALLEL_MIN_BYTES && out.len() > 1 {
        let out_ptr = SendPtr(out.as_mut_ptr());
        let err_slot: std::sync::Mutex<Option<EngineError>> = std::sync::Mutex::new(None);
        crate::par::parallel_for(out.len(), |o| {
            let start = (row_start + o) * rb;
            let row = &bytes[start..start + rb];
            match dot_row(ty, row, x) {
                // SAFETY: `o` is unique within this parallel job and `out` is
                // valid for the duration of the call.
                Ok(v) => unsafe {
                    out_ptr.write(o, v);
                },
                Err(e) => {
                    let mut slot = err_slot.lock().unwrap_or_else(|p| p.into_inner());
                    if slot.is_none() {
                        *slot = Some(EngineError::from(e));
                    }
                }
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
    } else {
        for (o, dst) in out.iter_mut().enumerate() {
            let start = (row_start + o) * rb;
            let row = &bytes[start..start + rb];
            *dst = dot_row(ty, row, x)?;
        }
    }
    Ok(())
}

/// Compute several independent matvecs sharing the same input vector in one
/// parallel region (`(name, out)` matrices must all have `x.len()` columns and
/// `out.len()` rows).
fn matvec_many(
    gguf: &GgufFile,
    outputs: &mut [(&str, &mut [f32])],
    x: &[f32],
) -> Result<(), EngineError> {
    if outputs.is_empty() {
        return Ok(());
    }
    let mut views: Vec<MatView<'_>> = Vec::with_capacity(outputs.len());
    for (name, out) in outputs.iter() {
        let view = mat_view(gguf, name)?;
        if x.len() != view.cols {
            return Err(EngineError::Inference(format!(
                "matvec '{name}': input length {} does not match columns {}",
                x.len(),
                view.cols
            )));
        }
        if out.len() != view.rows {
            return Err(EngineError::Inference(format!(
                "matvec '{name}': output length {} does not match rows {}",
                out.len(),
                view.rows
            )));
        }
        views.push(view);
    }
    let work_bytes: usize = views
        .iter()
        .map(|v| v.rows.saturating_mul(v.row_bytes))
        .sum();
    let total_rows: usize = views.iter().map(|v| v.rows).sum();

    if work_bytes >= PARALLEL_MIN_BYTES && total_rows > 1 {
        let mut ptrs = Vec::with_capacity(views.len());
        let mut offsets = Vec::with_capacity(views.len());
        let mut total = 0usize;
        for (i, (_, out)) in outputs.iter_mut().enumerate() {
            ptrs.push(SendPtr(out.as_mut_ptr()));
            offsets.push(total);
            total += views[i].rows;
        }
        let err_slot: std::sync::Mutex<Option<EngineError>> = std::sync::Mutex::new(None);
        crate::par::parallel_for(total, |row| {
            let mut b = 0usize;
            while b + 1 < offsets.len() && row >= offsets[b + 1] {
                b += 1;
            }
            let local = row - offsets[b];
            let view = &views[b];
            let start = local * view.row_bytes;
            let r = &view.bytes[start..start + view.row_bytes];
            match dot_row(view.ty, r, x) {
                // SAFETY: each global row maps to a unique output slot.
                Ok(v) => unsafe {
                    ptrs[b].write(local, v);
                },
                Err(e) => {
                    let mut slot = err_slot.lock().unwrap_or_else(|p| p.into_inner());
                    if slot.is_none() {
                        *slot = Some(EngineError::from(e));
                    }
                }
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
    } else {
        for (view, (_, out)) in views.iter().zip(outputs.iter_mut()) {
            for (local, dst) in out.iter_mut().enumerate() {
                let start = local * view.row_bytes;
                let r = &view.bytes[start..start + view.row_bytes];
                *dst = dot_row(view.ty, r, x)?;
            }
        }
    }
    Ok(())
}

/// Straightforward 8-way unrolled scalar f32 dot (portable fallback).
/// `w_row` is already dequantized and stays hot in L1 across the batch tokens.
#[inline]
fn dot_f32_row(weights: &[f32], x: &[f32]) -> f32 {
    debug_assert_eq!(weights.len(), x.len());
    let n = weights.len();
    let mut s0 = 0f32;
    let mut s1 = 0f32;
    let mut s2 = 0f32;
    let mut s3 = 0f32;
    let mut s4 = 0f32;
    let mut s5 = 0f32;
    let mut s6 = 0f32;
    let mut s7 = 0f32;
    let mut i = 0usize;
    while i + 8 <= n {
        s0 += weights[i] * x[i];
        s1 += weights[i + 1] * x[i + 1];
        s2 += weights[i + 2] * x[i + 2];
        s3 += weights[i + 3] * x[i + 3];
        s4 += weights[i + 4] * x[i + 4];
        s5 += weights[i + 5] * x[i + 5];
        s6 += weights[i + 6] * x[i + 6];
        s7 += weights[i + 7] * x[i + 7];
        i += 8;
    }
    let mut acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    while i < n {
        acc += weights[i] * x[i];
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_row_avx2(weights: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(weights.len(), x.len());
    let n = weights.len();
    let wp = weights.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let w0 = _mm256_loadu_ps(wp.add(i));
        let x0 = _mm256_loadu_ps(xp.add(i));
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        let w1 = _mm256_loadu_ps(wp.add(i + 8));
        let x1 = _mm256_loadu_ps(xp.add(i + 8));
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
        i += 16;
    }
    if i + 8 <= n {
        let w0 = _mm256_loadu_ps(wp.add(i));
        let x0 = _mm256_loadu_ps(xp.add(i));
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        i += 8;
    }
    let sum = _mm256_add_ps(acc0, acc1);
    let lo = _mm256_castps256_ps128(sum);
    let hi = _mm256_extractf128_ps::<1>(sum);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let hi2 = _mm_movehl_ps(s2, s2);
    let total = _mm_add_ss(s2, hi2);
    let mut acc = _mm_cvtss_f32(total);
    while i < n {
        acc += *wp.add(i) * *xp.add(i);
        i += 1;
    }
    acc
}

type DotF32Fn = unsafe fn(&[f32], &[f32]) -> f32;

unsafe fn dot_f32_row_scalar_entry(weights: &[f32], x: &[f32]) -> f32 {
    dot_f32_row(weights, x)
}

fn select_dot_f32_fn() -> DotF32Fn {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return dot_f32_row_avx2;
        }
    }
    dot_f32_row_scalar_entry
}

/// Batched matrix-vector product over `batch` tokens sharing one weight read.
///
/// `x` is laid out as `[batch, cols]`, and `out` as `[batch, out_rows]` where
/// `out_rows = out.len() / batch` (the rows `row_start..row_start + out_rows`
/// of the matrix, each dot-producted against all batch tokens). Each weight
/// row is dequantized once into a reusable f32 buffer before the batch dots.
fn matmul_batch_view(
    view: &MatView<'_>,
    row_start: usize,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
) -> Result<(), EngineError> {
    if batch == 0 {
        return Err(EngineError::Inference(
            "matmul_batch_view: batch must be non-zero".to_string(),
        ));
    }
    if out.len() % batch != 0 {
        return Err(EngineError::Inference(format!(
            "matmul_batch_view: output length {} is not divisible by batch {batch}",
            out.len()
        )));
    }
    let rows = out.len() / batch;
    let row_end = row_start.checked_add(rows);
    if row_end.is_none() || row_end.unwrap() > view.rows {
        return Err(EngineError::Inference(format!(
            "matmul_batch_view rows {row_start}..{} exceed matrix rows {}",
            row_start.saturating_add(rows),
            view.rows
        )));
    }
    let expected_x = batch.checked_mul(view.cols).ok_or_else(|| {
        EngineError::Inference("matmul_batch_view: input size overflow".to_string())
    })?;
    if x.len() != expected_x {
        return Err(EngineError::Inference(format!(
            "matmul_batch_view input length {} does not match batch {batch} * columns {}",
            x.len(),
            view.cols
        )));
    }
    if rows == 0 {
        return Ok(());
    }
    if batch == 1 {
        // Preserve the specialized decode path (and SIMD dot_row kernels).
        return matvec_view(view, row_start, x, out);
    }

    let cols = view.cols;
    let rb = view.row_bytes;
    let ty = view.ty;
    let bytes = view.bytes;
    let dot = select_dot_f32_fn();
    // For small batches, fused SIMD `dot_row` kernels are still faster for the
    // types they support (their dequantization is vectorized per token); use
    // the sequential matvec path there so short prompts do not regress.
    if batch < 8 && dot_row_uses_simd(ty) && has_avx2_fma() {
        for b in 0..batch {
            matvec_view(
                view,
                row_start,
                &x[b * cols..(b + 1) * cols],
                &mut out[b * rows..(b + 1) * rows],
            )?;
        }
        return Ok(());
    }
    // Dequantizing a weight row costs roughly its byte size; each batch dot is
    // a few f32 ops per column. Only parallelize when either term is large
    // enough to amortize waking worker threads and the transpose scratch.
    let dequant_work = rows.saturating_mul(rb);
    let dot_work = rows.saturating_mul(batch.saturating_mul(cols).saturating_mul(4));
    if dequant_work >= 4 * 1024 * 1024 || dot_work >= 32 * 1024 * 1024 {
        // Parallel over output rows. Each worker owns a row-major temporary
        // buffer for its assigned rows and reuses one dequantized row buffer.
        let mut tmp = vec![0f32; out.len()];
        let results: Vec<Result<(), EngineError>> = tmp
            .par_chunks_mut(batch)
            .enumerate()
            .map_init(
                || vec![0.0f32; cols],
                |w_row, (o, dst)| -> Result<(), EngineError> {
                    let start = (row_start + o) * rb;
                    let row = &bytes[start..start + rb];
                    dequantize_row(ty, row, w_row)?;
                    for (b, slot) in dst.iter_mut().enumerate() {
                        let xb = &x[b * cols..(b + 1) * cols];
                        // SAFETY: `dot` was selected with its required CPU
                        // features at runtime (or is the scalar fallback).
                        *slot = unsafe { dot(w_row, xb) };
                    }
                    Ok(())
                },
            )
            .collect();
        for r in results {
            r?;
        }
        // Transpose [rows, batch] -> [batch, rows] in cache-friendly row blocks.
        const ROW_BLOCK: usize = 16;
        let mut o0 = 0usize;
        while o0 < rows {
            let o1 = (o0 + ROW_BLOCK).min(rows);
            for b in 0..batch {
                let dst = &mut out[b * rows + o0..b * rows + o1];
                for (idx, o) in (o0..o1).enumerate() {
                    dst[idx] = tmp[o * batch + b];
                }
            }
            o0 = o1;
        }
    } else {
        let mut w_row = vec![0.0f32; cols];
        for o in 0..rows {
            let start = (row_start + o) * rb;
            let row = &bytes[start..start + rb];
            dequantize_row(ty, row, &mut w_row)?;
            for b in 0..batch {
                let xb = &x[b * cols..(b + 1) * cols];
                // SAFETY: `dot` was selected with its required CPU features at
                // runtime (or is the scalar fallback).
                out[b * rows + o] = unsafe { dot(&w_row, xb) };
            }
        }
    }
    Ok(())
}

fn matmul_batch(
    gguf: &GgufFile,
    name: &str,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
) -> Result<(), EngineError> {
    let view = mat_view(gguf, name)?;
    let expected = view
        .rows
        .checked_mul(batch)
        .ok_or_else(|| EngineError::Inference(format!("matmul '{name}': output size overflow")))?;
    if out.len() != expected {
        return Err(EngineError::Inference(format!(
            "matmul '{name}': output length {} does not match batch {batch} * rows {}",
            out.len(),
            view.rows
        )));
    }
    matmul_batch_view(&view, 0, x, batch, out)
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

/// Convert f16 KV cache rows to f32 using F16C when available.
#[inline]
fn convert_f16_to_f32(src: &[f16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("f16c") {
            // SAFETY: F16C feature detected; lengths match.
            unsafe {
                convert_f16_to_f32_f16c(src, dst);
            }
            return;
        }
    }
    for (d, s) in dst.iter_mut().zip(src) {
        *d = s.to_f32();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn convert_f16_to_f32_f16c(src: &[f16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let sp = src.as_ptr() as *const u8;
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(sp.add(i * 2) as *const __m128i);
        let f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dp.add(i), f);
        i += 8;
    }
    while i < n {
        *dp.add(i) = f16::from_bits(*(sp.add(i * 2) as *const u16)).to_f32();
        i += 1;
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
    k_buf: &mut [f32],
    v_buf: &mut [f32],
) {
    let n_head = cfg.n_head;
    let group = cfg.gqa_group();
    let kd = cfg.key_len;
    let vd = cfg.value_len;
    let k_dim = cfg.n_head_kv * kd;
    let v_dim = cfg.n_head_kv * vd;
    let scale = 1.0 / (kd as f32).sqrt();
    let n = pos + 1;
    debug_assert!(k_buf.len() >= n * kd);
    debug_assert!(v_buf.len() >= n * vd);

    for kvh in 0..cfg.n_head_kv {
        // Gather this KV head's prefix once in contiguous f32 arrays; all query
        // heads in its GQA group reuse them instead of converting f16 per head.
        for t in 0..n {
            let k_off = t * k_dim + kvh * kd;
            convert_f16_to_f32(
                &k_cache[k_off..k_off + kd],
                &mut k_buf[t * kd..(t + 1) * kd],
            );
            let v_off = t * v_dim + kvh * vd;
            convert_f16_to_f32(
                &v_cache[v_off..v_off + vd],
                &mut v_buf[t * vd..(t + 1) * vd],
            );
        }
        let h0 = kvh * group;
        let h1 = ((kvh + 1) * group).min(n_head);
        for h in h0..h1 {
            let qh = &q[h * kd..(h + 1) * kd];
            for t in 0..n {
                let kb = &k_buf[t * kd..(t + 1) * kd];
                let mut dot = 0f32;
                for i in 0..kd {
                    dot += qh[i] * kb[i];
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
                let vb = &v_buf[t * vd..(t + 1) * vd];
                for i in 0..vd {
                    oh[i] += w * vb[i];
                }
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
        let q_name = format!("{lp}attn_q.weight");
        let k_name = format!("{lp}attn_k.weight");
        let v_name = format!("{lp}attn_v.weight");
        matvec_many(
            gguf,
            &mut [
                (&q_name, &mut scratch.q[..cfg.q_dim()]),
                (&k_name, &mut scratch.k[..k_len]),
                (&v_name, &mut scratch.v[..v_len]),
            ],
            &scratch.norm[..n_embd],
        )?;
        if let Some(b) = &layer.q_bias {
            add_in_place(&mut scratch.q, b);
        }
        if let Some(b) = &layer.k_bias {
            add_in_place(&mut scratch.k[..k_len], b);
        }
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
                &mut scratch.attn_k_f32,
                &mut scratch.attn_v_f32,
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
            let gate_name = format!("{lp}ffn_gate.weight");
            let up_name = format!("{lp}ffn_up.weight");
            matvec_many(
                gguf,
                &mut [
                    (&gate_name, &mut scratch.ffn_gate[..ff]),
                    (&up_name, &mut scratch.ffn_up[..ff]),
                ],
                &scratch.norm[..n_embd],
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

fn output_head_from_scratch(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    output_norm: &[f32],
    tied_output: bool,
    scratch: &mut Scratch,
) -> Result<(), EngineError> {
    let n_embd = cfg.n_embd;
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

#[allow(clippy::too_many_arguments)]
fn run_batch_chunk(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    kv: &mut KvCache,
    layers: &[Layer1D],
    rope_freqs: &[f32],
    rope_attn_factor: f32,
    bs: &mut BatchScratch,
    tokens: &[u32],
    start_pos: usize,
) -> Result<(), EngineError> {
    debug_assert!(!cfg.is_moe());
    let batch = tokens.len();
    debug_assert!(batch > 0 && batch <= CPU_BATCH_MAX);
    let n_embd = cfg.n_embd;
    let q_dim = cfg.q_dim();
    let o_dim = cfg.o_dim();
    let k_len = cfg.n_head_kv * cfg.key_len;
    let v_len = cfg.n_head_kv * cfg.value_len;
    let ff = cfg.n_ff;

    for (b, &token) in tokens.iter().enumerate() {
        let embed = gguf.tensor_row_f32("token_embd.weight", token as usize)?;
        if embed.len() != n_embd {
            return Err(EngineError::Inference(
                "embedding row has unexpected length".into(),
            ));
        }
        bs.x[b * n_embd..(b + 1) * n_embd].copy_from_slice(&embed);
    }

    for (l, layer) in layers.iter().enumerate() {
        let lp = format!("blk.{l}.");

        // --- Attention block ---
        for b in 0..batch {
            let x = &bs.x[b * n_embd..(b + 1) * n_embd];
            let norm = &mut bs.norm[b * n_embd..(b + 1) * n_embd];
            rmsnorm(x, &layer.attn_norm, cfg.rms_eps, norm);
        }
        matmul_batch(
            gguf,
            &format!("{lp}attn_q.weight"),
            &bs.norm[..batch * n_embd],
            batch,
            &mut bs.q[..batch * q_dim],
        )?;
        if let Some(bias) = &layer.q_bias {
            for b in 0..batch {
                add_in_place(&mut bs.q[b * q_dim..(b + 1) * q_dim], bias);
            }
        }
        matmul_batch(
            gguf,
            &format!("{lp}attn_k.weight"),
            &bs.norm[..batch * n_embd],
            batch,
            &mut bs.k[..batch * k_len],
        )?;
        if let Some(bias) = &layer.k_bias {
            for b in 0..batch {
                add_in_place(&mut bs.k[b * k_len..(b + 1) * k_len], bias);
            }
        }
        matmul_batch(
            gguf,
            &format!("{lp}attn_v.weight"),
            &bs.norm[..batch * n_embd],
            batch,
            &mut bs.v[..batch * v_len],
        )?;
        if let Some(bias) = &layer.v_bias {
            for b in 0..batch {
                add_in_place(&mut bs.v[b * v_len..(b + 1) * v_len], bias);
            }
        }
        if let Some(w) = &layer.q_norm {
            for b in 0..batch {
                rmsnorm_heads_inplace(
                    &mut bs.q[b * q_dim..(b + 1) * q_dim],
                    cfg.n_head,
                    cfg.key_len,
                    w,
                    cfg.rms_eps,
                );
            }
        }
        if let Some(w) = &layer.k_norm {
            for b in 0..batch {
                rmsnorm_heads_inplace(
                    &mut bs.k[b * k_len..(b + 1) * k_len],
                    cfg.n_head_kv,
                    cfg.key_len,
                    w,
                    cfg.rms_eps,
                );
            }
        }
        for b in 0..batch {
            let pos = start_pos + b;
            apply_rope(
                &mut bs.q[b * q_dim..(b + 1) * q_dim],
                cfg.n_head,
                cfg.key_len,
                cfg.rope_dim,
                pos,
                rope_freqs,
                rope_attn_factor,
            );
            apply_rope(
                &mut bs.k[b * k_len..(b + 1) * k_len],
                cfg.n_head_kv,
                cfg.key_len,
                cfg.rope_dim,
                pos,
                rope_freqs,
                rope_attn_factor,
            );
            let k_base = kv.k_layer_base(l) + pos * kv.k_dim;
            let v_base = kv.v_layer_base(l) + pos * kv.v_dim;
            for i in 0..kv.k_dim {
                kv.k[k_base + i] = f16::from_f32(bs.k[b * k_len + i]);
            }
            for i in 0..kv.v_dim {
                kv.v[v_base + i] = f16::from_f32(bs.v[b * v_len + i]);
            }
        }
        for b in 0..batch {
            let pos = start_pos + b;
            let k_start = kv.k_layer_base(l);
            let k_end = k_start + kv.capacity * kv.k_dim;
            let v_start = kv.v_layer_base(l);
            let v_end = v_start + kv.capacity * kv.v_dim;
            attention(
                &bs.q[b * q_dim..(b + 1) * q_dim],
                &kv.k[k_start..k_end],
                &kv.v[v_start..v_end],
                cfg,
                pos,
                &mut bs.scores,
                &mut bs.attn[b * o_dim..(b + 1) * o_dim],
                &mut bs.attn_k_f32,
                &mut bs.attn_v_f32,
            );
        }
        matmul_batch(
            gguf,
            &format!("{lp}attn_output.weight"),
            &bs.attn[..batch * o_dim],
            batch,
            &mut bs.attn_out[..batch * n_embd],
        )?;
        if let Some(bias) = &layer.o_bias {
            for b in 0..batch {
                add_in_place(&mut bs.attn_out[b * n_embd..(b + 1) * n_embd], bias);
            }
        }
        for i in 0..batch * n_embd {
            bs.x[i] += bs.attn_out[i];
        }

        // --- Dense feed-forward block ---
        for b in 0..batch {
            let x = &bs.x[b * n_embd..(b + 1) * n_embd];
            let norm = &mut bs.norm[b * n_embd..(b + 1) * n_embd];
            rmsnorm(x, &layer.ffn_norm, cfg.rms_eps, norm);
        }
        matmul_batch(
            gguf,
            &format!("{lp}ffn_gate.weight"),
            &bs.norm[..batch * n_embd],
            batch,
            &mut bs.ffn_gate[..batch * ff],
        )?;
        matmul_batch(
            gguf,
            &format!("{lp}ffn_up.weight"),
            &bs.norm[..batch * n_embd],
            batch,
            &mut bs.ffn_up[..batch * ff],
        )?;
        for i in 0..batch * ff {
            bs.ffn_act[i] = silu(bs.ffn_gate[i]) * bs.ffn_up[i];
        }
        matmul_batch(
            gguf,
            &format!("{lp}ffn_down.weight"),
            &bs.ffn_act[..batch * ff],
            batch,
            &mut bs.ffn_out[..batch * n_embd],
        )?;
        for i in 0..batch * n_embd {
            bs.x[i] += bs.ffn_out[i];
        }
    }
    kv.pos = start_pos + batch;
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
    output_head_from_scratch(gguf, cfg, output_norm, tied_output, scratch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use loki_gguf::quant_convert::encode_f32;

    fn make_values(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = ((i.wrapping_mul(37).wrapping_add(seed * 13)) % 101) as f32;
                (v - 50.0) / 50.0
            })
            .collect()
    }

    #[test]
    fn matmul_batch_matches_matvec_for_types_and_batches() {
        let cols = 256usize;
        let rows = 6usize;
        let row_start = 2usize;
        let sub_rows = 3usize;
        let weights = make_values(rows * cols, 1);
        for ty in [GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q4_K] {
            let bytes = encode_f32(&weights, ty).unwrap();
            let rb = cols / ty.block_size() * ty.type_size();
            assert_eq!(bytes.len(), rows * rb, "{ty:?}");
            let view = MatView {
                bytes: &bytes,
                rows,
                cols,
                ty,
                row_bytes: rb,
            };
            for &batch in &[1usize, 2, 5, 8] {
                let x = make_values(batch * cols, 2 + batch);
                let mut out = vec![0.0f32; batch * sub_rows];
                matmul_batch_view(&view, row_start, &x, batch, &mut out).unwrap();
                let mut expected = vec![0.0f32; batch * sub_rows];
                for b in 0..batch {
                    matvec_view(
                        &view,
                        row_start,
                        &x[b * cols..(b + 1) * cols],
                        &mut expected[b * sub_rows..(b + 1) * sub_rows],
                    )
                    .unwrap();
                }
                if batch == 1 {
                    assert_eq!(out, expected, "{ty:?} batch 1 must match exactly");
                }
                let max_diff = out
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff <= 1e-4,
                    "{ty:?} batch {batch}: max diff {max_diff}"
                );
            }
        }
    }

    #[test]
    fn matmul_batch_parallel_path_matches_rowwise() {
        let cols = 256usize;
        let rows = 600usize;
        let row_start = 10usize;
        let sub_rows = 500usize;
        let batch = 8usize;
        let ty = GgmlType::Q8_0;
        let weights = make_values(rows * cols, 3);
        let bytes = encode_f32(&weights, ty).unwrap();
        let rb = cols / ty.block_size() * ty.type_size();
        let view = MatView {
            bytes: &bytes,
            rows,
            cols,
            ty,
            row_bytes: rb,
        };
        let x = make_values(batch * cols, 4);
        let mut out = vec![0.0f32; batch * sub_rows];
        matmul_batch_view(&view, row_start, &x, batch, &mut out).unwrap();
        // Row-wise reference using the parallel matvec path (large matrix).
        let mut expected = vec![0.0f32; batch * sub_rows];
        for b in 0..batch {
            matvec_view(
                &view,
                row_start,
                &x[b * cols..(b + 1) * cols],
                &mut expected[b * sub_rows..(b + 1) * sub_rows],
            )
            .unwrap();
        }
        let max_diff = out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-4, "parallel batch max diff {max_diff}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn dot_avx2_matches_scalar() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        for &n in &[1usize, 3, 7, 8, 15, 16, 17, 31, 256, 896] {
            let w = make_values(n, 7);
            let x = make_values(n, 8);
            let scalar = dot_f32_row(&w, &x);
            let avx = unsafe { dot_f32_row_avx2(&w, &x) };
            let tol = 1e-4 * (1.0 + scalar.abs());
            assert!(
                (scalar - avx).abs() <= tol,
                "n={n}: scalar {scalar} avx2 {avx} diff {}",
                (scalar - avx).abs()
            );
        }
    }

    #[test]
    fn matmul_batch_rejects_bad_shapes() {
        let cols = 64usize;
        let rows = 4usize;
        let ty = GgmlType::F32;
        let weights = make_values(rows * cols, 5);
        let bytes = encode_f32(&weights, ty).unwrap();
        let view = MatView {
            bytes: &bytes,
            rows,
            cols,
            ty,
            row_bytes: cols * 4,
        };
        let x_ok = vec![0.0f32; 2 * cols];
        let mut out_ok = vec![0.0f32; 2 * 2];
        assert!(matmul_batch_view(&view, 0, &x_ok, 0, &mut vec![]).is_err());
        let mut out_bad_len = vec![0.0f32; 5];
        assert!(matmul_batch_view(&view, 0, &x_ok, 2, &mut out_bad_len).is_err());
        let x_bad = vec![0.0f32; cols];
        assert!(matmul_batch_view(&view, 0, &x_bad, 2, &mut out_ok).is_err());
        let mut out_too_many = vec![0.0f32; 2 * 3];
        assert!(matmul_batch_view(&view, 2, &x_ok, 2, &mut out_too_many).is_err());
        // Valid boundary: last two rows.
        matmul_batch_view(&view, 2, &x_ok, 2, &mut out_ok).unwrap();
    }
}
