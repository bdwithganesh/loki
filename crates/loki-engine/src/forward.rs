//! CPU forward pass for llama-family dense and MoE transformer models.

use std::f64::consts::PI;
use std::sync::Arc;

use half::f16;
use loki_gguf::quant::{dequantize_row, dot_row, dot_simd_supported, simd_backend, SimdBackend};
use loki_gguf::{GgmlType, GgufFile};
use rayon::prelude::*;

use crate::config::{split_rotary_pairs, KvCacheType, ModelConfig, RopeScaling};
use crate::dense_tier::DenseHostTier;
use crate::moe::{route_logits, softmax_in_place};
use crate::weights::{layer_flags, load_optional_vector, load_vector, validate_model, LayerFlags};
use crate::EngineError;

/// Hard ceiling on KV cache allocation (bytes) to reject absurd `--ctx-size` values.
const MAX_KV_BYTES: usize = 64 * 1024 * 1024 * 1024;

/// Fallible zero-initialized allocation: reports a clean actionable error
/// instead of aborting on allocation failure.
fn alloc_zeroed<T: Clone + Default>(len: usize, what: &str) -> Result<Vec<T>, EngineError> {
    let mut out: Vec<T> = Vec::new();
    out.try_reserve_exact(len).map_err(|e| {
        EngineError::Inference(format!(
            "failed to allocate {len} elements for {what}: {e}; reduce --ctx-size / --max-concurrency or use a smaller model"
        ))
    })?;
    out.resize(len, T::default());
    Ok(out)
}

/// Maximum number of prompt tokens processed together by the CPU prefill path.
pub(crate) const CPU_BATCH_MAX: usize = 32;

#[inline]
fn read_le_u16(bytes: &[u8], off: &mut usize) -> u16 {
    let v = u16::from_le_bytes([bytes[*off], bytes[*off + 1]]);
    *off += 2;
    v
}

#[inline]
fn read_le_f32(bytes: &[u8], off: &mut usize) -> f32 {
    let v = f32::from_le_bytes([
        bytes[*off],
        bytes[*off + 1],
        bytes[*off + 2],
        bytes[*off + 3],
    ]);
    *off += 4;
    v
}

/// Per-layer KV cache stored in packed f16 (default) or symmetric int8.
///
/// int8 layout is `[layer][pos][kv_head][head_dim]` signed bytes plus one f32
/// scale per `[layer][pos][kv_head]` for K and for V separately, where
/// `scale = max_abs / 127` and `q = round(x / scale).clamp(-127, 127)`.
pub struct KvCache {
    capacity: usize,
    k_dim: usize,
    v_dim: usize,
    n_head_kv: usize,
    key_len: usize,
    value_len: usize,
    layers: usize,
    storage: KvStorage,
    pos: usize,
}

enum KvStorage {
    F16 {
        k: Vec<f16>,
        v: Vec<f16>,
    },
    Int8 {
        k: Vec<i8>,
        v: Vec<i8>,
        k_scales: Vec<f32>,
        v_scales: Vec<f32>,
    },
}

/// Quantize one KV head of `src` into `dst` (symmetric absmax int8).
///
/// Returns the dequantization scale `max_abs / 127` (0 for an all-zero or
/// non-finite head, in which case `dst` is filled with zeros).
#[inline]
pub(crate) fn quantize_head_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    debug_assert_eq!(src.len(), dst.len());
    let mut amax = 0f32;
    for &x in src {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    let scale = amax / 127.0;
    if !scale.is_finite() || scale == 0.0 {
        dst.fill(0);
        return 0.0;
    }
    let inv = 1.0 / scale;
    if !inv.is_finite() {
        dst.fill(0);
        return 0.0;
    }
    for (d, &x) in dst.iter_mut().zip(src.iter()) {
        *d = (x * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

impl KvCache {
    pub fn new(
        cfg: &ModelConfig,
        capacity: usize,
        kv_type: KvCacheType,
    ) -> Result<Self, EngineError> {
        Self::new_with_layers(cfg, capacity, kv_type, cfg.n_layer)
    }

    /// Allocate a KV cache for only `layers` layers (hybrid CPU prefix).
    pub fn new_with_layers(
        cfg: &ModelConfig,
        capacity: usize,
        kv_type: KvCacheType,
        layers: usize,
    ) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "KV cache capacity must be positive".into(),
            ));
        }
        if layers == 0 || layers > cfg.n_layer {
            return Err(EngineError::Inference(format!(
                "KV cache layer count {layers} is outside 1..={}",
                cfg.n_layer
            )));
        }
        let k_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let n_head_kv = cfg.n_head_kv;
        let overflow = || EngineError::Inference("KV cache size overflow".to_string());
        let bytes = cfg
            .kv_cache_bytes(capacity, layers, kv_type)
            .ok_or_else(overflow)?;
        if bytes > MAX_KV_BYTES {
            return Err(EngineError::Inference(format!(
                "KV cache would need {} MiB, above the {} MiB limit; reduce context_size",
                bytes / (1024 * 1024),
                MAX_KV_BYTES / (1024 * 1024)
            )));
        }
        let storage = match kv_type {
            KvCacheType::F16 => {
                let k_len = layers
                    .checked_mul(capacity)
                    .and_then(|x| x.checked_mul(k_dim))
                    .ok_or_else(overflow)?;
                let v_len = layers
                    .checked_mul(capacity)
                    .and_then(|x| x.checked_mul(v_dim))
                    .ok_or_else(overflow)?;
                KvStorage::F16 {
                    k: alloc_zeroed(k_len, "KV cache K")?,
                    v: alloc_zeroed(v_len, "KV cache V")?,
                }
            }
            KvCacheType::Int8 => {
                let k_len = layers
                    .checked_mul(capacity)
                    .and_then(|x| x.checked_mul(k_dim))
                    .ok_or_else(overflow)?;
                let v_len = layers
                    .checked_mul(capacity)
                    .and_then(|x| x.checked_mul(v_dim))
                    .ok_or_else(overflow)?;
                let scales_len = layers
                    .checked_mul(capacity)
                    .and_then(|x| x.checked_mul(n_head_kv))
                    .ok_or_else(overflow)?;
                KvStorage::Int8 {
                    k: alloc_zeroed(k_len, "int8 KV cache K")?,
                    v: alloc_zeroed(v_len, "int8 KV cache V")?,
                    k_scales: alloc_zeroed(scales_len, "int8 KV K scales")?,
                    v_scales: alloc_zeroed(scales_len, "int8 KV V scales")?,
                }
            }
            KvCacheType::F32 => {
                return Err(EngineError::UnsupportedFeature(
                    "f32 KV cache is only implemented by the dedicated qwen4exp/mimo2 CPU runners; use --kv-type f16 or int8 for standard models".into(),
                ));
            }
        };
        Ok(Self {
            capacity,
            k_dim,
            v_dim,
            n_head_kv,
            key_len: cfg.key_len,
            value_len: cfg.value_len,
            layers,
            storage,
            pos: 0,
        })
    }

    pub fn kv_type(&self) -> KvCacheType {
        match self.storage {
            KvStorage::F16 { .. } => KvCacheType::F16,
            KvStorage::Int8 { .. } => KvCacheType::Int8,
        }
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

    /// Number of transformer layers this cache holds storage for.
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// Actual allocated bytes (K + V payload and, for int8, both scale arrays).
    pub fn bytes(&self) -> usize {
        match &self.storage {
            KvStorage::F16 { k, v } => (k.len() + v.len()) * 2,
            KvStorage::Int8 {
                k,
                v,
                k_scales,
                v_scales,
            } => k.len() + v.len() + (k_scales.len() + v_scales.len()) * 4,
        }
    }

    fn snapshot_layer_bytes(&self, rows: usize) -> Option<usize> {
        let k = rows.checked_mul(self.k_dim)?;
        let v = rows.checked_mul(self.v_dim)?;
        match self.kv_type() {
            KvCacheType::F16 => k.checked_mul(2)?.checked_add(v.checked_mul(2)?),
            KvCacheType::Int8 => k
                .checked_add(v)?
                .checked_add(rows.checked_mul(self.n_head_kv)?.checked_mul(8)?),
            KvCacheType::F32 => k.checked_mul(4)?.checked_add(v.checked_mul(4)?),
        }
    }

    /// Export the cached KV rows `0..rows` in the canonical snapshot layout:
    /// per layer `[K rows][V rows]` for f16, or `[K rows][V rows][K scales]
    /// [V scales]` for int8 (scales ordered `[kv_head][pos]`).
    pub(crate) fn snapshot_prefix(&self, rows: usize) -> Result<Vec<u8>, EngineError> {
        if rows > self.capacity {
            return Err(EngineError::InvalidSnapshot(format!(
                "KV snapshot token count {rows} exceeds cache capacity {}",
                self.capacity
            )));
        }
        let layer_bytes = self
            .snapshot_layer_bytes(rows)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".to_string()))?;
        let expected = layer_bytes
            .checked_mul(self.layers)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        let mut out = Vec::with_capacity(expected);
        let k_row = rows * self.k_dim;
        let v_row = rows * self.v_dim;
        match &self.storage {
            KvStorage::F16 { k, v } => {
                for layer in 0..self.layers {
                    let kb = layer * self.capacity * self.k_dim;
                    for val in &k[kb..kb + k_row] {
                        out.extend_from_slice(&val.to_bits().to_le_bytes());
                    }
                    let vb = layer * self.capacity * self.v_dim;
                    for val in &v[vb..vb + v_row] {
                        out.extend_from_slice(&val.to_bits().to_le_bytes());
                    }
                }
            }
            KvStorage::Int8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                let nh = self.n_head_kv;
                for layer in 0..self.layers {
                    let kb = layer * self.capacity * self.k_dim;
                    for &val in &k[kb..kb + k_row] {
                        out.push(val as u8);
                    }
                    let vb = layer * self.capacity * self.v_dim;
                    for &val in &v[vb..vb + v_row] {
                        out.push(val as u8);
                    }
                    let sb = layer * self.capacity * nh;
                    // Canonical scale order is [kv_head][pos] (matches the GPU
                    // scale layout); CPU storage is [pos][kv_head].
                    for h in 0..nh {
                        for t in 0..rows {
                            out.extend_from_slice(&k_scales[sb + t * nh + h].to_le_bytes());
                        }
                    }
                    for h in 0..nh {
                        for t in 0..rows {
                            out.extend_from_slice(&v_scales[sb + t * nh + h].to_le_bytes());
                        }
                    }
                }
            }
        }
        debug_assert_eq!(out.len(), expected);
        Ok(out)
    }

    /// Restore cached KV rows `0..rows` from a canonical snapshot payload
    /// produced by [`KvCache::snapshot_prefix`] and set the cache position.
    pub(crate) fn restore_prefix(
        &mut self,
        rows: usize,
        payload: &[u8],
    ) -> Result<(), EngineError> {
        if rows > self.capacity {
            return Err(EngineError::InvalidSnapshot(format!(
                "KV snapshot token count {rows} exceeds target cache capacity {}",
                self.capacity
            )));
        }
        let layer_bytes = self
            .snapshot_layer_bytes(rows)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".to_string()))?;
        let expected = layer_bytes
            .checked_mul(self.layers)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        if payload.len() != expected {
            return Err(EngineError::InvalidSnapshot(format!(
                "KV payload has {} bytes but target layout expects {expected}",
                payload.len()
            )));
        }
        let k_row = rows * self.k_dim;
        let v_row = rows * self.v_dim;
        let nh = self.n_head_kv;
        let capacity = self.capacity;
        let layers = self.layers;
        let k_dim = self.k_dim;
        let v_dim = self.v_dim;
        let mut off = 0usize;
        match &mut self.storage {
            KvStorage::F16 { k, v } => {
                for layer in 0..layers {
                    let kb = layer * capacity * k_dim;
                    for slot in &mut k[kb..kb + k_row] {
                        *slot = f16::from_bits(read_le_u16(payload, &mut off));
                    }
                    let vb = layer * capacity * v_dim;
                    for slot in &mut v[vb..vb + v_row] {
                        *slot = f16::from_bits(read_le_u16(payload, &mut off));
                    }
                }
            }
            KvStorage::Int8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                for layer in 0..layers {
                    let kb = layer * capacity * k_dim;
                    for slot in &mut k[kb..kb + k_row] {
                        *slot = payload[off] as i8;
                        off += 1;
                    }
                    let vb = layer * capacity * v_dim;
                    for slot in &mut v[vb..vb + v_row] {
                        *slot = payload[off] as i8;
                        off += 1;
                    }
                    let sb = layer * capacity * nh;
                    for h in 0..nh {
                        for t in 0..rows {
                            k_scales[sb + t * nh + h] = read_le_f32(payload, &mut off);
                        }
                    }
                    for h in 0..nh {
                        for t in 0..rows {
                            v_scales[sb + t * nh + h] = read_le_f32(payload, &mut off);
                        }
                    }
                }
            }
        }
        debug_assert_eq!(off, expected);
        self.pos = rows;
        Ok(())
    }

    fn k_layer_base(&self, layer: usize) -> usize {
        layer * self.capacity * self.k_dim
    }

    fn v_layer_base(&self, layer: usize) -> usize {
        layer * self.capacity * self.v_dim
    }

    fn scale_layer_base(&self, layer: usize) -> usize {
        layer * self.capacity * self.n_head_kv
    }

    /// Store the K and V vectors of one token at `(layer, pos)`.
    pub(crate) fn store_kv(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.k_dim);
        debug_assert_eq!(v.len(), self.v_dim);
        let capacity = self.capacity;
        let k_dim = self.k_dim;
        let v_dim = self.v_dim;
        let k_base = layer * capacity * k_dim + pos * k_dim;
        let v_base = layer * capacity * v_dim + pos * v_dim;
        match &mut self.storage {
            KvStorage::F16 {
                k: k_cache,
                v: v_cache,
            } => {
                for i in 0..k_dim {
                    k_cache[k_base + i] = f16::from_f32(k[i]);
                }
                for i in 0..v_dim {
                    v_cache[v_base + i] = f16::from_f32(v[i]);
                }
            }
            KvStorage::Int8 {
                k: k_cache,
                v: v_cache,
                k_scales,
                v_scales,
            } => {
                let kd = self.key_len;
                let vd = self.value_len;
                let nh = self.n_head_kv;
                let scale_base = layer * capacity * nh + pos * nh;
                for h in 0..nh {
                    let ks = quantize_head_i8(
                        &k[h * kd..(h + 1) * kd],
                        &mut k_cache[k_base + h * kd..k_base + (h + 1) * kd],
                    );
                    k_scales[scale_base + h] = ks;
                    let vs = quantize_head_i8(
                        &v[h * vd..(h + 1) * vd],
                        &mut v_cache[v_base + h * vd..v_base + (h + 1) * vd],
                    );
                    v_scales[scale_base + h] = vs;
                }
            }
        }
    }

    /// Run attention for one layer, reading the cache in its configured format.
    ///
    /// `k_buf` / `v_buf` are f32 gather scratch buffers (at least
    /// `(pos + 1) * key_len` and `(pos + 1) * value_len` floats) reused across
    /// the query heads of each GQA group.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention(
        &self,
        layer: usize,
        q: &[f32],
        cfg: &ModelConfig,
        pos: usize,
        scores: &mut [f32],
        out: &mut [f32],
        k_buf: &mut [f32],
        v_buf: &mut [f32],
    ) {
        let k_start = self.k_layer_base(layer);
        let k_end = k_start + self.capacity * self.k_dim;
        let v_start = self.v_layer_base(layer);
        let v_end = v_start + self.capacity * self.v_dim;
        match &self.storage {
            KvStorage::F16 { k, v } => {
                attention_f16(
                    q,
                    &k[k_start..k_end],
                    &v[v_start..v_end],
                    cfg,
                    pos,
                    scores,
                    out,
                    k_buf,
                    v_buf,
                );
            }
            KvStorage::Int8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                let s_start = self.scale_layer_base(layer);
                let s_end = s_start + self.capacity * self.n_head_kv;
                attention_int8(
                    q,
                    &k[k_start..k_end],
                    &v[v_start..v_end],
                    &k_scales[s_start..s_end],
                    &v_scales[s_start..s_end],
                    cfg,
                    pos,
                    scores,
                    out,
                    k_buf,
                    v_buf,
                );
            }
        }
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
    router: Vec<f32>,
    routes: Vec<(u32, f32)>,
    /// Per-routed-pair expert indices for single-token MoE decode.
    moe_pair_expert: Vec<u32>,
    /// All-zero token indices (`tokens = 1`) for single-token MoE decode.
    moe_pair_token: Vec<u32>,
    /// Ranked ordering weights / identity pair map for single-token combine.
    moe_weights: Vec<f32>,
    moe_pair_of: Vec<u32>,
    /// Grouped expert activation / output scratch (`[topk, ffe]`, `[topk, n_embd]`).
    moe_act: Vec<f32>,
    moe_tmp: Vec<f32>,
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
    moe: crate::cpu_moe::MoeBatchScratch,
    scores: Vec<f32>,
    attn_k_f32: Vec<f32>,
    attn_v_f32: Vec<f32>,
}

fn scratch_overflow(what: &str) -> EngineError {
    EngineError::Inference(format!("scratch size overflow ({what})"))
}

impl BatchScratch {
    fn new(cfg: &ModelConfig, capacity: usize) -> Result<Self, EngineError> {
        let b = CPU_BATCH_MAX;
        let mul = |a: usize, c: usize, what: &str| -> Result<usize, EngineError> {
            a.checked_mul(c).ok_or_else(|| scratch_overflow(what))
        };
        let q_dim = mul(cfg.n_head, cfg.key_len, "batch q")?;
        let kv_dim = mul(cfg.n_head_kv, cfg.key_len, "batch k")?;
        let v_dim = mul(cfg.n_head_kv, cfg.value_len, "batch v")?;
        let o_dim = mul(cfg.n_head, cfg.value_len, "batch attn")?;
        // MoE chunks use `moe.act`/`moe.tmp`; dense chunks use the dense FFN
        // buffers. Avoid reserving the unused dense FFN scratch for MoE models.
        let ff = if cfg.is_moe() { 0 } else { cfg.n_ff };
        Ok(Self {
            x: vec![0.0; mul(b, cfg.n_embd, "batch x")?],
            norm: vec![0.0; mul(b, cfg.n_embd, "batch norm")?],
            q: vec![0.0; mul(b, q_dim, "batch q")?],
            k: vec![0.0; mul(b, kv_dim, "batch k")?],
            v: vec![0.0; mul(b, v_dim, "batch v")?],
            attn: vec![0.0; mul(b, o_dim, "batch attn")?],
            attn_out: vec![0.0; mul(b, cfg.n_embd, "batch attn_out")?],
            ffn_gate: vec![0.0; mul(b, ff, "batch ffn_gate")?],
            ffn_up: vec![0.0; mul(b, ff, "batch ffn_up")?],
            ffn_act: vec![0.0; mul(b, ff, "batch ffn_act")?],
            ffn_out: vec![0.0; mul(b, cfg.n_embd, "batch ffn_out")?],
            moe: crate::cpu_moe::MoeBatchScratch::new(cfg)?,
            scores: vec![0.0; capacity],
            attn_k_f32: vec![0.0; mul(capacity, cfg.key_len, "batch attn_k_f32")?],
            attn_v_f32: vec![0.0; mul(capacity, cfg.value_len, "batch attn_v_f32")?],
        })
    }
}

/// Whether `dot_row` dispatches to the fused SIMD dequant+dot kernels.
#[inline]
fn dot_row_uses_simd(ty: GgmlType) -> bool {
    dot_simd_supported(ty)
}

impl Scratch {
    fn new(cfg: &ModelConfig, capacity: usize) -> Result<Self, EngineError> {
        let mul = |a: usize, c: usize, what: &str| -> Result<usize, EngineError> {
            a.checked_mul(c).ok_or_else(|| scratch_overflow(what))
        };
        // Dense FFN buffers are unused by MoE models, which use the per-pair
        // `moe_*` scratch below.
        let ff = if cfg.is_moe() { 0 } else { cfg.n_ff };
        let ffe = cfg.n_ff_expert;
        let ne = cfg.n_expert;
        let q_dim = mul(cfg.n_head, cfg.key_len, "q")?;
        let kv_dim = mul(cfg.n_head_kv, cfg.key_len, "k")?;
        let v_dim = mul(cfg.n_head_kv, cfg.value_len, "v")?;
        let o_dim = mul(cfg.n_head, cfg.value_len, "attn")?;
        let topk = cfg.n_expert_used.min(ne);
        let moe_pairs = if cfg.is_moe() { topk } else { 0 };
        let moe_act_len = mul(moe_pairs, ffe, "moe_act")?;
        let moe_tmp_len = mul(moe_pairs, cfg.n_embd, "moe_tmp")?;
        let attn_k_len = mul(capacity, cfg.key_len, "attn_k_f32")?;
        let attn_v_len = mul(capacity, cfg.value_len, "attn_v_f32")?;
        Ok(Self {
            x: alloc_zeroed(cfg.n_embd, "runner x")?,
            norm: alloc_zeroed(cfg.n_embd, "runner norm")?,
            q: alloc_zeroed(q_dim, "runner q")?,
            k: alloc_zeroed(kv_dim, "runner k")?,
            v: alloc_zeroed(v_dim, "runner v")?,
            attn: alloc_zeroed(o_dim, "runner attn")?,
            attn_out: alloc_zeroed(cfg.n_embd, "runner attn_out")?,
            ffn_gate: alloc_zeroed(ff, "runner ffn_gate")?,
            ffn_up: alloc_zeroed(ff, "runner ffn_up")?,
            ffn_act: alloc_zeroed(ff, "runner ffn_act")?,
            ffn_out: alloc_zeroed(cfg.n_embd, "runner ffn_out")?,
            router: alloc_zeroed(ne.max(1), "runner router")?,
            routes: Vec::new(),
            moe_pair_expert: alloc_zeroed(moe_pairs, "runner moe_pair_expert")?,
            moe_pair_token: alloc_zeroed(moe_pairs, "runner moe_pair_token")?,
            moe_weights: alloc_zeroed(moe_pairs, "runner moe_weights")?,
            moe_pair_of: (0..moe_pairs as u32).collect(),
            moe_act: alloc_zeroed(moe_act_len, "runner moe_act")?,
            moe_tmp: alloc_zeroed(moe_tmp_len, "runner moe_tmp")?,
            logits: alloc_zeroed(cfg.n_vocab, "runner logits")?,
            scores: alloc_zeroed(capacity, "runner attention scores")?,
            attn_k_f32: alloc_zeroed(attn_k_len, "runner attn_k_f32")?,
            attn_v_f32: alloc_zeroed(attn_v_len, "runner attn_v_f32")?,
        })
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
    /// Optional host-RAM/disk routed-expert tier (standard MoE models only).
    expert_tier: Option<Arc<crate::expert_tier::ExpertTier>>,
    /// Optional explicit host-RAM LRU tier for dense weight tensors
    /// (`gpu+ram`/`cpu+disk` dense runs with a RAM budget).
    dense_tier: Option<Arc<DenseHostTier>>,
}

impl Runner {
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: ModelConfig,
        capacity: usize,
        kv_type: KvCacheType,
    ) -> Result<Self, EngineError> {
        let kv_layers = cfg.n_layer;
        Self::new_with_kv_layers(gguf, cfg, capacity, kv_type, kv_layers)
    }

    /// Build a CPU runner whose KV cache only reserves `kv_layers` layers
    /// (used for the CPU prefix of a hybrid CPU/GPU backend).
    pub(crate) fn new_with_kv_layers(
        gguf: Arc<GgufFile>,
        cfg: ModelConfig,
        capacity: usize,
        kv_type: KvCacheType,
        kv_layers: usize,
    ) -> Result<Self, EngineError> {
        Self::new_with_expert_tier(gguf, cfg, capacity, kv_type, kv_layers, None)
    }

    /// Like [`Runner::new_with_kv_layers`] with an explicit shared expert tier.
    pub(crate) fn new_with_expert_tier(
        gguf: Arc<GgufFile>,
        cfg: ModelConfig,
        capacity: usize,
        kv_type: KvCacheType,
        kv_layers: usize,
        expert_tier: Option<Arc<crate::expert_tier::ExpertTier>>,
    ) -> Result<Self, EngineError> {
        validate_model(&gguf, &cfg)?;
        let (rope_freqs, rope_attn_factor) = build_rope_freqs(&cfg);
        let kv = KvCache::new_with_layers(&cfg, capacity, kv_type, kv_layers)?;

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
        let scratch = Scratch::new(&cfg, capacity)?;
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
            expert_tier,
            dense_tier: None,
        })
    }

    /// Attach an explicit dense host-RAM LRU tier (shared across slots).
    pub(crate) fn with_dense_tier(mut self, dense_tier: Option<Arc<DenseHostTier>>) -> Self {
        self.dense_tier = dense_tier;
        self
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

    pub fn kv_type(&self) -> KvCacheType {
        self.kv.kv_type()
    }

    /// Number of transformer layers this runner's CPU KV cache holds storage
    /// for (`n_layer` for the CPU backend, the CPU-prefix count in hybrid mode).
    pub(crate) fn kv_layers(&self) -> usize {
        self.kv.layers()
    }

    /// Export cached KV rows `0..rows` in the canonical snapshot layout.
    pub(crate) fn snapshot_kv_prefix(&self, rows: usize) -> Result<Vec<u8>, EngineError> {
        self.kv.snapshot_prefix(rows)
    }

    /// Restore canonical snapshot rows into the CPU KV cache and set position.
    pub(crate) fn restore_kv_prefix(
        &mut self,
        rows: usize,
        payload: &[u8],
    ) -> Result<(), EngineError> {
        self.kv.restore_prefix(rows, payload)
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
            self.expert_tier.as_deref(),
            self.dense_tier.as_deref(),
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

    /// Batched CPU prompt prefill for dense and MoE models.
    ///
    /// Processes `tokens` in chunks of up to [`CPU_BATCH_MAX`], reusing each
    /// dequantized weight row across all tokens in the chunk (dense) or running
    /// MoE experts grouped by expert across the chunk's tokens (MoE, bit-exact
    /// with the per-token path). Returns the final token's logits when
    /// `need_last_logits` is true.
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
            expert_tier,
            dense_tier,
        } = self;
        if batch_scratch.is_none() {
            *batch_scratch = Some(BatchScratch::new(cfg, kv.capacity)?);
        }
        let bs = batch_scratch.as_mut().unwrap();
        let gguf: &GgufFile = gguf;
        let cfg: &ModelConfig = cfg;
        let layers: &[Layer1D] = layers;
        let rope_freqs: &[f32] = rope_freqs;
        let expert_tier = expert_tier.as_deref();
        let dense_tier = dense_tier.as_deref();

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
                false,
                expert_tier,
                dense_tier,
            )?;
            pos += b;
            idx += b;
            last_len = b;
        }

        if need_last_logits {
            let last_off = (last_len - 1) * n_embd;
            scratch.x[..n_embd].copy_from_slice(&bs.x[last_off..last_off + n_embd]);
            output_head_from_scratch(gguf, cfg, output_norm, *tied_output, scratch, dense_tier)?;
            Ok(Some(scratch.logits[..cfg.n_vocab].to_vec()))
        } else {
            Ok(None)
        }
    }

    /// Batched speculative-verification step for dense and MoE models.
    ///
    /// Processes `tokens` at `start_pos..` (in chunks of up to
    /// [`CPU_BATCH_MAX`]) and returns the vocabulary logits for **every**
    /// input position as a row-major `[tokens.len(), n_vocab]` buffer: row `i`
    /// is the distribution for the token following `tokens[i]`. The output
    /// RMSNorm is applied per row and the output head (or tied embedding
    /// matrix) runs as one batched matmul per chunk, so the vocabulary weights
    /// are dequantized once for all rows. MoE chunks stay bit-exact with the
    /// per-token path.
    pub fn verify_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        self.validate_batch(tokens, start_pos)?;
        let n_vocab = self.cfg.n_vocab;
        let b_total = tokens.len();
        if b_total == 0 {
            return Ok(Vec::new());
        }
        let n_embd = self.cfg.n_embd;
        let out_len = b_total.checked_mul(n_vocab).ok_or_else(|| {
            EngineError::Inference("verification logits size overflow".to_string())
        })?;
        let mut out = vec![0.0f32; out_len];
        let Runner {
            gguf,
            cfg,
            kv,
            layers,
            output_norm,
            rope_freqs,
            rope_attn_factor,
            tied_output,
            batch_scratch,
            expert_tier,
            dense_tier,
            ..
        } = self;
        if batch_scratch.is_none() {
            *batch_scratch = Some(BatchScratch::new(cfg, kv.capacity)?);
        }
        let bs = batch_scratch.as_mut().unwrap();
        let gguf: &GgufFile = gguf;
        let cfg: &ModelConfig = cfg;
        let layers: &[Layer1D] = layers;
        let rope_freqs: &[f32] = rope_freqs;
        let expert_tier = expert_tier.as_deref();
        let dense_tier = dense_tier.as_deref();
        let is_moe = cfg.is_moe();
        let out_name = if *tied_output {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        let mut idx = 0usize;
        let mut pos = start_pos;
        while idx < b_total {
            let b = (b_total - idx).min(CPU_BATCH_MAX);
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
                true,
                expert_tier,
                dense_tier,
            )?;
            for j in 0..b {
                let x = &bs.x[j * n_embd..(j + 1) * n_embd];
                let norm = &mut bs.norm[j * n_embd..(j + 1) * n_embd];
                rmsnorm(x, output_norm, cfg.rms_eps, norm);
            }
            let dst = &mut out[idx * n_vocab..(idx + b) * n_vocab];
            if is_moe {
                // MoE verification must stay bit-exact with per-token logits.
                crate::cpu_moe::matmul_batch_exact_ex(
                    gguf,
                    out_name,
                    &bs.norm[..b * n_embd],
                    b,
                    dst,
                )?;
            } else {
                matmul_batch_dense(
                    dense_tier,
                    gguf,
                    out_name,
                    &bs.norm[..b * n_embd],
                    b,
                    dst,
                    true,
                )?;
            }
            if let Some(s) = cfg.logit_scale {
                for l in dst.iter_mut() {
                    *l *= s;
                }
            }
            if let Some(cap) = cfg.final_logit_softcap {
                for l in dst.iter_mut() {
                    *l = cap * (*l / cap).tanh();
                }
            }
            idx += b;
            pos += b;
        }
        Ok(out)
    }

    /// Batched CPU prefix for hybrid offload: embeds `tokens`, runs layers
    /// `0..n_layers` (updating the CPU KV cache) and returns flattened
    /// `[tokens, n_embd]` residual hidden states for the GPU suffix.
    /// MoE models use the grouped expert batch path (bit-exact with the
    /// sequential per-token prefix path).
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
            expert_tier,
            dense_tier,
            ..
        } = self;
        if batch_scratch.is_none() {
            *batch_scratch = Some(BatchScratch::new(cfg, kv.capacity)?);
        }
        let bs = batch_scratch.as_mut().unwrap();
        let gguf: &GgufFile = gguf;
        let cfg: &ModelConfig = cfg;
        let rope_freqs: &[f32] = rope_freqs;
        let expert_tier = expert_tier.as_deref();
        let dense_tier = dense_tier.as_deref();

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
                false,
                expert_tier,
                dense_tier,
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
            self.expert_tier.as_deref(),
            self.dense_tier.as_deref(),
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
pub(crate) struct MatView<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) ty: GgmlType,
    pub(crate) row_bytes: usize,
}

pub(crate) struct SendPtr(pub(crate) *mut f32);
// SAFETY: callers guarantee each parallel task writes a unique, live index.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[inline]
    pub(crate) unsafe fn write(&self, idx: usize, value: f32) {
        *self.0.add(idx) = value;
    }

    #[inline]
    pub(crate) fn get(&self) -> *mut f32 {
        self.0
    }
}

/// Minimum weight bytes in a projection before row-parallel execution on the
/// low-latency decode pool. Below this, waking workers costs more than the
/// serial row loop (tiny K/V projections, small models' short matrices).
pub(crate) const PARALLEL_MIN_BYTES: usize = 128 * 1024;

fn mat_view_from_matrix<'a>(
    info: &loki_gguf::TensorInfo,
    bytes: &'a [u8],
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<MatView<'a>, EngineError> {
    let bs = info.ty.block_size();
    let ts = info.ty.type_size();
    if cols % bs != 0 {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' has {cols} columns, not a multiple of block size {bs}"
        )));
    }
    let row_bytes = cols / bs * ts;
    let expected = rows.saturating_mul(row_bytes);
    if bytes.len() < expected {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' has {} bytes, expected at least {expected}",
            bytes.len()
        )));
    }
    Ok(MatView {
        bytes,
        rows,
        cols,
        ty: info.ty,
        row_bytes,
    })
}

pub(crate) fn mat_view<'a>(gguf: &'a GgufFile, name: &str) -> Result<MatView<'a>, EngineError> {
    let (info, bytes, rows, cols) = gguf.matrix(name)?;
    mat_view_from_matrix(info, bytes, rows, cols, name)
}

/// Build a matrix view over raw tensor bytes (for example a cached expert
/// slice) with `cols` columns; the row count is derived from `bytes.len()`.
pub(crate) fn mat_view_from_bytes<'a>(
    ty: GgmlType,
    cols: usize,
    bytes: &'a [u8],
) -> Result<MatView<'a>, EngineError> {
    if !ty.is_supported() {
        return Err(EngineError::Inference(format!(
            "mat_view_from_bytes: unsupported quantization type {}",
            ty.name()
        )));
    }
    let bs = ty.block_size();
    let ts = ty.type_size();
    if cols == 0 || cols % bs != 0 {
        return Err(EngineError::Inference(format!(
            "mat_view_from_bytes: {cols} columns is not a positive multiple of block size {bs} for {}",
            ty.name()
        )));
    }
    let row_bytes = cols / bs * ts;
    if bytes.is_empty() || bytes.len() % row_bytes != 0 {
        return Err(EngineError::Inference(format!(
            "mat_view_from_bytes: {} bytes is not a positive multiple of row size {row_bytes} (cols {cols}, type {})",
            bytes.len(),
            ty.name()
        )));
    }
    Ok(MatView {
        bytes,
        rows: bytes.len() / row_bytes,
        cols,
        ty,
        row_bytes,
    })
}

pub(crate) fn matvec_view(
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_f32_row_avx512(weights: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(weights.len(), x.len());
    let n = weights.len();
    let wp = weights.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 64 <= n {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(i)), _mm512_loadu_ps(xp.add(i)), acc0);
        acc1 = _mm512_fmadd_ps(
            _mm512_loadu_ps(wp.add(i + 16)),
            _mm512_loadu_ps(xp.add(i + 16)),
            acc1,
        );
        acc2 = _mm512_fmadd_ps(
            _mm512_loadu_ps(wp.add(i + 32)),
            _mm512_loadu_ps(xp.add(i + 32)),
            acc2,
        );
        acc3 = _mm512_fmadd_ps(
            _mm512_loadu_ps(wp.add(i + 48)),
            _mm512_loadu_ps(xp.add(i + 48)),
            acc3,
        );
        i += 64;
    }
    if i + 16 <= n {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(i)), _mm512_loadu_ps(xp.add(i)), acc0);
        i += 16;
    }
    let sum = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    let lo = _mm512_castps512_ps256(sum);
    let hi = _mm512_extractf32x8_ps::<1>(sum);
    let sum = _mm256_add_ps(lo, hi);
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

fn select_dot_f32_fn_for(backend: SimdBackend) -> DotF32Fn {
    #[cfg(target_arch = "x86_64")]
    {
        match backend {
            SimdBackend::Avx512 => return dot_f32_row_avx512,
            SimdBackend::Avx2 => return dot_f32_row_avx2,
            SimdBackend::Scalar => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
    }
    dot_f32_row_scalar_entry
}

fn select_dot_f32_fn() -> DotF32Fn {
    select_dot_f32_fn_for(simd_backend())
}

/// The fastest dot product of two equally long slices on this CPU.
pub(crate) fn dot_f32() -> impl Fn(&[f32], &[f32]) -> f32 + Copy + Send + Sync {
    let dot = select_dot_f32_fn();
    move |a, b| {
        assert_eq!(a.len(), b.len());
        // SAFETY: `dot` was selected for the features of this CPU.
        unsafe { dot(a, b) }
    }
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
    prefer_reuse: bool,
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
    let dequant_fast = |row: &[u8], dst: &mut [f32]| -> Result<(), EngineError> {
        if !loki_gguf::quant::dequantize_row_simd(ty, row, dst) {
            dequantize_row(ty, row, dst)?;
        }
        Ok(())
    };
    // Speculative verification (`prefer_reuse`): parallelize over output rows
    // on the low-latency decode pool as soon as a projection is large enough
    // for the pool, reusing one dequantized f32 row per worker thread across
    // all batch tokens and writing directly into the row-major `[batch, rows]`
    // output (no transpose scratch). This keeps verification proportional to
    // the now much faster single-token CPU decode path.
    if prefer_reuse {
        thread_local! {
            static VERIFY_DEQUANT_ROW: std::cell::RefCell<Vec<f32>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let compute_row =
            |o: usize, out_base: &SendPtr, w_row: &mut Vec<f32>| -> Result<(), EngineError> {
                let start = (row_start + o) * rb;
                let row = &bytes[start..start + rb];
                if w_row.len() < cols {
                    w_row.resize(cols, 0.0);
                }
                let w = &mut w_row[..cols];
                dequant_fast(row, w)?;
                for b in 0..batch {
                    let xb = &x[b * cols..(b + 1) * cols];
                    // SAFETY: `dot` was selected with its required CPU features at
                    // runtime (or is the scalar fallback).
                    let v = unsafe { dot(w, xb) };
                    // SAFETY: every output row `o` is processed exactly once, so
                    // `b * rows + o` is unique and within `out`.
                    unsafe { out_base.write(b * rows + o, v) };
                }
                Ok(())
            };
        let work_bytes = rows.saturating_mul(rb);
        let out_base = SendPtr(out.as_mut_ptr());
        if work_bytes >= PARALLEL_MIN_BYTES && rows > 1 {
            let err_slot: std::sync::Mutex<Option<EngineError>> = std::sync::Mutex::new(None);
            crate::par::parallel_for(rows, |o| {
                let res = VERIFY_DEQUANT_ROW.with(|cell| {
                    let mut w_row = cell.borrow_mut();
                    compute_row(o, &out_base, &mut w_row)
                });
                if let Err(e) = res {
                    let mut slot = err_slot.lock().unwrap_or_else(|p| p.into_inner());
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                }
            });
            if let Some(e) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
                return Err(e);
            }
        } else {
            let mut w_row = Vec::new();
            for o in 0..rows {
                compute_row(o, &out_base, &mut w_row)?;
            }
        }
        return Ok(());
    }
    // For small batches, fused SIMD `dot_row` kernels are still faster for the
    // types they support (their dequantization is vectorized per token); use
    // the sequential matvec path there so short prompts do not regress.
    // Speculative verification opts into `prefer_reuse` so even a handful of
    // candidate rows share one dequantized weight read.
    if !prefer_reuse && batch < 8 && dot_row_uses_simd(ty) {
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
                    dequant_fast(row, w_row)?;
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
            dequant_fast(row, &mut w_row)?;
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

fn matmul_batch_ex(
    gguf: &GgufFile,
    name: &str,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
    prefer_reuse: bool,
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
    matmul_batch_view(&view, 0, x, batch, out, prefer_reuse)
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

/// Dense matvec backed by the optional explicit host-RAM LRU tier. On a cache
/// hit the matrix view is built over the cached exact raw bytes; on a miss
/// the tensor is copied into the bounded LRU (or read directly from mmap when
/// the tier is disabled or the tensor exceeds the whole budget).
fn matvec_dense(
    tier: Option<&DenseHostTier>,
    gguf: &GgufFile,
    name: &str,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    if let Some(tier) = tier {
        if tier.is_enabled() {
            let (info, src, rows, cols) = gguf.matrix(name)?;
            if let Some(cached) = tier.get_or_copy(name, src)? {
                let view = mat_view_from_matrix(info, &cached, rows, cols, name)?;
                if out.len() != view.rows {
                    return Err(EngineError::Inference(format!(
                        "matvec '{name}': output length {} does not match rows {}",
                        out.len(),
                        view.rows
                    )));
                }
                return matvec_view(&view, 0, x, out);
            }
            let view = mat_view_from_matrix(info, src, rows, cols, name)?;
            if out.len() != view.rows {
                return Err(EngineError::Inference(format!(
                    "matvec '{name}': output length {} does not match rows {}",
                    out.len(),
                    view.rows
                )));
            }
            return matvec_view(&view, 0, x, out);
        }
    }
    matvec(gguf, name, x, out)
}

fn matvec_many_dense(
    tier: Option<&DenseHostTier>,
    gguf: &GgufFile,
    outputs: &mut [(&str, &mut [f32])],
    x: &[f32],
) -> Result<(), EngineError> {
    match tier {
        Some(t) if t.is_enabled() => {
            for (name, out) in outputs.iter_mut() {
                matvec_dense(Some(t), gguf, name, x, out)?;
            }
            Ok(())
        }
        _ => matvec_many(gguf, outputs, x),
    }
}

fn matmul_batch_dense(
    tier: Option<&DenseHostTier>,
    gguf: &GgufFile,
    name: &str,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
    prefer_reuse: bool,
) -> Result<(), EngineError> {
    if let Some(tier) = tier {
        if tier.is_enabled() {
            let (info, src, rows, cols) = gguf.matrix(name)?;
            let cached = tier.get_or_copy(name, src)?;
            let bytes: &[u8] = cached.as_deref().map(|c| c.as_slice()).unwrap_or(src);
            let view = mat_view_from_matrix(info, bytes, rows, cols, name)?;
            let expected = view.rows.checked_mul(batch).ok_or_else(|| {
                EngineError::Inference(format!("matmul '{name}': output size overflow"))
            })?;
            if out.len() != expected {
                return Err(EngineError::Inference(format!(
                    "matmul '{name}': output length {} does not match batch {batch} * rows {}",
                    out.len(),
                    view.rows
                )));
            }
            return matmul_batch_view(&view, 0, x, batch, out, prefer_reuse);
        }
    }
    matmul_batch_ex(gguf, name, x, batch, out, prefer_reuse)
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

pub(crate) fn silu(x: f32) -> f32 {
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
    adjacent_pairs: bool,
) {
    let half = rope_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        if adjacent_pairs {
            split_rotary_pairs(&mut v[base..base + head_dim], 1, rope_dim);
        }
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
fn attention_f16(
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

/// Attention over an int8 KV cache: `k_cache`/`v_cache` hold `[pos][kv_head]`
/// signed bytes for one layer, `k_scales`/`v_scales` hold `[pos][kv_head]`
/// dequantization scales (`max_abs / 127`).
///
/// Mirrors [`attention_f16`]: each KV head's prefix is gathered into
/// `k_buf`/`v_buf` once and shared by all query heads in its GQA group. K is
/// gathered already dequantized (`q * scale`); V is gathered as raw `q` and
/// scaled per token inside the accumulation so the arithmetic matches the
/// scalar path exactly.
#[allow(clippy::too_many_arguments)]
fn attention_int8(
    q: &[f32],
    k_cache: &[i8],
    v_cache: &[i8],
    k_scales: &[f32],
    v_scales: &[f32],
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
    let n_head_kv = cfg.n_head_kv;
    let k_dim = n_head_kv * kd;
    let v_dim = n_head_kv * vd;
    let scale = 1.0 / (kd as f32).sqrt();
    let n = pos + 1;
    debug_assert!(k_buf.len() >= n * kd);
    debug_assert!(v_buf.len() >= n * vd);

    for kvh in 0..n_head_kv {
        // Gather/dequantize this KV head's prefix once; all query heads in its
        // GQA group reuse the f32 buffers.
        for t in 0..n {
            let ks = k_scales[t * n_head_kv + kvh];
            let k_off = t * k_dim + kvh * kd;
            let kb = &mut k_buf[t * kd..(t + 1) * kd];
            if ks != 0.0 {
                for i in 0..kd {
                    kb[i] = k_cache[k_off + i] as f32 * ks;
                }
            } else {
                kb.fill(0.0);
            }
            let v_off = t * v_dim + kvh * vd;
            let vb = &mut v_buf[t * vd..(t + 1) * vd];
            for i in 0..vd {
                vb[i] = v_cache[v_off + i] as f32;
            }
        }
        let h0 = kvh * group;
        let h1 = ((kvh + 1) * group).min(n_head);
        for h in h0..h1 {
            let qh = &q[h * kd..(h + 1) * kd];
            for t in 0..n {
                let mut dot = 0f32;
                if k_scales[t * n_head_kv + kvh] != 0.0 {
                    let kb = &k_buf[t * kd..(t + 1) * kd];
                    for i in 0..kd {
                        dot += qh[i] * kb[i];
                    }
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
                let vs = v_scales[t * n_head_kv + kvh];
                if vs == 0.0 {
                    continue;
                }
                let vb = &v_buf[t * vd..(t + 1) * vd];
                let ws = w * vs;
                for i in 0..vd {
                    oh[i] += ws * vb[i];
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
    expert_tier: Option<&crate::expert_tier::ExpertTier>,
    dense_tier: Option<&DenseHostTier>,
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
        matvec_many_dense(
            dense_tier,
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
            cfg.rope_adjacent_pairs,
        );
        apply_rope(
            &mut scratch.k[..k_len],
            cfg.n_head_kv,
            cfg.key_len,
            cfg.rope_dim,
            pos,
            rope_freqs,
            rope_attn_factor,
            cfg.rope_adjacent_pairs,
        );

        kv.store_kv(l, pos, &scratch.k[..k_len], &scratch.v[..v_len]);
        kv.attention(
            l,
            &scratch.q,
            cfg,
            pos,
            &mut scratch.scores,
            &mut scratch.attn,
            &mut scratch.attn_k_f32,
            &mut scratch.attn_v_f32,
        );
        matvec_dense(
            dense_tier,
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
            route_logits(
                &mut scratch.router[..ne],
                cfg.n_expert_used,
                &mut scratch.routes,
            );
            let pairs = scratch.routes.len();
            if pairs > scratch.moe_pair_expert.len() {
                return Err(EngineError::Inference(format!(
                    "MoE decode routed {pairs} experts but scratch holds {}",
                    scratch.moe_pair_expert.len()
                )));
            }
            for p in 0..pairs {
                let (e, w) = scratch.routes[p];
                scratch.moe_pair_expert[p] = e;
                scratch.moe_weights[p] = w;
            }
            if let Some(tier) = expert_tier {
                // Prefetch every routed expert of this layer, then compute
                // each ranked pair from its exact raw slices in the host/disk
                // tier (bit-identical to the full-tensor mmap path).
                let mut experts: Vec<u32> = Vec::with_capacity(pairs);
                for p in 0..pairs {
                    let e = scratch.moe_pair_expert[p];
                    if !experts.contains(&e) {
                        experts.push(e);
                    }
                }
                tier.prefetch(l, &experts)?;
                let mut records = Vec::with_capacity(experts.len());
                let mut slot_of_expert = std::collections::HashMap::with_capacity(experts.len());
                for (slot, &e) in experts.iter().enumerate() {
                    records.push(tier.get(l, e as usize)?);
                    slot_of_expert.insert(e, slot);
                }
                let unique_views: Vec<(MatView<'_>, MatView<'_>, MatView<'_>)> = records
                    .iter()
                    .map(|rec| {
                        Ok((
                            mat_view_from_bytes(rec.gate_ty, n_embd, rec.gate())?,
                            mat_view_from_bytes(rec.up_ty, n_embd, rec.up())?,
                            mat_view_from_bytes(rec.down_ty, ffe, rec.down())?,
                        ))
                    })
                    .collect::<Result<Vec<_>, EngineError>>()?;
                let mut pair_views = Vec::with_capacity(pairs);
                for p in 0..pairs {
                    let e = scratch.moe_pair_expert[p];
                    let slot = *slot_of_expert.get(&e).ok_or_else(|| {
                        EngineError::Inference(format!(
                            "MoE pair expert {e} missing from routed expert set"
                        ))
                    })?;
                    pair_views.push(unique_views[slot]);
                }
                crate::cpu_moe::expert_pairs_ffn_views(
                    &pair_views,
                    n_embd,
                    ffe,
                    &scratch.norm[..n_embd],
                    1,
                    &scratch.moe_pair_token[..pairs],
                    &mut scratch.moe_act[..pairs * ffe],
                    &mut scratch.moe_tmp[..pairs * n_embd],
                )?;
            } else {
                let gate_view = mat_view(gguf, &format!("{lp}ffn_gate_exps.weight"))?;
                let up_view = mat_view(gguf, &format!("{lp}ffn_up_exps.weight"))?;
                let down_view = mat_view(gguf, &format!("{lp}ffn_down_exps.weight"))?;
                crate::cpu_moe::expert_pairs_ffn(
                    &gate_view,
                    &up_view,
                    &down_view,
                    n_embd,
                    ffe,
                    &scratch.norm[..n_embd],
                    1,
                    &scratch.moe_pair_expert[..pairs],
                    &scratch.moe_pair_token[..pairs],
                    &mut scratch.moe_act[..pairs * ffe],
                    &mut scratch.moe_tmp[..pairs * n_embd],
                )?;
            }
            // Combine in ranked order (routes are ranked top-k; pair `p` is
            // route `p`), accumulating from 0 in ascending rank order.
            crate::cpu_moe::combine_ranked(
                1,
                n_embd,
                pairs,
                &scratch.moe_weights[..pairs],
                &scratch.moe_pair_of[..pairs],
                &scratch.moe_tmp[..pairs * n_embd],
                &mut scratch.ffn_out[..n_embd],
            )?;
            for i in 0..n_embd {
                scratch.x[i] += scratch.ffn_out[i];
            }
        } else {
            let ff = cfg.n_ff;
            let gate_name = format!("{lp}ffn_gate.weight");
            let up_name = format!("{lp}ffn_up.weight");
            matvec_many_dense(
                dense_tier,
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
            matvec_dense(
                dense_tier,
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
    dense_tier: Option<&DenseHostTier>,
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
    matvec_dense(
        dense_tier,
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
    prefer_reuse: bool,
    expert_tier: Option<&crate::expert_tier::ExpertTier>,
    dense_tier: Option<&DenseHostTier>,
) -> Result<(), EngineError> {
    let batch = tokens.len();
    debug_assert!(batch > 0 && batch <= CPU_BATCH_MAX);
    let is_moe = cfg.is_moe();
    let n_embd = cfg.n_embd;
    let q_dim = cfg.q_dim();
    let o_dim = cfg.o_dim();
    let k_len = cfg.n_head_kv * cfg.key_len;
    let v_len = cfg.n_head_kv * cfg.value_len;
    let ff = cfg.n_ff;
    // Dense chunks reuse dequantized rows across tokens; MoE chunks must stay
    // bit-exact with the per-token oracle, so every projection uses the same
    // row-wise `dot_row` kernel per token in one row-parallel region.
    let mul_batch =
        |name: &str, x: &[f32], batch: usize, out: &mut [f32]| -> Result<(), EngineError> {
            if is_moe {
                crate::cpu_moe::matmul_batch_exact_ex(gguf, name, x, batch, out)
            } else {
                matmul_batch_dense(dense_tier, gguf, name, x, batch, out, prefer_reuse)
            }
        };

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
        mul_batch(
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
        mul_batch(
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
        mul_batch(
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
                cfg.rope_adjacent_pairs,
            );
            apply_rope(
                &mut bs.k[b * k_len..(b + 1) * k_len],
                cfg.n_head_kv,
                cfg.key_len,
                cfg.rope_dim,
                pos,
                rope_freqs,
                rope_attn_factor,
                cfg.rope_adjacent_pairs,
            );
            kv.store_kv(
                l,
                pos,
                &bs.k[b * k_len..(b + 1) * k_len],
                &bs.v[b * v_len..(b + 1) * v_len],
            );
        }
        for b in 0..batch {
            let pos = start_pos + b;
            kv.attention(
                l,
                &bs.q[b * q_dim..(b + 1) * q_dim],
                cfg,
                pos,
                &mut bs.scores,
                &mut bs.attn[b * o_dim..(b + 1) * o_dim],
                &mut bs.attn_k_f32,
                &mut bs.attn_v_f32,
            );
        }
        mul_batch(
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

        // --- Feed-forward block ---
        for b in 0..batch {
            let x = &bs.x[b * n_embd..(b + 1) * n_embd];
            let norm = &mut bs.norm[b * n_embd..(b + 1) * n_embd];
            rmsnorm(x, &layer.ffn_norm, cfg.rms_eps, norm);
        }
        if is_moe {
            let norm = &bs.norm[..batch * n_embd];
            let ffn_out = &mut bs.ffn_out[..batch * n_embd];
            crate::cpu_moe::moe_batch_ffn(
                gguf,
                &lp,
                cfg,
                norm,
                batch,
                &mut bs.moe,
                ffn_out,
                expert_tier,
            )?;
            for i in 0..batch * n_embd {
                bs.x[i] += bs.ffn_out[i];
            }
        } else {
            mul_batch(
                &format!("{lp}ffn_gate.weight"),
                &bs.norm[..batch * n_embd],
                batch,
                &mut bs.ffn_gate[..batch * ff],
            )?;
            mul_batch(
                &format!("{lp}ffn_up.weight"),
                &bs.norm[..batch * n_embd],
                batch,
                &mut bs.ffn_up[..batch * ff],
            )?;
            for i in 0..batch * ff {
                bs.ffn_act[i] = silu(bs.ffn_gate[i]) * bs.ffn_up[i];
            }
            mul_batch(
                &format!("{lp}ffn_down.weight"),
                &bs.ffn_act[..batch * ff],
                batch,
                &mut bs.ffn_out[..batch * n_embd],
            )?;
            for i in 0..batch * n_embd {
                bs.x[i] += bs.ffn_out[i];
            }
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
    expert_tier: Option<&crate::expert_tier::ExpertTier>,
    dense_tier: Option<&DenseHostTier>,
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
        expert_tier,
        dense_tier,
    )?;
    if !need_logits {
        return Ok(());
    }
    output_head_from_scratch(gguf, cfg, output_norm, tied_output, scratch, dense_tier)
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
                matmul_batch_view(&view, row_start, &x, batch, &mut out, false).unwrap();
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
        matmul_batch_view(&view, row_start, &x, batch, &mut out, false).unwrap();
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
            eprintln!("skipping dot_avx2_matches_scalar: CPU lacks AVX2+FMA");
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn dot_avx512_matches_scalar() {
        if !(std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            eprintln!("skipping dot_avx512_matches_scalar: CPU lacks the AVX-512 feature set");
            return;
        }
        for &n in &[
            1usize, 3, 7, 8, 15, 16, 17, 31, 63, 64, 65, 127, 128, 129, 256, 896,
        ] {
            let w = make_values(n, 7);
            let x = make_values(n, 8);
            let scalar = dot_f32_row(&w, &x);
            let avx = unsafe { dot_f32_row_avx512(&w, &x) };
            let tol = 1e-4 * (1.0 + scalar.abs());
            assert!(
                (scalar - avx).abs() <= tol,
                "n={n}: scalar {scalar} avx512 {avx} diff {}",
                (scalar - avx).abs()
            );
        }
    }

    #[test]
    fn select_dot_f32_fn_maps_backend() {
        fn addr(f: DotF32Fn) -> usize {
            f as usize
        }
        let scalar = select_dot_f32_fn_for(SimdBackend::Scalar) as usize;
        assert_eq!(scalar, addr(dot_f32_row_scalar_entry));
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = select_dot_f32_fn_for(SimdBackend::Avx2) as usize;
            assert_eq!(avx2, addr(dot_f32_row_avx2));
            let avx512 = select_dot_f32_fn_for(SimdBackend::Avx512) as usize;
            assert_eq!(avx512, addr(dot_f32_row_avx512));
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert_eq!(
                select_dot_f32_fn_for(SimdBackend::Avx2) as usize,
                addr(dot_f32_row_scalar_entry)
            );
            assert_eq!(
                select_dot_f32_fn_for(SimdBackend::Avx512) as usize,
                addr(dot_f32_row_scalar_entry)
            );
        }
        assert_eq!(
            select_dot_f32_fn() as usize,
            select_dot_f32_fn_for(simd_backend()) as usize
        );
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
        assert!(matmul_batch_view(&view, 0, &x_ok, 0, &mut vec![], false).is_err());
        let mut out_bad_len = vec![0.0f32; 5];
        assert!(matmul_batch_view(&view, 0, &x_ok, 2, &mut out_bad_len, false).is_err());
        let x_bad = vec![0.0f32; cols];
        assert!(matmul_batch_view(&view, 0, &x_bad, 2, &mut out_ok, false).is_err());
        let mut out_too_many = vec![0.0f32; 2 * 3];
        assert!(matmul_batch_view(&view, 2, &x_ok, 2, &mut out_too_many, false).is_err());
        // Valid boundary: last two rows.
        matmul_batch_view(&view, 2, &x_ok, 2, &mut out_ok, false).unwrap();
    }

    fn kv_test_cfg(
        n_head: usize,
        n_head_kv: usize,
        key_len: usize,
        value_len: usize,
        n_layer: usize,
    ) -> ModelConfig {
        ModelConfig {
            arch: "llama".into(),
            name: "synthetic".into(),
            n_vocab: 64,
            n_embd: n_head * key_len,
            n_layer,
            n_ff: 32,
            n_head,
            n_head_kv,
            key_len,
            value_len,
            rms_eps: 1e-5,
            context_length: 64,
            rope_freq_base: 10000.0,
            rope_dim: 2,
            rope_adjacent_pairs: false,
            rope_scaling: RopeScaling::None,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_expert: 0,
            logit_scale: None,
            final_logit_softcap: None,
            file_type: None,
        }
    }

    #[test]
    fn int8_head_quantize_roundtrip_bounded_error() {
        let src: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin() * 3.5).collect();
        let mut dst = vec![0i8; src.len()];
        let scale = quantize_head_i8(&src, &mut dst);
        let amax = src.iter().fold(0f32, |m, &x| m.max(x.abs()));
        assert!((scale - amax / 127.0).abs() <= 1e-6 * amax.max(1.0));
        for (&x, &q) in src.iter().zip(dst.iter()) {
            assert!(q >= -127);
            let deq = q as f32 * scale;
            assert!(
                (x - deq).abs() <= scale * 0.5 + 1e-5,
                "x={x} q={q} deq={deq} scale={scale}"
            );
        }
        assert!(dst.iter().any(|&q| q.abs() > 100));

        // All-zero head -> zero scale, all-zero quants, no NaN.
        let zeros = vec![0.0f32; 16];
        let mut zdst = vec![9i8; 16];
        assert_eq!(quantize_head_i8(&zeros, &mut zdst), 0.0);
        assert!(zdst.iter().all(|&q| q == 0));

        // Non-finite heads are zeroed rather than producing NaN scales.
        let bad = vec![f32::INFINITY; 8];
        let mut bdst = vec![7i8; 8];
        assert_eq!(quantize_head_i8(&bad, &mut bdst), 0.0);
        assert!(bdst.iter().all(|&q| q == 0));
        let nan = vec![f32::NAN; 8];
        let mut ndst = vec![7i8; 8];
        assert_eq!(quantize_head_i8(&nan, &mut ndst), 0.0);
        assert!(ndst.iter().all(|&q| q == 0));

        // Symmetric extreme values.
        let mut edst = vec![0i8; 3];
        let es = quantize_head_i8(&[-2.0, 0.0, 2.0], &mut edst);
        assert_eq!(es, 2.0 / 127.0);
        assert_eq!(edst, vec![-127, 0, 127]);
    }

    #[test]
    fn kv_cache_int8_layout_bytes_and_roundtrip() {
        let cfg = kv_test_cfg(4, 2, 8, 8, 2);
        let capacity = 5;
        let f16 = KvCache::new(&cfg, capacity, KvCacheType::F16).unwrap();
        let i8c = KvCache::new(&cfg, capacity, KvCacheType::Int8).unwrap();
        assert_eq!(f16.kv_type(), KvCacheType::F16);
        assert_eq!(i8c.kv_type(), KvCacheType::Int8);
        let expected_f16 = cfg.kv_cache_bytes(capacity, 2, KvCacheType::F16).unwrap();
        let expected_i8 = cfg.kv_cache_bytes(capacity, 2, KvCacheType::Int8).unwrap();
        assert_eq!(f16.bytes(), expected_f16);
        assert_eq!(i8c.bytes(), expected_i8);
        // 2 layers * 5 positions * (16 K + 16 V) values * 2 bytes.
        assert_eq!(expected_f16, 2 * 5 * 32 * 2);
        // int8: 1 byte/value + 2 kv heads * (K,V) * 4-byte scale per position.
        assert_eq!(expected_i8, 2 * 5 * (32 + 2 * 2 * 4));
        assert!(expected_i8 < expected_f16);
        assert_eq!(expected_i8 * 4, expected_f16 * 3);

        let mut cache = KvCache::new(&cfg, capacity, KvCacheType::Int8).unwrap();
        let k: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.25).collect();
        let v: Vec<f32> = (0..16).map(|i| ((i * 3) as f32 - 20.0) * 0.125).collect();
        cache.store_kv(1, 2, &k, &v);
        cache.store_kv(0, 0, &vec![1.0; 16], &vec![-1.0; 16]);
        match &cache.storage {
            KvStorage::Int8 {
                k: kc,
                v: vc,
                k_scales,
                v_scales,
            } => {
                // Layer 0, pos 0 was written; layer 1, pos 2 is isolated.
                let k_base = 1 * 5 * 16 + 2 * 16;
                let v_base = 1 * 5 * 16 + 2 * 16;
                let s_base = 1 * 5 * 2 + 2 * 2;
                for h in 0..2 {
                    let k_amax = k[h * 8..(h + 1) * 8]
                        .iter()
                        .fold(0f32, |m, &x| m.max(x.abs()));
                    assert!((k_scales[s_base + h] - k_amax / 127.0).abs() <= 1e-6);
                    let v_amax = v[h * 8..(h + 1) * 8]
                        .iter()
                        .fold(0f32, |m, &x| m.max(x.abs()));
                    assert!((v_scales[s_base + h] - v_amax / 127.0).abs() <= 1e-6);
                    for i in 0..8 {
                        let kq = kc[k_base + h * 8 + i];
                        let vq = vc[v_base + h * 8 + i];
                        let k_diff = (k[h * 8 + i] - kq as f32 * k_scales[s_base + h]).abs();
                        let v_diff = (v[h * 8 + i] - vq as f32 * v_scales[s_base + h]).abs();
                        assert!(k_diff <= k_scales[s_base + h] * 0.5 + 1e-5);
                        assert!(v_diff <= v_scales[s_base + h] * 0.5 + 1e-5);
                    }
                }
                // Layer 0, pos 0 scales are 1/127 and -1/127.
                assert!((k_scales[0] - 1.0 / 127.0).abs() <= 1e-7);
                assert!((v_scales[0] - 1.0 / 127.0).abs() <= 1e-7);
                // Layer 0, pos 0: K = +1.0 -> +127, V = -1.0 -> -127.
                assert_eq!(kc[0], 127);
                assert_eq!(vc[0], -127);
            }
            _ => panic!("expected int8 storage"),
        }

        // Full layer for hybrid / restricted layer count.
        let partial = KvCache::new_with_layers(&cfg, capacity, KvCacheType::Int8, 1).unwrap();
        assert_eq!(partial.layers(), 1);
        assert_eq!(
            partial.bytes(),
            cfg.kv_cache_bytes(capacity, 1, KvCacheType::Int8).unwrap()
        );
        assert!(KvCache::new_with_layers(&cfg, capacity, KvCacheType::F16, 0).is_err());
        assert!(KvCache::new_with_layers(&cfg, capacity, KvCacheType::F16, 3).is_err());
    }

    #[test]
    fn kv_cache_snapshot_prefix_roundtrip_f16_and_int8() {
        let cfg = kv_test_cfg(4, 2, 8, 8, 2);
        let capacity = 5usize;
        let rows = 3usize;
        for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
            let mut src = KvCache::new(&cfg, capacity, kv_type).unwrap();
            for layer in 0..2usize {
                for pos in 0..rows {
                    let k: Vec<f32> = (0..16)
                        .map(|i| (((layer * 97 + pos * 31 + i * 7) % 23) as f32 - 11.0) / 4.0)
                        .collect();
                    let v: Vec<f32> = (0..16)
                        .map(|i| (((layer * 53 + pos * 19 + i * 11) % 19) as f32 - 9.0) / 3.0)
                        .collect();
                    src.store_kv(layer, pos, &k, &v);
                }
            }
            let payload = src.snapshot_prefix(rows).unwrap();
            assert_eq!(
                payload.len(),
                crate::slot_cache::layer_payload_bytes(&cfg, rows, kv_type).unwrap() * 2
            );

            let mut dst = KvCache::new(&cfg, capacity, kv_type).unwrap();
            dst.restore_prefix(rows, &payload).unwrap();
            assert_eq!(dst.len(), rows);
            assert_eq!(dst.kv_type(), kv_type);
            match (&src.storage, &dst.storage) {
                (KvStorage::F16 { k: sk, v: sv }, KvStorage::F16 { k: dk, v: dv }) => {
                    assert_eq!(sk, dk);
                    assert_eq!(sv, dv);
                }
                (
                    KvStorage::Int8 {
                        k: sk,
                        v: sv,
                        k_scales: sks,
                        v_scales: svs,
                    },
                    KvStorage::Int8 {
                        k: dk,
                        v: dv,
                        k_scales: dks,
                        v_scales: dvs,
                    },
                ) => {
                    assert_eq!(sk, dk);
                    assert_eq!(sv, dv);
                    // Exact scale bits round-trip (head-major payload layout
                    // transposes back into CPU [pos][kv_head] order).
                    let skb: Vec<u32> = sks.iter().map(|x| x.to_bits()).collect();
                    let dkb: Vec<u32> = dks.iter().map(|x| x.to_bits()).collect();
                    assert_eq!(skb, dkb);
                    let svb: Vec<u32> = svs.iter().map(|x| x.to_bits()).collect();
                    let dvb: Vec<u32> = dvs.iter().map(|x| x.to_bits()).collect();
                    assert_eq!(svb, dvb);
                }
                _ => panic!("KV storage type mismatch"),
            }

            // Wrong payload length / out-of-range rows are rejected cleanly.
            assert!(matches!(
                dst.restore_prefix(rows, &payload[..payload.len() - 1]),
                Err(EngineError::InvalidSnapshot(_))
            ));
            assert!(src.snapshot_prefix(capacity + 1).is_err());
            assert!(dst.restore_prefix(capacity + 1, &payload).is_err());

            // A larger-capacity target accepts the same prefix rows and sets
            // its position accordingly.
            let mut larger = KvCache::new(&cfg, capacity + 2, kv_type).unwrap();
            larger.restore_prefix(rows, &payload).unwrap();
            assert_eq!(larger.len(), rows);
        }

        // Partial-layer cache (hybrid CPU prefix) only serializes its layers.
        let cfg = kv_test_cfg(4, 2, 8, 8, 3);
        let mut partial = KvCache::new_with_layers(&cfg, 4, KvCacheType::F16, 1).unwrap();
        partial.store_kv(0, 0, &vec![1.0; 16], &vec![-1.0; 16]);
        let payload = partial.snapshot_prefix(1).unwrap();
        assert_eq!(
            payload.len(),
            crate::slot_cache::layer_payload_bytes(&cfg, 1, KvCacheType::F16).unwrap()
        );
        let mut restored = KvCache::new_with_layers(&cfg, 4, KvCacheType::F16, 1).unwrap();
        restored.restore_prefix(1, &payload).unwrap();
        assert_eq!(restored.len(), 1);
    }

    #[test]
    fn int8_attention_matches_f16_within_tolerance() {
        let cfg = kv_test_cfg(4, 2, 8, 8, 1);
        let capacity = 6;
        let mut f16 = KvCache::new(&cfg, capacity, KvCacheType::F16).unwrap();
        let mut i8c = KvCache::new(&cfg, capacity, KvCacheType::Int8).unwrap();
        let mut k = vec![0f32; 16];
        let mut v = vec![0f32; 16];
        for pos in 0..5 {
            for (i, x) in k.iter_mut().enumerate() {
                *x = (((pos * 13 + i * 7) % 23) as f32 - 11.0) / 5.0;
            }
            for (i, x) in v.iter_mut().enumerate() {
                *x = (((pos * 5 + i * 11) % 19) as f32 - 9.0) / 4.0;
            }
            f16.store_kv(0, pos, &k, &v);
            i8c.store_kv(0, pos, &k, &v);
        }
        let q: Vec<f32> = (0..32).map(|i| (i as f32 * 0.61).cos()).collect();
        let mut scores_f16 = vec![0f32; capacity];
        let mut scores_i8 = vec![0f32; capacity];
        let mut out_f16 = vec![0f32; 32];
        let mut out_i8 = vec![0f32; 32];
        let mut k_buf = vec![0f32; capacity * cfg.key_len];
        let mut v_buf = vec![0f32; capacity * cfg.value_len];
        f16.attention(
            0,
            &q,
            &cfg,
            4,
            &mut scores_f16,
            &mut out_f16,
            &mut k_buf,
            &mut v_buf,
        );
        i8c.attention(
            0,
            &q,
            &cfg,
            4,
            &mut scores_i8,
            &mut out_i8,
            &mut k_buf,
            &mut v_buf,
        );
        assert!(out_f16.iter().all(|v| v.is_finite()));
        assert!(out_i8.iter().all(|v| v.is_finite()));
        let max_diff = out_f16
            .iter()
            .zip(&out_i8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let peak = out_f16.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(
            max_diff <= 0.05 * peak.max(1.0),
            "int8 attention max diff {max_diff} (peak {peak})"
        );
    }

    #[test]
    fn int8_attention_zero_scale_and_unaligned_dims_are_safe() {
        // CPU int8 has no 4-element packing requirement: key_len/value_len = 5.
        let cfg = kv_test_cfg(2, 1, 5, 5, 1);
        let capacity = 4;
        let mut cache = KvCache::new(&cfg, capacity, KvCacheType::Int8).unwrap();
        cache.store_kv(0, 0, &[0.0; 5], &[0.0; 5]);
        // cfg.n_head = 2, key_len = 5 -> q has 10 values (two GQA heads share
        // the single KV head).
        let q = [0.5f32, -0.25, 0.75, 0.1, -0.3, 0.2, -0.4, 0.6, 0.0, 0.3];
        let mut scores = vec![0f32; capacity];
        let mut out = vec![9f32; 10];
        let mut k_buf = vec![0f32; capacity * cfg.key_len];
        let mut v_buf = vec![0f32; capacity * cfg.value_len];
        cache.attention(
            0,
            &q,
            &cfg,
            0,
            &mut scores,
            &mut out,
            &mut k_buf,
            &mut v_buf,
        );
        assert!(out.iter().all(|v| v.is_finite() && *v == 0.0));

        // Add a non-zero token: output stays finite and picks up V.
        cache.store_kv(
            0,
            1,
            &[1.0, -1.0, 0.5, 0.0, 0.0],
            &[2.0, 0.0, -2.0, 1.0, 0.5],
        );
        cache.attention(
            0,
            &q,
            &cfg,
            1,
            &mut scores,
            &mut out,
            &mut k_buf,
            &mut v_buf,
        );
        assert!(out.iter().all(|v| v.is_finite()));
        let out0 = &out[0..5];
        // V for token 1 is [2, 0, -2, 1, 0.5] and token 0 contributes zero V.
        assert!(out0[0] > 0.0 && out0[0] <= 2.01, "out0[0]={}", out0[0]);
        assert!(out0[2] < 0.0 && out0[2] >= -2.01, "out0[2]={}", out0[2]);
        assert!((out0[0] + out0[2]).abs() < 1e-4, "out0={out0:?}");
    }
}
