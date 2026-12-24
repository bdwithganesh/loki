//! CPU forward pass for llama-family dense and MoE transformer models.

use std::f64::consts::PI;
use std::sync::Arc;

use half::f16;
use half::slice::HalfFloatSliceExt;
use loki_gguf::quant::dot_row;
use loki_gguf::{GgmlType, GgufFile};

use crate::config::{split_rotary_pairs, KvCacheType, ModelConfig, RopeScaling};
use crate::cpu_attention::{self, Attention, Cached};
use crate::cpu_products::{multiply, Inputs};
use crate::cpu_vector::{activate, sum_of_squares};
use crate::dense_tier::DenseHostTier;
use crate::host_cache::HostBytes;
use crate::keeps::{as_bytes, HostRows, InMemory, Marks, Plain};
use crate::moe::route_logits;
use crate::par::parallel_for;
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
pub(crate) const CPU_BATCH_MAX: usize = 128;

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

    /// The rows of all layers, for copies of the conversation.
    fn rows(&mut self) -> Vec<HostRows<'_>> {
        fn layers<T: Plain>(numbers: &mut [T], width: usize, capacity: usize) -> Vec<HostRows<'_>> {
            let layers = numbers.chunks_mut((width * capacity).max(1));
            let rows = |layer| HostRows::Fixed(as_bytes(layer), width * size_of::<T>());
            layers.map(rows).collect()
        }
        let (capacity, heads) = (self.capacity, self.n_head_kv);
        match &mut self.storage {
            KvStorage::F16 { k, v } => {
                let mut rows = layers(k, self.k_dim, capacity);
                rows.append(&mut layers(v, self.v_dim, capacity));
                rows
            }
            KvStorage::Int8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                let mut rows = layers(k, self.k_dim, capacity);
                rows.append(&mut layers(v, self.v_dim, capacity));
                rows.append(&mut layers(k_scales, heads, capacity));
                rows.append(&mut layers(v_scales, heads, capacity));
                rows
            }
        }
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
                k_cache[k_base..k_base + k_dim].convert_from_f32_slice(k);
                v_cache[v_base..v_base + v_dim].convert_from_f32_slice(v);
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

    /// Attention over the keys and values of a layer in their configured format.
    pub(crate) fn attention(&self, layer: usize, cfg: &ModelConfig) -> Attention<'_> {
        let part = |base: usize, len: usize| base..base + self.capacity * len;
        let keys = part(self.k_layer_base(layer), self.k_dim);
        let values = part(self.v_layer_base(layer), self.v_dim);
        let (keys, values) = match &self.storage {
            KvStorage::F16 { k, v } => (Cached::F16(&k[keys]), Cached::F16(&v[values])),
            KvStorage::Int8 {
                k,
                v,
                k_scales,
                v_scales,
            } => {
                let scales = part(self.scale_layer_base(layer), self.n_head_kv);
                (
                    Cached::I8(&k[keys], &k_scales[scales.clone()]),
                    Cached::I8(&v[values], &v_scales[scales]),
                )
            }
        };
        Attention {
            keys,
            values,
            heads: cfg.n_head,
            kv_heads: cfg.n_head_kv,
            key_len: cfg.key_len,
            value_len: cfg.value_len,
            rows: self.capacity,
            window: usize::MAX,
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

/// Activations of a pass, `[token][value]` each. They grow with the longest one.
#[derive(Default)]
struct Scratch {
    x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    out: Vec<f32>,
    inputs: Inputs,
    rotations: Rotations,
    attention: cpu_attention::Scratch,
    moe: MoeScratch,
    moe_batch: Option<crate::cpu_moe::MoeBatchScratch>,
    logits: Vec<f32>,
}

impl Scratch {
    fn new(cfg: &ModelConfig) -> Result<Self, EngineError> {
        let mut scratch = Self {
            moe: MoeScratch::new(cfg)?,
            logits: alloc_zeroed(cfg.n_vocab, "runner logits")?,
            ..Self::default()
        };
        scratch.reserve(cfg, 1);
        Ok(scratch)
    }

    fn reserve(&mut self, cfg: &ModelConfig, tokens: usize) {
        // Models with experts have buffers of their own for them.
        let ff = if cfg.is_moe() { 0 } else { cfg.n_ff };
        for (buffer, len) in [
            (&mut self.x, cfg.n_embd),
            (&mut self.norm, cfg.n_embd),
            (&mut self.q, cfg.q_dim()),
            (&mut self.k, cfg.n_head_kv * cfg.key_len),
            (&mut self.v, cfg.n_head_kv * cfg.value_len),
            (&mut self.attn, cfg.o_dim()),
            (&mut self.gate, ff),
            (&mut self.up, ff),
            (&mut self.out, cfg.n_embd),
        ] {
            if buffer.len() < tokens * len {
                buffer.resize(tokens * len, 0.0);
            }
        }
    }
}

/// Buffers for the experts of a single token.
#[derive(Default)]
struct MoeScratch {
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
}

impl MoeScratch {
    fn new(cfg: &ModelConfig) -> Result<Self, EngineError> {
        if !cfg.is_moe() {
            return Ok(Self::default());
        }
        let mul = |a: usize, c: usize, what: &str| {
            a.checked_mul(c)
                .ok_or_else(|| EngineError::Inference(format!("scratch size overflow ({what})")))
        };
        let pairs = cfg.n_expert_used.min(cfg.n_expert);
        Ok(Self {
            router: alloc_zeroed(cfg.n_expert, "runner router")?,
            routes: Vec::new(),
            moe_pair_expert: alloc_zeroed(pairs, "runner moe_pair_expert")?,
            moe_pair_token: alloc_zeroed(pairs, "runner moe_pair_token")?,
            moe_weights: alloc_zeroed(pairs, "runner moe_weights")?,
            moe_pair_of: (0..pairs as u32).collect(),
            moe_act: alloc_zeroed(mul(pairs, cfg.n_ff_expert, "moe_act")?, "runner moe_act")?,
            moe_tmp: alloc_zeroed(mul(pairs, cfg.n_embd, "moe_tmp")?, "runner moe_tmp")?,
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
    /// Optional host-RAM/disk routed-expert tier (standard MoE models only).
    expert_tier: Option<Arc<crate::expert_tier::ExpertTier>>,
    /// Optional explicit host-RAM LRU tier for dense weight tensors
    /// (`gpu+ram`/`cpu+disk` dense runs with a RAM budget).
    dense_tier: Option<Arc<DenseHostTier>>,
}

impl InMemory for Runner {
    fn rows(&mut self) -> Vec<HostRows<'_>> {
        self.kv.rows()
    }

    fn state(&mut self, _pos: usize, _marks: Marks) -> Option<Vec<&mut [u8]>> {
        None
    }

    fn at(&self) -> usize {
        self.kv.pos
    }

    fn go_on(&mut self, tokens: &[u32], _marks: Marks) {
        self.kv.pos = tokens.len();
    }

    fn winds_back(&self, _pos: usize) -> bool {
        true
    }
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
        let scratch = Scratch::new(&cfg)?;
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
        self.check_layers(n_layers)?;
        self.pass(&[token], pos, n_layers)?;
        Ok(self.scratch.x[..self.cfg.n_embd].to_vec())
    }

    fn check_layers(&self, n_layers: usize) -> Result<(), EngineError> {
        if n_layers > self.cfg.n_layer {
            return Err(EngineError::Inference(format!(
                "requested {n_layers} prefix layers but the model has {}",
                self.cfg.n_layer
            )));
        }
        Ok(())
    }

    /// Run the first `n_layers` layers for up to [`CPU_BATCH_MAX`] tokens. Their hidden
    /// states are in `scratch.x` afterwards. `false` if the request was cancelled.
    fn pass(&mut self, tokens: &[u32], start: usize, n_layers: usize) -> Result<bool, EngineError> {
        forward_tokens(
            &self.gguf,
            &self.cfg,
            &mut self.kv,
            &self.layers[..n_layers],
            (&self.rope_freqs, self.rope_attn_factor),
            &mut self.scratch,
            tokens,
            start,
            self.expert_tier.as_deref(),
            self.dense_tier.as_deref(),
        )
    }

    /// Logits of the `tokens` hidden states from the one of `first` on.
    fn head(&mut self, first: usize, tokens: usize, logits: &mut [f32]) -> Result<(), EngineError> {
        let (n_embd, eps) = (self.cfg.n_embd, self.cfg.rms_eps);
        let Scratch {
            x, norm, inputs, ..
        } = &mut self.scratch;
        let hidden = x[first * n_embd..].chunks_exact(n_embd);
        let norm = &mut norm[..tokens * n_embd];
        for (norm, x) in norm.chunks_exact_mut(n_embd).zip(hidden) {
            rmsnorm(x, &self.output_norm, eps, norm);
        }
        let name = if self.tied_output {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        let matrix = Matrix::load(self.dense_tier.as_deref(), &self.gguf, name)?;
        let view = matrix.view()?;
        if self.cfg.is_moe() {
            // The results do not depend on the number of tokens.
            crate::cpu_moe::matmul_batch_exact_view(&view, 0, norm, tokens, logits)?;
        } else {
            inputs.prepare(&[view], tokens);
            for (token, norm) in norm.chunks_exact(n_embd).enumerate() {
                // SAFETY: there is only this thread.
                unsafe { inputs.set(token, norm) };
            }
            multiply(&mut [(view, &mut *logits)], inputs)?;
        }
        if let Some(s) = self.cfg.logit_scale {
            for l in logits.iter_mut() {
                *l *= s;
            }
        }
        if let Some(cap) = self.cfg.final_logit_softcap {
            for l in logits.iter_mut() {
                *l = cap * (*l / cap).tanh();
            }
        }
        Ok(())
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

        let mut pos = start_pos;
        let mut last_len = 0;
        for chunk in tokens.chunks(CPU_BATCH_MAX) {
            if !self.pass(chunk, pos, self.cfg.n_layer)? {
                return Ok(None);
            }
            pos += chunk.len();
            last_len = chunk.len();
        }
        if !need_last_logits {
            return Ok(None);
        }
        let mut logits = std::mem::take(&mut self.scratch.logits);
        let result = self.head(last_len - 1, 1, &mut logits);
        let last = logits.clone();
        self.scratch.logits = logits;
        result.map(|()| Some(last))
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
        let out_len = b_total.checked_mul(n_vocab).ok_or_else(|| {
            EngineError::Inference("verification logits size overflow".to_string())
        })?;
        let mut out = vec![0.0f32; out_len];
        let mut pos = start_pos;
        let logits = out.chunks_mut(CPU_BATCH_MAX * n_vocab);
        for (chunk, logits) in tokens.chunks(CPU_BATCH_MAX).zip(logits) {
            self.pass(chunk, pos, self.cfg.n_layer)?;
            self.head(0, chunk.len(), logits)?;
            pos += chunk.len();
        }
        Ok(out)
    }

    /// Hidden states of `tokens` after the first `n_layers` layers, `[token][n_embd]`,
    /// for the layers on the GPU. There are fewer if the request was cancelled.
    pub fn forward_prefix_hidden_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        n_layers: usize,
    ) -> Result<Vec<f32>, EngineError> {
        self.validate_batch(tokens, start_pos)?;
        self.check_layers(n_layers)?;
        let n_embd = self.cfg.n_embd;
        let mut out = Vec::with_capacity(tokens.len() * n_embd);
        let mut pos = start_pos;
        for chunk in tokens.chunks(CPU_BATCH_MAX) {
            if !self.pass(chunk, pos, n_layers)? {
                break;
            }
            out.extend_from_slice(&self.scratch.x[..chunk.len() * n_embd]);
            pos += chunk.len();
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
        self.pass(&[token], pos, self.cfg.n_layer)?;
        if !need_logits {
            return Ok(());
        }
        let mut logits = std::mem::take(&mut self.scratch.logits);
        let result = self.head(0, 1, &mut logits);
        self.scratch.logits = logits;
        result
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

/// A matrix of the file, or its copy in the optional host-RAM tier.
struct Matrix<'a> {
    info: &'a loki_gguf::TensorInfo,
    bytes: &'a [u8],
    copy: Option<HostBytes>,
    rows: usize,
    cols: usize,
}

impl<'a> Matrix<'a> {
    fn load(
        tier: Option<&DenseHostTier>,
        gguf: &'a GgufFile,
        name: &str,
    ) -> Result<Self, EngineError> {
        let (info, bytes, rows, cols) = gguf.matrix(name)?;
        let copy = match tier {
            Some(tier) if tier.is_enabled() => tier.get_or_copy(name, bytes)?,
            _ => None,
        };
        Ok(Self {
            info,
            bytes,
            copy,
            rows,
            cols,
        })
    }

    fn view(&self) -> Result<MatView<'_>, EngineError> {
        let bytes = self
            .copy
            .as_ref()
            .map_or(self.bytes, |copy| copy.as_slice());
        mat_view_from_matrix(self.info, bytes, self.rows, self.cols, &self.info.name)
    }
}

/// A buffer of vectors that are written by different threads.
pub(crate) struct Vectors {
    data: SendPtr,
    count: usize,
    len: usize,
}

impl Vectors {
    pub(crate) fn new(data: &mut [f32], len: usize) -> Self {
        Self {
            count: data.len() / len.max(1),
            data: SendPtr(data.as_mut_ptr()),
            len,
        }
    }

    /// # Safety
    /// The buffer is alive, and nobody else uses the vector at the same time.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn get(&self, index: usize) -> &mut [f32] {
        assert!(index < self.count);
        // SAFETY: in bounds, the rest is up to the caller.
        unsafe { std::slice::from_raw_parts_mut(self.data.get().add(index * self.len), self.len) }
    }
}

pub(crate) fn add_in_place(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b.iter()) {
        *x += *y;
    }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let scale = 1.0 / (sum_of_squares(x) / x.len() as f32 + eps).sqrt();
    for ((out, x), w) in out.iter_mut().zip(x).zip(w) {
        *out = x * scale * w;
    }
}

fn rmsnorm_heads_inplace(x: &mut [f32], n_heads: usize, head_dim: usize, w: &[f32], eps: f32) {
    for head in x.chunks_exact_mut(head_dim).take(n_heads) {
        let scale = 1.0 / (sum_of_squares(head) / head_dim as f32 + eps).sqrt();
        for (x, w) in head.iter_mut().zip(w) {
            *x = *x * scale * w;
        }
    }
}

pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Rotations of the heads for the tokens of a pass: `[token][cosines, sines]`.
#[derive(Default)]
pub(crate) struct Rotations {
    pairs: usize,
    values: Vec<f32>,
}

impl Rotations {
    pub(crate) fn set(&mut self, freqs: &[f32], factor: f32, start: usize, tokens: usize) {
        self.pairs = freqs.len();
        self.values.clear();
        for pos in start..start + tokens {
            let angles = freqs
                .iter()
                .map(|&freq| (pos as f64 * freq as f64).sin_cos());
            self.values
                .extend(angles.clone().map(|(_, cos)| cos as f32 * factor));
            self.values
                .extend(angles.map(|(sin, _)| sin as f32 * factor));
        }
    }

    /// Rotate the heads of `v` for `token`.
    pub(crate) fn apply(&self, v: &mut [f32], token: usize, head_dim: usize, adjacent_pairs: bool) {
        let pairs = self.pairs;
        let (cos, sin) = self.values[2 * token * pairs..][..2 * pairs].split_at(pairs);
        for head in v.chunks_exact_mut(head_dim) {
            if adjacent_pairs {
                split_rotary_pairs(head, 1, 2 * pairs);
            }
            let (low, high) = head[..2 * pairs].split_at_mut(pairs);
            for (((low, high), cos), sin) in low.iter_mut().zip(high).zip(cos).zip(sin) {
                (*low, *high) = (*low * cos - *high * sin, *low * sin + *high * cos);
            }
        }
    }
}

/// Convert f16 KV cache rows to f32 using F16C when available.
#[inline]
pub(crate) fn convert_f16_to_f32(src: &[f16], dst: &mut [f32]) {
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
    src.convert_to_f32_slice(dst);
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

/// The experts of a layer for a single token.
#[allow(clippy::too_many_arguments)]
fn moe_token_ffn(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    l: usize,
    norm: &[f32],
    scratch: &mut MoeScratch,
    out: &mut [f32],
    expert_tier: Option<&crate::expert_tier::ExpertTier>,
) -> Result<(), EngineError> {
    let lp = format!("blk.{l}.");
    let n_embd = cfg.n_embd;
    let ne = cfg.n_expert;
    let ffe = cfg.n_ff_expert;
    matvec(
        gguf,
        &format!("{lp}ffn_gate_inp.weight"),
        norm,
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
            norm,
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
            norm,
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
        out,
    )?;
    Ok(())
}

/// Run `layers`, a prefix of the ones of the model, for the tokens at positions
/// `start..`. Their hidden states are in `scratch.x` afterwards. `false` if the request
/// was cancelled: the cache is as before then.
///
/// A single token goes through the matrices row by row. More of them share every
/// decoded row, except in models with experts, whose results do not depend on the
/// number of tokens.
#[allow(clippy::too_many_arguments)]
fn forward_tokens(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    kv: &mut KvCache,
    layers: &[Layer1D],
    rope: (&[f32], f32),
    scratch: &mut Scratch,
    tokens: &[u32],
    start: usize,
    expert_tier: Option<&crate::expert_tier::ExpertTier>,
    dense_tier: Option<&DenseHostTier>,
) -> Result<bool, EngineError> {
    let count = tokens.len();
    debug_assert!(count > 0 && count <= CPU_BATCH_MAX);
    let is_moe = cfg.is_moe();
    let n_embd = cfg.n_embd;
    let (q_len, o_len, ff) = (cfg.q_dim(), cfg.o_dim(), cfg.n_ff);
    let k_len = cfg.n_head_kv * cfg.key_len;
    let v_len = cfg.n_head_kv * cfg.value_len;
    scratch.reserve(cfg, count);
    scratch.rotations.set(rope.0, rope.1, start, count);
    let Scratch {
        x,
        norm,
        q,
        k,
        v,
        attn,
        gate,
        up,
        out,
        inputs,
        rotations,
        attention,
        moe,
        moe_batch,
        ..
    } = scratch;
    for (&token, x) in tokens.iter().zip(x.chunks_exact_mut(n_embd)) {
        let embed = gguf.tensor_row_f32("token_embd.weight", token as usize)?;
        if embed.len() != n_embd {
            return Err(EngineError::Inference(
                "embedding row has unexpected length".into(),
            ));
        }
        x.copy_from_slice(&embed);
    }
    // `out[token] = matrix * input[token]` for matrices with the same input, which
    // `fill(token, input)` computes from what is left of `input`.
    let mut products = |names: &[&str],
                        outs: &mut [&mut [f32]],
                        input: &mut [f32],
                        fill: &(dyn Fn(usize, &mut [f32]) + Sync)|
     -> Result<(), EngineError> {
        let matrices = names
            .iter()
            .map(|name| Matrix::load(dense_tier, gguf, name))
            .collect::<Result<Vec<_>, _>>()?;
        let views = matrices
            .iter()
            .map(Matrix::view)
            .collect::<Result<Vec<_>, _>>()?;
        let len = input.len() / count;
        let vectors = Vectors::new(input, len);
        if is_moe {
            // SAFETY: every task has its own token.
            parallel_for(count, |token| fill(token, unsafe { vectors.get(token) }));
            for (view, out) in views.iter().zip(outs) {
                crate::cpu_moe::matmul_batch_exact_view(view, 0, input, count, out)?;
            }
            return Ok(());
        }
        if let Some(view) = views.iter().find(|view| view.cols != len) {
            return Err(EngineError::Inference(format!(
                "'{}' has {} columns instead of {len}",
                names[0], view.cols
            )));
        }
        inputs.prepare(&views, count);
        let prepared = &*inputs;
        parallel_for(count, |token| {
            // SAFETY: every task has its own token.
            unsafe {
                let input = vectors.get(token);
                fill(token, input);
                prepared.set(token, input);
            }
        });
        let mut pairs: Vec<_> = views
            .into_iter()
            .zip(outs.iter_mut().map(|o| &mut **o))
            .collect();
        multiply(&mut pairs, inputs)
    };

    let x = Vectors::new(&mut x[..count * n_embd], n_embd);
    let (q, k, v) = (
        &mut q[..count * q_len],
        &mut k[..count * k_len],
        &mut v[..count * v_len],
    );
    let (attn, out) = (&mut attn[..count * o_len], &mut out[..count * n_embd]);
    for (l, layer) in layers.iter().enumerate() {
        // On a slow processor, a pass takes seconds.
        if count > 1 && crate::cancel::requested() {
            return Ok(false);
        }
        let name = |part: &str| format!("blk.{l}.{part}.weight");
        // SAFETY of the uses of `x`: every task has its own token.
        products(
            &[&name("attn_q"), &name("attn_k"), &name("attn_v")],
            &mut [q, k, v],
            &mut norm[..count * n_embd],
            &|token, norm| rmsnorm(unsafe { x.get(token) }, &layer.attn_norm, cfg.rms_eps, norm),
        )?;
        {
            let (q, k) = (Vectors::new(q, q_len), Vectors::new(k, k_len));
            let v = Vectors::new(v, v_len);
            parallel_for(count, |token| {
                // SAFETY: every task has its own token.
                let (q, k, v) = unsafe { (q.get(token), k.get(token), v.get(token)) };
                let biases = [&layer.q_bias, &layer.k_bias, &layer.v_bias];
                for (vector, bias) in [&mut *q, &mut *k, v].into_iter().zip(biases) {
                    if let Some(bias) = bias {
                        add_in_place(vector, bias);
                    }
                }
                let heads = [
                    (q, &layer.q_norm, cfg.n_head),
                    (k, &layer.k_norm, cfg.n_head_kv),
                ];
                for (vector, norm, heads) in heads {
                    if let Some(norm) = norm {
                        rmsnorm_heads_inplace(vector, heads, cfg.key_len, norm, cfg.rms_eps);
                    }
                    rotations.apply(vector, token, cfg.key_len, cfg.rope_adjacent_pairs);
                }
            });
        }
        for (token, (k, v)) in k.chunks_exact(k_len).zip(v.chunks_exact(v_len)).enumerate() {
            kv.store_kv(l, start + token, k, v);
        }
        kv.attention(l, cfg).run(q, start, attn, attention);
        products(&[&name("attn_output")], &mut [out], attn, &|_, _| {})?;
        let attn_out = Vectors::new(out, n_embd);
        let ffn_norm = |token: usize, norm: &mut [f32]| {
            // SAFETY: as above.
            let (x, out) = unsafe { (x.get(token), attn_out.get(token)) };
            if let Some(bias) = &layer.o_bias {
                add_in_place(out, bias);
            }
            add_in_place(x, out);
            rmsnorm(x, &layer.ffn_norm, cfg.rms_eps, norm);
        };
        if is_moe {
            let norm = &mut norm[..count * n_embd];
            for (token, norm) in norm.chunks_exact_mut(n_embd).enumerate() {
                ffn_norm(token, norm);
            }
            if count == 1 {
                moe_token_ffn(gguf, cfg, l, norm, moe, out, expert_tier)?;
            } else {
                let batch = match moe_batch {
                    Some(batch) => batch,
                    None => moe_batch.insert(crate::cpu_moe::MoeBatchScratch::new(cfg)?),
                };
                let layer = format!("blk.{l}.");
                crate::cpu_moe::moe_batch_ffn(
                    gguf,
                    &layer,
                    cfg,
                    norm,
                    count,
                    batch,
                    out,
                    expert_tier,
                )?;
            }
        } else {
            let (gate, up) = (&mut gate[..count * ff], &mut up[..count * ff]);
            products(
                &[&name("ffn_gate"), &name("ffn_up")],
                &mut [gate, up],
                &mut norm[..count * n_embd],
                &ffn_norm,
            )?;
            let gate = Vectors::new(gate, ff);
            products(&[&name("ffn_down")], &mut [out], up, &|token, up| {
                // SAFETY: as above.
                activate(unsafe { gate.get(token) }, up)
            })?;
        }
        let out = Vectors::new(out, n_embd);
        // SAFETY: as above.
        parallel_for(count, |token| unsafe {
            add_in_place(x.get(token), out.get(token))
        });
    }
    kv.pos = start + count;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut scratch = cpu_attention::Scratch::default();
        let mut out_f16 = vec![0f32; 32];
        let mut out_i8 = vec![0f32; 32];
        f16.attention(0, &cfg)
            .run(&q, 4, &mut out_f16, &mut scratch);
        i8c.attention(0, &cfg).run(&q, 4, &mut out_i8, &mut scratch);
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
        let mut scratch = cpu_attention::Scratch::default();
        let mut out = vec![9f32; 10];
        cache.attention(0, &cfg).run(&q, 0, &mut out, &mut scratch);
        assert!(out.iter().all(|v| v.is_finite() && *v == 0.0));

        // Add a non-zero token: output stays finite and picks up V.
        cache.store_kv(
            0,
            1,
            &[1.0, -1.0, 0.5, 0.0, 0.0],
            &[2.0, 0.0, -2.0, 1.0, 0.5],
        );
        cache.attention(0, &cfg).run(&q, 1, &mut out, &mut scratch);
        assert!(out.iter().all(|v| v.is_finite()));
        let out0 = &out[0..5];
        // V for token 1 is [2, 0, -2, 1, 0.5] and token 0 contributes zero V.
        assert!(out0[0] > 0.0 && out0[0] <= 2.01, "out0[0]={}", out0[0]);
        assert!(out0[2] < 0.0 && out0[2] >= -2.01, "out0[2]={}", out0[2]);
        assert!((out0[0] + out0[2]).abs() < 1e-4, "out0={out0:?}");
    }
}
