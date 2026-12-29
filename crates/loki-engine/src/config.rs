//! Model configuration extracted from GGUF metadata.

use loki_gguf::{GgufFile, Value};
use serde::{Deserialize, Serialize};

use crate::EngineError;

pub const SUPPORTED_ARCHITECTURES: &[&str] =
    &["llama", "mistral", "qwen2", "qwen3", "qwen3moe", "mixtral"];

/// Compute backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// Use the GPU when available and able to load the model, otherwise the CPU.
    #[default]
    Auto,
    Cpu,
    /// Require the GPU backend; fail to load if it cannot initialize.
    Gpu,
}

impl Device {
    pub fn as_str(&self) -> &'static str {
        match self {
            Device::Auto => "auto",
            Device::Cpu => "cpu",
            Device::Gpu => "gpu",
        }
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Device {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Device::Auto),
            "cpu" => Ok(Device::Cpu),
            "gpu" | "wgpu" | "vulkan" | "dx12" => Ok(Device::Gpu),
            other => Err(format!(
                "invalid device '{other}' (expected auto, cpu or gpu)"
            )),
        }
    }
}

/// Storage precision for weight matrices uploaded to the GPU backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuWeightFormat {
    /// Every matrix in the format of the file, or as f16 if the GPU has no kernel for
    /// that. Nothing is lost, and a quantized model needs no more video memory than its
    /// file is large.
    #[default]
    Auto,
    /// Packed f16 pairs in GPU memory (half the VRAM/bandwidth; f32 accumulation).
    F16,
    /// Full f32 weights in GPU memory.
    F32,
    /// Per-row blockwise 8-bit weights: 32-value blocks stored as 32 signed
    /// bytes plus an f32 scale (9 bits/value, ~1.78x smaller than f16).
    Q8_0,
}

impl GpuWeightFormat {
    /// Whether models with a runner of their own accept this. They use the weights of
    /// the file, which older versions called f16.
    pub(crate) fn allows_stored(self) -> bool {
        matches!(self, GpuWeightFormat::Auto | GpuWeightFormat::F16)
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            GpuWeightFormat::Auto => "auto",
            GpuWeightFormat::F16 => "f16",
            GpuWeightFormat::F32 => "f32",
            GpuWeightFormat::Q8_0 => "q8_0",
        }
    }
}

impl std::fmt::Display for GpuWeightFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for GpuWeightFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(GpuWeightFormat::Auto),
            "f16" | "fp16" | "half" => Ok(GpuWeightFormat::F16),
            "f32" | "fp32" | "float" => Ok(GpuWeightFormat::F32),
            "q8_0" | "q8" | "int8" | "q80" => Ok(GpuWeightFormat::Q8_0),
            other => Err(format!(
                "invalid GPU weight format '{other}' (expected auto, f16, f32 or q8_0)"
            )),
        }
    }
}

/// Storage mode requested for GPU MoE expert tensors (`--moe-expert-format`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MoeExpertFormat {
    /// Use raw GGML expert storage when all layers are supported and
    /// block-aligned; otherwise fall back to packed `--gpu-weights` storage.
    #[default]
    Auto,
    /// Require raw GGML expert storage (error clearly if unsupported).
    Raw,
    /// Force packed f16 expert storage.
    F16,
    /// Force packed f32 expert storage.
    F32,
    /// Force packed q8_0 expert storage (Loki's 9-bit packed layout).
    Q8_0,
}

impl MoeExpertFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            MoeExpertFormat::Auto => "auto",
            MoeExpertFormat::Raw => "raw",
            MoeExpertFormat::F16 => "f16",
            MoeExpertFormat::F32 => "f32",
            MoeExpertFormat::Q8_0 => "q8_0",
        }
    }

    /// Packed GPU weight format when this request selects packed storage.
    pub fn packed_format(&self) -> Option<GpuWeightFormat> {
        match self {
            MoeExpertFormat::F16 => Some(GpuWeightFormat::F16),
            MoeExpertFormat::F32 => Some(GpuWeightFormat::F32),
            MoeExpertFormat::Q8_0 => Some(GpuWeightFormat::Q8_0),
            MoeExpertFormat::Auto | MoeExpertFormat::Raw => None,
        }
    }
}

impl std::fmt::Display for MoeExpertFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution strategy for GPU MoE expert FFN (Phase 2B-2 + Phase 2C-1).
///
/// * `Auto` (default): routing/kernels fit the device-routing limits and the
///   plan is eligible, run device-side routing (`moe_route`) plus
///   device-addressed expert kernels: for a complete layer-aligned cache all
///   GPU layers run in a single encoder per token/chunk; when the complete
///   cache does not fit or cannot be layer-aligned (e.g. exceeds the shard
///   limit) but at least one whole layer plus one dynamic slot fits, a
///   deterministic prefix of GPU layers is pinned and preloaded and runs
///   device-routed while the remaining layers use the host-routed legacy path
///   (mixed call). Otherwise use the host-routed legacy path.
/// * `Off`: always use the host-routed legacy path (bit-identical to Phase
///   2B-1; used by tests and A/B benchmarking); disables partial pinning and
///   eager preload.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum MoeFastPath {
    /// Use the device-routed fast path when eligible (default).
    #[default]
    Auto,
    /// Disable the fast path; always use host routing.
    Off,
}

impl MoeFastPath {
    pub fn as_str(&self) -> &'static str {
        match self {
            MoeFastPath::Auto => "auto",
            MoeFastPath::Off => "off",
        }
    }
}

impl std::fmt::Display for MoeFastPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for MoeFastPath {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(MoeFastPath::Auto),
            "off" => Ok(MoeFastPath::Off),
            other => Err(format!(
                "invalid MoE fast-path mode '{other}' (expected auto|off)"
            )),
        }
    }
}

impl std::str::FromStr for MoeExpertFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(MoeExpertFormat::Auto),
            "raw" => Ok(MoeExpertFormat::Raw),
            "f16" | "fp16" | "half" => Ok(MoeExpertFormat::F16),
            "f32" | "fp32" | "float" => Ok(MoeExpertFormat::F32),
            "q8_0" | "q8" | "q80" => Ok(MoeExpertFormat::Q8_0),
            other => Err(format!(
                "invalid MoE expert format '{other}' (expected auto, raw, f16, f32 or q8_0)"
            )),
        }
    }
}

/// Element storage format for the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvCacheType {
    /// Packed f16 values (2 bytes per value); the default, byte-identical to
    /// earlier Loki releases.
    #[default]
    F16,
    /// Symmetric signed 8-bit values (1 byte per value) with one f32 absmax
    /// scale per token per KV head: roughly half the memory of f16.
    Int8,
    /// Unpacked f32 values (4 bytes per value), used internally by the
    /// dedicated `qwen4exp` CPU runner. Not a selectable
    /// dense/GPU KV format (`--kv-type` still accepts only `f16`/`int8`).
    F32,
}

impl KvCacheType {
    pub fn as_str(&self) -> &'static str {
        match self {
            KvCacheType::F16 => "f16",
            KvCacheType::Int8 => "int8",
            KvCacheType::F32 => "f32",
        }
    }

    /// Bytes per stored KV element (excluding per-head scales).
    pub fn value_bytes(&self) -> usize {
        match self {
            KvCacheType::F16 => 2,
            KvCacheType::Int8 => 1,
            KvCacheType::F32 => 4,
        }
    }

    pub fn is_int8(&self) -> bool {
        matches!(self, KvCacheType::Int8)
    }
}

impl std::fmt::Display for KvCacheType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for KvCacheType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "half" => Ok(KvCacheType::F16),
            "int8" | "i8" | "q8" | "q8_0" | "q80" => Ok(KvCacheType::Int8),
            other => Err(format!(
                "invalid KV cache type '{other}' (expected f16 or int8)"
            )),
        }
    }
}

/// GPU layer offload selection (`--gpu-layers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuLayers {
    /// Offload every transformer layer plus the output head (the default).
    #[default]
    All,
    /// Offload exactly the last `n` layers plus the output head (`0` = CPU only,
    /// `n >= n_layer` = full GPU). Values above `n_layer` are clamped by the loader.
    Fixed(usize),
    /// Choose the largest number of GPU layers that fits the VRAM budget.
    Auto,
}

impl GpuLayers {
    pub fn is_auto(&self) -> bool {
        matches!(self, GpuLayers::Auto)
    }
}

impl std::fmt::Display for GpuLayers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuLayers::All => f.write_str("all"),
            GpuLayers::Fixed(n) => write!(f, "{n}"),
            GpuLayers::Auto => f.write_str("auto"),
        }
    }
}

impl std::str::FromStr for GpuLayers {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(GpuLayers::Auto),
            "all" => Ok(GpuLayers::All),
            other => other.parse::<usize>().map(GpuLayers::Fixed).map_err(|_| {
                format!(
                    "invalid GPU layer count '{other}' (expected a non-negative integer or 'auto')"
                )
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RopeScaling {
    None,
    Linear {
        factor: f32,
    },
    Yarn {
        factor: f32,
        original_context_length: usize,
        beta_fast: f32,
        beta_slow: f32,
        log_multiplier: f32,
        attn_factor: Option<f32>,
    },
}

impl RopeScaling {
    pub fn kind(&self) -> &'static str {
        match self {
            RopeScaling::None => "none",
            RopeScaling::Linear { .. } => "linear",
            RopeScaling::Yarn { .. } => "yarn",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub arch: String,
    pub name: String,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_len: usize,
    pub value_len: usize,
    pub rms_eps: f32,
    pub context_length: usize,
    pub rope_freq_base: f32,
    pub rope_dim: usize,
    pub rope_scaling: RopeScaling,
    /// Whether the rows of the Q/K projections are ordered so that adjacent
    /// values form a rotation pair, as in GGUF files of the Llama family. The
    /// engine rotates value `i` with `i + rope_dim / 2`, so it puts such rows
    /// into that order first ([`split_rotary_pairs`]).
    pub rope_adjacent_pairs: bool,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_expert: usize,
    pub logit_scale: Option<f32>,
    pub final_logit_softcap: Option<f32>,
    pub file_type: Option<u32>,
}

/// Reorder one head of Q/K rows from adjacent rotation pairs (`2i`, `2i + 1`) to
/// split halves (`i`, `i + rope_dim / 2`). A row has `row_len` values; rows that
/// are not rotated keep their place.
pub(crate) fn split_rotary_pairs<T: Copy>(head: &mut [T], row_len: usize, rope_dim: usize) {
    let rotated = &mut head[..rope_dim * row_len];
    let source = rotated.to_vec();
    let (low, high) = rotated.split_at_mut(rope_dim / 2 * row_len);
    for ((pair, low), high) in source
        .chunks_exact(2 * row_len)
        .zip(low.chunks_exact_mut(row_len))
        .zip(high.chunks_exact_mut(row_len))
    {
        low.copy_from_slice(&pair[..row_len]);
        high.copy_from_slice(&pair[row_len..]);
    }
}

/// Inverse of [`split_rotary_pairs`] over a whole head, for matrices and vectors.
pub(crate) fn join_rotary_pairs<T: Copy>(head: &mut [T], row_len: usize) {
    let source = head.to_vec();
    let (low, high) = source.split_at(source.len() / 2);
    for ((pair, low), high) in head
        .chunks_exact_mut(2 * row_len)
        .zip(low.chunks_exact(row_len))
        .zip(high.chunks_exact(row_len))
    {
        pair[..row_len].copy_from_slice(low);
        pair[row_len..].copy_from_slice(high);
    }
}

impl ModelConfig {
    /// Whether the GGUF tensor `name` holds Q/K projection rows (weights or
    /// biases) that need [`split_rotary_pairs`].
    pub(crate) fn has_rotary_pair_rows(&self, name: &str) -> bool {
        self.rope_adjacent_pairs
            && [
                "attn_q.weight",
                "attn_k.weight",
                "attn_q.bias",
                "attn_k.bias",
            ]
            .iter()
            .any(|suffix| name.ends_with(suffix))
    }

    pub fn is_moe(&self) -> bool {
        self.n_expert > 0
    }

    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.key_len
    }

    pub fn q_dim(&self) -> usize {
        self.n_head * self.key_len
    }

    pub fn o_dim(&self) -> usize {
        self.n_head * self.value_len
    }

    pub fn gqa_group(&self) -> usize {
        self.n_head / self.n_head_kv
    }

    /// Exact bytes needed to store `layers` layers of KV cache for `capacity`
    /// positions in `kv_type` (one sequence slot), or `None` on overflow.
    ///
    /// f16: 2 bytes per K/V value. int8: 1 byte per K/V value plus one f32
    /// scale per (layer, position, kv_head) for K and for V separately.
    pub fn kv_cache_bytes(
        &self,
        capacity: usize,
        layers: usize,
        kv_type: KvCacheType,
    ) -> Option<usize> {
        let k_dim = self.kv_dim();
        let v_dim = self.n_head_kv.checked_mul(self.value_len)?;
        let mut per_token = k_dim.checked_add(v_dim)?;
        if kv_type == KvCacheType::Int8 {
            // One f32 scale per KV head for K and one for V.
            per_token = per_token.checked_add(self.n_head_kv.checked_mul(2 * 4)?)?;
        }
        let per_token = per_token.checked_mul(kv_type.value_bytes())?;
        layers.checked_mul(capacity)?.checked_mul(per_token)
    }

    /// Check that the attention head dimensions can be packed by the GPU KV
    /// shaders: f16 packs value pairs (even head dims) and int8 packs four
    /// signed bytes per u32 word (head dims divisible by 4).
    pub fn validate_gpu_kv_dims(&self, kv_type: KvCacheType) -> Result<(), String> {
        match kv_type {
            KvCacheType::F16 => {
                if self.key_len % 2 != 0 || self.value_len % 2 != 0 {
                    return Err(format!(
                        "GPU f16 KV cache requires even key_length/value_length, but '{}' has {}/{}; use --kv-type int8 or --device cpu",
                        self.name, self.key_len, self.value_len
                    ));
                }
            }
            KvCacheType::Int8 => {
                if self.key_len % 4 != 0 || self.value_len % 4 != 0 {
                    return Err(format!(
                        "GPU int8 KV cache requires key_length and value_length divisible by 4, but '{}' has key_length {} and value_length {}; use --kv-type f16 or --device cpu",
                        self.name, self.key_len, self.value_len
                    ));
                }
            }
            KvCacheType::F32 => {
                return Err(format!(
                    "GPU f32 KV cache is not supported, but '{}' requested it; use --kv-type f16|int8 or the dedicated qwen4exp CPU backend",
                    self.name
                ));
            }
        }
        Ok(())
    }
}

/// Bytes of KV cache for one sequence slot (see [`ModelConfig::kv_cache_bytes`]).
pub fn kv_cache_bytes(
    cfg: &ModelConfig,
    capacity: usize,
    layers: usize,
    kv_type: KvCacheType,
) -> Option<usize> {
    cfg.kv_cache_bytes(capacity, layers, kv_type)
}

fn invalid(key: &str, reason: &str) -> EngineError {
    EngineError::InvalidMetadata {
        key: key.to_string(),
        reason: reason.to_string(),
    }
}

fn scalar(v: &Value) -> Option<&Value> {
    match v {
        Value::Array { values, .. } => values.first(),
        other => Some(other),
    }
}

fn opt_usize(gguf: &GgufFile, arch: &str, suffix: &str) -> Result<Option<usize>, EngineError> {
    let key = format!("{arch}.{suffix}");
    match gguf.get(&key) {
        None => Ok(None),
        Some(v) => scalar(v)
            .and_then(|s| s.as_u64())
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| invalid(&key, "expected a non-negative integer")),
    }
}

fn req_usize(gguf: &GgufFile, arch: &str, suffix: &str) -> Result<usize, EngineError> {
    let key = format!("{arch}.{suffix}");
    opt_usize(gguf, arch, suffix)?.ok_or_else(|| EngineError::MissingMetadata(key))
}

fn opt_f32(gguf: &GgufFile, arch: &str, suffix: &str) -> Result<Option<f32>, EngineError> {
    let key = format!("{arch}.{suffix}");
    match gguf.get(&key) {
        None => Ok(None),
        Some(v) => scalar(v)
            .and_then(|s| s.as_f32())
            .filter(|x| x.is_finite())
            .map(Some)
            .ok_or_else(|| invalid(&key, "expected a finite number")),
    }
}

fn dims_string(dims: &[u64]) -> String {
    dims.iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x")
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        let arch = gguf
            .architecture()
            .ok_or_else(|| EngineError::MissingMetadata("general.architecture".into()))?
            .to_ascii_lowercase();
        if !SUPPORTED_ARCHITECTURES.contains(&arch.as_str()) {
            return Err(EngineError::UnsupportedArchitecture(arch));
        }
        let name = gguf.get_str("general.name").unwrap_or(&arch).to_string();

        let n_embd = req_usize(gguf, &arch, "embedding_length")?;
        if n_embd == 0 {
            return Err(invalid(
                &format!("{arch}.embedding_length"),
                "must be positive",
            ));
        }
        let n_layer = req_usize(gguf, &arch, "block_count")?;
        if n_layer == 0 {
            return Err(invalid(&format!("{arch}.block_count"), "must be positive"));
        }
        // Each layer has tensors of its own. A damaged number would ask for more memory than
        // there is before the first missing one is noticed.
        if n_layer > gguf.tensors().len() {
            return Err(invalid(
                &format!("{arch}.block_count"),
                "is more than the file has tensors",
            ));
        }
        let n_head = req_usize(gguf, &arch, "attention.head_count")?;
        if n_head == 0 {
            return Err(invalid(
                &format!("{arch}.attention.head_count"),
                "must be positive",
            ));
        }

        // head_count_kv may be stored as a per-layer array; only uniform GQA is supported.
        let n_head_kv = {
            let key = format!("{arch}.attention.head_count_kv");
            match gguf.get(&key) {
                None => n_head,
                Some(Value::Array { values, .. }) => {
                    let first = values
                        .first()
                        .and_then(|v| v.as_u64())
                        .and_then(|n| usize::try_from(n).ok())
                        .filter(|n| *n > 0)
                        .ok_or_else(|| invalid(&key, "expected positive integers"))?;
                    if values.iter().any(|v| v.as_u64() != Some(first as u64)) {
                        return Err(EngineError::UnsupportedFeature(
                            "per-layer varying attention.head_count_kv".into(),
                        ));
                    }
                    first
                }
                Some(v) => scalar(v)
                    .and_then(|s| s.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|n| *n > 0)
                    .ok_or_else(|| invalid(&key, "expected a positive integer"))?,
            }
        };
        if n_head % n_head_kv != 0 {
            return Err(invalid(
                &format!("{arch}.attention.head_count"),
                "head_count must be divisible by head_count_kv",
            ));
        }

        let key_len = match opt_usize(gguf, &arch, "attention.key_length")? {
            Some(v) if v > 0 => v,
            Some(_) => {
                return Err(invalid(
                    &format!("{arch}.attention.key_length"),
                    "must be positive",
                ))
            }
            None => {
                if n_embd % n_head == 0 {
                    n_embd / n_head
                } else {
                    return Err(invalid(
                        &format!("{arch}.attention.key_length"),
                        "missing and embedding_length is not divisible by head_count",
                    ));
                }
            }
        };
        let value_len = match opt_usize(gguf, &arch, "attention.value_length")? {
            Some(v) if v > 0 => v,
            Some(_) => {
                return Err(invalid(
                    &format!("{arch}.attention.value_length"),
                    "must be positive",
                ))
            }
            None => key_len,
        };

        let rms_eps = opt_f32(gguf, &arch, "attention.layer_norm_rms_epsilon")?.unwrap_or(1e-5);
        if rms_eps <= 0.0 {
            return Err(invalid(
                &format!("{arch}.attention.layer_norm_rms_epsilon"),
                "must be positive",
            ));
        }
        let context_length = req_usize(gguf, &arch, "context_length")?;
        if context_length == 0 {
            return Err(invalid(
                &format!("{arch}.context_length"),
                "must be positive",
            ));
        }
        let rope_freq_base = opt_f32(gguf, &arch, "rope.freq_base")?.unwrap_or(10_000.0);
        if rope_freq_base <= 0.0 {
            return Err(invalid(
                &format!("{arch}.rope.freq_base"),
                "must be positive",
            ));
        }
        let rope_dim = opt_usize(gguf, &arch, "rope.dimension_count")?.unwrap_or(key_len);
        if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > key_len {
            return Err(invalid(
                &format!("{arch}.rope.dimension_count"),
                "must be even, positive and <= attention.key_length",
            ));
        }

        let rope_scaling = match gguf
            .get(&format!("{arch}.rope.scaling.type"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            None | Some("none") => RopeScaling::None,
            Some("linear") => {
                let key = format!("{arch}.rope.scaling.factor");
                let factor = opt_f32(gguf, &arch, "rope.scaling.factor")?
                    .ok_or_else(|| EngineError::MissingMetadata(key.clone()))?;
                if factor <= 0.0 {
                    return Err(invalid(&key, "factor must be positive"));
                }
                RopeScaling::Linear { factor }
            }
            Some("yarn") => {
                let key = format!("{arch}.rope.scaling.factor");
                let factor = opt_f32(gguf, &arch, "rope.scaling.factor")?
                    .ok_or_else(|| EngineError::MissingMetadata(key.clone()))?;
                if factor <= 0.0 {
                    return Err(invalid(&key, "factor must be positive"));
                }
                let original_context_length =
                    opt_usize(gguf, &arch, "rope.scaling.original_context_length")?
                        .unwrap_or(context_length);
                let beta_fast = match opt_f32(gguf, &arch, "rope.scaling.yarn_beta_fast")? {
                    Some(v) => v,
                    None => opt_f32(gguf, &arch, "rope.scaling.beta_fast")?.unwrap_or(32.0),
                };
                let beta_slow = match opt_f32(gguf, &arch, "rope.scaling.yarn_beta_slow")? {
                    Some(v) => v,
                    None => opt_f32(gguf, &arch, "rope.scaling.beta_slow")?.unwrap_or(1.0),
                };
                let log_multiplier =
                    opt_f32(gguf, &arch, "rope.scaling.yarn_log_multiplier")?.unwrap_or(1.0);
                let attn_factor = opt_f32(gguf, &arch, "rope.scaling.attn_factor")?;
                if original_context_length == 0 || beta_fast <= 0.0 || beta_slow <= 0.0 {
                    return Err(invalid(
                        &format!("{arch}.rope.scaling"),
                        "invalid yarn parameters",
                    ));
                }
                RopeScaling::Yarn {
                    factor,
                    original_context_length,
                    beta_fast,
                    beta_slow,
                    log_multiplier,
                    attn_factor,
                }
            }
            Some(other) => {
                return Err(EngineError::UnsupportedFeature(format!(
                    "rope scaling type '{other}'"
                )))
            }
        };

        let n_expert = opt_usize(gguf, &arch, "expert_count")?.unwrap_or(0);
        let (n_expert_used, n_ff_expert, n_ff) = if n_expert > 0 {
            let used = opt_usize(gguf, &arch, "expert_used_count")?.unwrap_or(1);
            if used == 0 || used > n_expert {
                return Err(invalid(
                    &format!("{arch}.expert_used_count"),
                    "must be between 1 and expert_count",
                ));
            }
            let ff_exp = req_usize(gguf, &arch, "expert_feed_forward_length")?;
            if ff_exp == 0 {
                return Err(invalid(
                    &format!("{arch}.expert_feed_forward_length"),
                    "must be positive",
                ));
            }
            let ff = opt_usize(gguf, &arch, "feed_forward_length")?.unwrap_or(ff_exp);
            (used, ff_exp, ff)
        } else {
            let ff = req_usize(gguf, &arch, "feed_forward_length")?;
            if ff == 0 {
                return Err(invalid(
                    &format!("{arch}.feed_forward_length"),
                    "must be positive",
                ));
            }
            (0, 0, ff)
        };

        let emb = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::MissingTensor("token_embd.weight".into()))?;
        if emb.dims.len() != 2 || emb.dims[0] != n_embd as u64 || emb.dims[1] == 0 {
            return Err(EngineError::TensorShape {
                name: "token_embd.weight".into(),
                actual: dims_string(&emb.dims),
                expected: format!("{n_embd}x<vocab>"),
            });
        }
        let n_vocab = usize::try_from(emb.dims[1])
            .map_err(|_| invalid("token_embd.weight", "vocab dimension too large"))?;

        let logit_scale = opt_f32(gguf, &arch, "logit_scale")?;
        if let Some(s) = logit_scale {
            if s <= 0.0 {
                return Err(invalid(&format!("{arch}.logit_scale"), "must be positive"));
            }
        }
        let final_logit_softcap = opt_f32(gguf, &arch, "final_logit_softcapping")?;
        if let Some(s) = final_logit_softcap {
            if s <= 0.0 {
                return Err(invalid(
                    &format!("{arch}.final_logit_softcapping"),
                    "must be positive",
                ));
            }
        }

        // Hugging Face checkpoints keep split halves; the direct loader says so.
        let rope_adjacent_pairs = matches!(arch.as_str(), "llama" | "mistral" | "mixtral")
            && !matches!(
                gguf.get(&format!("{arch}.source_rotary_split_half")),
                Some(Value::Bool(true))
            );

        Ok(ModelConfig {
            arch,
            name,
            n_vocab,
            n_embd,
            n_layer,
            n_ff,
            n_head,
            n_head_kv,
            key_len,
            value_len,
            rms_eps,
            context_length,
            rope_freq_base,
            rope_dim,
            rope_adjacent_pairs,
            rope_scaling,
            n_expert,
            n_expert_used,
            n_ff_expert,
            logit_scale,
            final_logit_softcap,
            file_type: gguf.get_u32("general.file_type"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A damaged number of layers gives an error at once instead of asking for memory.
    #[test]
    fn more_layers_than_tensors_are_an_error() {
        let read = |layers: u32| {
            let mut file = loki_gguf::GgufBuilder::new();
            file.add_metadata("general.architecture", Value::String("llama".into()));
            file.add_metadata("llama.embedding_length", Value::U32(16));
            file.add_metadata("llama.block_count", Value::U32(layers));
            let values = [0.0; 16];
            file.add_f32_tensor(
                "output_norm.weight",
                &[16],
                loki_gguf::GgmlType::F32,
                &values,
            )
            .unwrap();
            let file = GgufFile::from_bytes(file.build().unwrap()).unwrap();
            ModelConfig::from_gguf(&file).unwrap_err().to_string()
        };
        assert!(read(0).contains("must be positive"));
        assert!(!read(1).contains("block_count"));
        for layers in [2, 1 << 20, u32::MAX] {
            assert!(read(layers).contains("more than the file has tensors"));
        }
    }

    #[test]
    fn device_parsing_and_display() {
        assert_eq!("auto".parse::<Device>().unwrap(), Device::Auto);
        assert_eq!("CPU".parse::<Device>().unwrap(), Device::Cpu);
        assert_eq!("gpu".parse::<Device>().unwrap(), Device::Gpu);
        assert_eq!("vulkan".parse::<Device>().unwrap(), Device::Gpu);
        assert!("tpu".parse::<Device>().is_err());
        assert_eq!(Device::Auto.to_string(), "auto");
        assert_eq!(Device::default(), Device::Auto);
    }

    #[test]
    fn moe_fast_path_parse_display_and_serde_match_cli_strings() {
        assert_eq!(MoeFastPath::default(), MoeFastPath::Auto);
        for (s, v) in [("auto", MoeFastPath::Auto), ("off", MoeFastPath::Off)] {
            assert_eq!(s.parse::<MoeFastPath>().unwrap(), v);
            assert_eq!(v.as_str(), s);
            assert_eq!(v.to_string(), s);
            assert_eq!(serde_json::to_string(&v).unwrap(), format!("\"{s}\""));
            assert_eq!(
                serde_json::from_str::<MoeFastPath>(&format!("\"{s}\"")).unwrap(),
                v
            );
        }
        assert_eq!("AUTO".parse::<MoeFastPath>().unwrap(), MoeFastPath::Auto);
        assert_eq!(" Off ".parse::<MoeFastPath>().unwrap(), MoeFastPath::Off);
        assert!("on".parse::<MoeFastPath>().is_err());
        assert!("legacy".parse::<MoeFastPath>().is_err());
        // Serde uses the lowercase wire names ("auto"/"off"), not variant
        // identifiers ("Auto"/"Off"), matching as_str/Display/CLI flags.
        assert!(serde_json::from_str::<MoeFastPath>("\"Auto\"").is_err());
        assert!(serde_json::from_str::<MoeFastPath>("\"Off\"").is_err());
    }

    #[test]
    fn gpu_weight_format_parsing_and_display() {
        assert_eq!(
            "f16".parse::<GpuWeightFormat>().unwrap(),
            GpuWeightFormat::F16
        );
        assert_eq!(
            "F32".parse::<GpuWeightFormat>().unwrap(),
            GpuWeightFormat::F32
        );
        for s in ["q8_0", "Q8_0", "q8", "int8", "q80"] {
            assert_eq!(
                s.parse::<GpuWeightFormat>().unwrap(),
                GpuWeightFormat::Q8_0,
                "input {s}"
            );
        }
        assert_eq!(GpuWeightFormat::Q8_0.to_string(), "q8_0");
        assert_eq!(GpuWeightFormat::default(), GpuWeightFormat::Auto);
        assert!("q4_0".parse::<GpuWeightFormat>().is_err());
        assert_eq!(
            serde_json::to_string(&GpuWeightFormat::Q8_0).unwrap(),
            "\"q8_0\""
        );
    }

    #[test]
    fn kv_cache_type_parsing_and_display() {
        assert_eq!(KvCacheType::default(), KvCacheType::F16);
        assert_eq!("f16".parse::<KvCacheType>().unwrap(), KvCacheType::F16);
        assert_eq!("FP16".parse::<KvCacheType>().unwrap(), KvCacheType::F16);
        assert_eq!("half".parse::<KvCacheType>().unwrap(), KvCacheType::F16);
        for s in ["int8", "INT8", "i8", "q8", "q8_0"] {
            assert_eq!(s.parse::<KvCacheType>().unwrap(), KvCacheType::Int8, "{s}");
        }
        assert!("int4".parse::<KvCacheType>().is_err());
        assert_eq!(KvCacheType::F16.to_string(), "f16");
        assert_eq!(KvCacheType::Int8.to_string(), "int8");
        assert_eq!(KvCacheType::F16.value_bytes(), 2);
        assert_eq!(KvCacheType::Int8.value_bytes(), 1);
        assert_eq!(KvCacheType::F32.value_bytes(), 4);
        assert_eq!(KvCacheType::F32.to_string(), "f32");
        assert_eq!(KvCacheType::F32.as_str(), "f32");
        assert!(!KvCacheType::F32.is_int8());
        // `--kv-type` parsing still accepts only the user-selectable formats.
        assert!("f32".parse::<KvCacheType>().is_err());
        assert_eq!(serde_json::to_string(&KvCacheType::F32).unwrap(), "\"f32\"");
        assert_eq!(
            serde_json::to_string(&KvCacheType::Int8).unwrap(),
            "\"int8\""
        );
        assert_eq!(
            serde_json::from_str::<KvCacheType>("\"f16\"").unwrap(),
            KvCacheType::F16
        );
    }

    #[test]
    fn gpu_layers_parsing_and_display() {
        assert_eq!(GpuLayers::default(), GpuLayers::All);
        assert_eq!("auto".parse::<GpuLayers>().unwrap(), GpuLayers::Auto);
        assert_eq!("AUTO".parse::<GpuLayers>().unwrap(), GpuLayers::Auto);
        assert_eq!("all".parse::<GpuLayers>().unwrap(), GpuLayers::All);
        assert_eq!("0".parse::<GpuLayers>().unwrap(), GpuLayers::Fixed(0));
        assert_eq!("16".parse::<GpuLayers>().unwrap(), GpuLayers::Fixed(16));
        assert!("-1".parse::<GpuLayers>().is_err());
        assert!("many".parse::<GpuLayers>().is_err());
        assert_eq!(GpuLayers::All.to_string(), "all");
        assert_eq!(GpuLayers::Auto.to_string(), "auto");
        assert_eq!(GpuLayers::Fixed(8).to_string(), "8");
    }

    fn synthetic_cfg() -> ModelConfig {
        ModelConfig {
            arch: "llama".into(),
            name: "synthetic".into(),
            n_vocab: 100,
            n_embd: 256,
            n_layer: 4,
            n_ff: 512,
            n_head: 4,
            n_head_kv: 2,
            key_len: 64,
            value_len: 64,
            rms_eps: 1e-5,
            context_length: 1024,
            rope_freq_base: 10000.0,
            rope_dim: 64,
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
    fn kv_cache_bytes_accounting_f16_vs_int8() {
        let cfg = synthetic_cfg();
        // 2 kv heads * (64 + 64) = 256 values/token/layer.
        // f16: 512 bytes; int8: 256 data + 2 heads * 2 (K,V) * 4 bytes = 272 bytes.
        assert_eq!(
            cfg.kv_cache_bytes(100, 4, KvCacheType::F16),
            Some(512 * 100 * 4)
        );
        assert_eq!(
            cfg.kv_cache_bytes(100, 4, KvCacheType::Int8),
            Some(272 * 100 * 4)
        );
        assert_eq!(
            kv_cache_bytes(&cfg, 100, 4, KvCacheType::Int8),
            cfg.kv_cache_bytes(100, 4, KvCacheType::Int8)
        );
        assert!(
            cfg.kv_cache_bytes(100, 4, KvCacheType::Int8).unwrap() * 10
                < cfg.kv_cache_bytes(100, 4, KvCacheType::F16).unwrap() * 6
        );
        // One layer for hybrid planning.
        assert_eq!(cfg.kv_cache_bytes(10, 1, KvCacheType::F16), Some(5120));
        assert_eq!(cfg.kv_cache_bytes(10, 1, KvCacheType::Int8), Some(2720));
        assert_eq!(cfg.kv_cache_bytes(0, 4, KvCacheType::F16), Some(0));
        // Overflow returns None instead of panicking.
        assert_eq!(cfg.kv_cache_bytes(usize::MAX, 4, KvCacheType::F16), None);
    }

    #[test]
    fn gpu_kv_dims_validation() {
        let mut cfg = synthetic_cfg();
        assert!(cfg.validate_gpu_kv_dims(KvCacheType::F16).is_ok());
        assert!(cfg.validate_gpu_kv_dims(KvCacheType::Int8).is_ok());
        let err = cfg.validate_gpu_kv_dims(KvCacheType::F32).unwrap_err();
        assert!(err.contains("f32 KV cache is not supported"), "{err}");

        cfg.key_len = 6;
        cfg.value_len = 6;
        assert!(cfg.validate_gpu_kv_dims(KvCacheType::F16).is_ok());
        let err = cfg.validate_gpu_kv_dims(KvCacheType::Int8).unwrap_err();
        assert!(err.contains("divisible by 4"), "{err}");
        assert!(err.contains("--kv-type f16"), "{err}");

        cfg.key_len = 5;
        cfg.value_len = 6;
        let err = cfg.validate_gpu_kv_dims(KvCacheType::F16).unwrap_err();
        assert!(err.contains("even key_length"), "{err}");
        assert!(cfg.validate_gpu_kv_dims(KvCacheType::Int8).is_err());

        cfg.key_len = 6;
        cfg.value_len = 7;
        assert!(cfg.validate_gpu_kv_dims(KvCacheType::F16).is_err());
        assert!(cfg.validate_gpu_kv_dims(KvCacheType::Int8).is_err());
    }
}
