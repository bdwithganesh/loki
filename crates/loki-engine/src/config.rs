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
    /// Packed f16 pairs in GPU memory (half the VRAM/bandwidth; f32 accumulation).
    #[default]
    F16,
    /// Full f32 weights in GPU memory.
    F32,
    /// Per-row blockwise 8-bit weights: 32-value blocks stored as 32 signed
    /// bytes plus an f32 scale (9 bits/value, ~1.78x smaller than f16).
    Q8_0,
}

impl GpuWeightFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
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
            "f16" | "fp16" | "half" => Ok(GpuWeightFormat::F16),
            "f32" | "fp32" | "float" => Ok(GpuWeightFormat::F32),
            "q8_0" | "q8" | "int8" | "q80" => Ok(GpuWeightFormat::Q8_0),
            other => Err(format!(
                "invalid GPU weight format '{other}' (expected f16, f32 or q8_0)"
            )),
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
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_expert: usize,
    pub logit_scale: Option<f32>,
    pub final_logit_softcap: Option<f32>,
    pub file_type: Option<u32>,
}

impl ModelConfig {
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
        assert_eq!(GpuWeightFormat::default(), GpuWeightFormat::F16);
        assert!("q4_0".parse::<GpuWeightFormat>().is_err());
        assert_eq!(
            serde_json::to_string(&GpuWeightFormat::Q8_0).unwrap(),
            "\"q8_0\""
        );
    }
}
