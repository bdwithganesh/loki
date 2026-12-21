//! Hugging Face `config.json` -> GGUF metadata synthesis and validation.
//!
//! Only architectures implemented by `loki-engine` are accepted. Parameters
//! that would silently change inference math (unsupported RoPE scaling,
//! sliding-window attention, shared experts, non-SiLU activations, MLP biases)
//! are rejected with clear errors instead of being ignored.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use loki_gguf::Value;
use serde_json::Value as Json;

use crate::error::{io_at, FormatError};

/// Canonical GGUF architecture names supported for direct HF loading.
pub const SUPPORTED_HF_ARCHS: &[&str] =
    &["llama", "mistral", "qwen2", "qwen3", "qwen3moe", "mixtral"];

#[derive(Debug, Clone, PartialEq)]
pub enum HfRopeScaling {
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

/// Validated geometry and config-derived metadata for a supported HF model.
#[derive(Debug, Clone)]
pub struct HfConfig {
    /// Canonical GGUF architecture (`llama`, `qwen2`, ...).
    pub arch: String,
    pub model_type: String,
    pub name: String,
    pub dir: PathBuf,
    pub config_path: PathBuf,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_len: usize,
    pub value_len: usize,
    pub n_ff: usize,
    pub n_ff_expert: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub rope_dim: usize,
    pub rope_scaling: HfRopeScaling,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub logit_scale: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
    /// Config-derived GGUF metadata keys (without tokenizer metadata).
    pub metadata: BTreeMap<String, Value>,
    pub warnings: Vec<String>,
}

impl HfConfig {
    pub fn is_moe(&self) -> bool {
        self.n_expert > 0
    }
}

/// Summary of config identity even for unsupported architectures (inspection).
#[derive(Debug, Clone, Default)]
pub struct ConfigPeek {
    pub model_type: Option<String>,
    pub architecture: Option<String>,
    pub name: Option<String>,
}

fn invalid(path: &Path, detail: impl Into<String>) -> FormatError {
    FormatError::InvalidConfig {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

fn unsupported(detail: impl Into<String>, hint: impl Into<String>) -> FormatError {
    FormatError::UnsupportedFormat {
        detail: detail.into(),
        hint: Some(hint.into()),
    }
}

fn supported_hint() -> String {
    format!(
        "only {} Hugging Face checkpoints can be loaded directly; convert other architectures to GGUF",
        SUPPORTED_HF_ARCHS.join(", ")
    )
}

fn arch_hint(model_type: &str, arch0: Option<&str>) -> String {
    let lower_type = model_type.to_ascii_lowercase();
    let lower_arch = arch0.unwrap_or("").to_ascii_lowercase();
    if lower_type.contains("dspark") || lower_arch.contains("dspark") {
        return "this is a DSpark draft/auxiliary component, not a causal language model; convert a supported language model checkpoint instead".to_string();
    }
    if lower_type.starts_with("qwen4") || lower_arch.starts_with("qwen4") {
        return "Qwen4-35B-A3B Hugging Face checkpoints are not supported for direct loading in this build; use a Qwen4 GGUF or legacy v3 container".to_string();
    }
    if lower_type.contains("deepseek") || lower_arch.contains("deepseek") {
        return "this architecture is inspect-only; only llama, mistral, qwen2, qwen3, qwen3moe and mixtral Hugging Face checkpoints can be loaded directly".to_string();
    }
    supported_hint()
}

/// Map an HF `model_type` to Loki's canonical architecture name.
pub fn arch_from_model_type(model_type: &str) -> Option<&'static str> {
    Some(match model_type.to_ascii_lowercase().as_str() {
        "llama" => "llama",
        "mistral" => "mistral",
        "qwen2" => "qwen2",
        "qwen3" => "qwen3",
        "qwen3_moe" => "qwen3moe",
        "mixtral" => "mixtral",
        _ => return None,
    })
}

/// Map an HF `architectures[0]` class name to Loki's canonical architecture.
pub fn arch_from_class_name(class: &str) -> Option<&'static str> {
    Some(match class {
        "LlamaForCausalLM" => "llama",
        "MistralForCausalLM" => "mistral",
        "Qwen2ForCausalLM" => "qwen2",
        "Qwen3ForCausalLM" => "qwen3",
        "Qwen3MoeForCausalLM" => "qwen3moe",
        "MixtralForCausalLM" => "mixtral",
        _ => return None,
    })
}

/// Leniently read and parse `<dir>/config.json` (returns `None` if missing or
/// malformed). Used for header-only architecture hints and inspection.
pub fn read_config_lenient(dir: &Path) -> Option<Json> {
    let bytes = std::fs::read(dir.join("config.json")).ok()?;
    let value: Json = serde_json::from_slice(&bytes).ok()?;
    value.is_object().then_some(value)
}

/// Extract config identity fields without validating supported architectures.
pub fn peek_config_from_json(value: &Json) -> ConfigPeek {
    let model_type = value
        .get("model_type")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let architecture = value
        .get("architectures")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let name = value
        .get("_name_or_path")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    ConfigPeek {
        model_type,
        architecture,
        name,
    }
}

/// Canonical architecture name from a config JSON value, if recognized
/// (including `qwen4exp` for CLI guard purposes).
pub fn arch_of_config_json(value: &Json) -> Option<String> {
    let model_type = value
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    let class = value
        .get("architectures")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    if let Some(a) = arch_from_model_type(model_type) {
        return Some(a.to_string());
    }
    if matches!(model_type, "qwen4_exp_text" | "qwen4_moe") || class == "Qwen4ExpForCausalLM" {
        return Some("qwen4exp".to_string());
    }
    if matches!(model_type, "deepseek_v41" | "deepseek_v41_text")
        || class == "DeepseekV41ForCausalLM"
    {
        return Some("deepseek_v41".to_string());
    }
    arch_from_class_name(class).map(str::to_string)
}

/// Load and validate `<dir>/config.json`.
pub fn load_config(dir: &Path) -> Result<HfConfig, FormatError> {
    let config_path = dir.join("config.json");
    let bytes = match std::fs::read(&config_path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(FormatError::MissingConfig {
                dir: dir.to_path_buf(),
            })
        }
        Err(e) => return Err(io_at(&config_path, e)),
    };
    let value: Json = serde_json::from_slice(&bytes)
        .map_err(|e| invalid(&config_path, format!("malformed JSON: {e}")))?;
    if !value.is_object() {
        return Err(invalid(&config_path, "top-level value must be an object"));
    }
    parse_config(&value, dir, &config_path)
}

fn canonical_arch(cfg: &Json, path: &Path) -> Result<(String, String), FormatError> {
    let model_type = cfg
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    if cfg
        .get("model_type")
        .is_some_and(|v| !v.is_null() && !v.is_string())
    {
        return Err(invalid(path, "'model_type' must be a string"));
    }
    let arch0 = match cfg.get("architectures") {
        None | Some(Json::Null) => None,
        Some(Json::Array(items)) => {
            let mut out = None;
            for item in items {
                let s = item
                    .as_str()
                    .ok_or_else(|| invalid(path, "'architectures' must be an array of strings"))?;
                if out.is_none() {
                    out = Some(s.to_string());
                }
            }
            out
        }
        Some(_) => return Err(invalid(path, "'architectures' must be an array of strings")),
    };
    let from_type = arch_from_model_type(&model_type);
    let from_class = arch0.as_deref().and_then(arch_from_class_name);
    let resolved = match (from_type, from_class) {
        (Some(a), Some(b)) if a == b => a.to_string(),
        (Some(a), Some(b)) => {
            return Err(invalid(
                path,
                format!(
                    "model_type '{}' ({a}) conflicts with architectures[0] '{}' ({b})",
                    model_type,
                    arch0.as_deref().unwrap_or("")
                ),
            ))
        }
        (Some(a), None) => {
            if let Some(class) = arch0.as_deref() {
                if !class.is_empty() {
                    return Err(FormatError::UnsupportedArchitecture {
                        model_type: format!("{model_type} (architectures[0]={class})"),
                        hint: supported_hint(),
                    });
                }
            }
            a.to_string()
        }
        (None, Some(b)) if model_type.is_empty() => b.to_string(),
        (None, _) => {
            return Err(FormatError::UnsupportedArchitecture {
                model_type,
                hint: arch_hint(
                    cfg.get("model_type").and_then(|v| v.as_str()).unwrap_or(""),
                    arch0.as_deref(),
                ),
            })
        }
    };
    Ok((resolved, model_type))
}

fn req_usize(cfg: &Json, key: &str, path: &Path) -> Result<usize, FormatError> {
    let v = cfg
        .get(key)
        .ok_or_else(|| invalid(path, format!("missing required field '{key}'")))?;
    let n = v
        .as_u64()
        .ok_or_else(|| invalid(path, format!("'{key}' must be a non-negative integer")))?;
    if n == 0 {
        return Err(invalid(path, format!("'{key}' must be positive")));
    }
    usize::try_from(n).map_err(|_| invalid(path, format!("'{key}' is too large")))
}

fn opt_usize(cfg: &Json, key: &str, path: &Path) -> Result<Option<usize>, FormatError> {
    match cfg.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| invalid(path, format!("'{key}' must be a non-negative integer")))?;
            usize::try_from(n)
                .map(Some)
                .map_err(|_| invalid(path, format!("'{key}' is too large")))
        }
    }
}

fn opt_f64(cfg: &Json, key: &str, path: &Path) -> Result<Option<f64>, FormatError> {
    match cfg.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => {
            let x = v
                .as_f64()
                .ok_or_else(|| invalid(path, format!("'{key}' must be a number")))?;
            if !x.is_finite() {
                return Err(invalid(path, format!("'{key}' must be finite")));
            }
            Ok(Some(x))
        }
    }
}

fn opt_bool(cfg: &Json, key: &str, path: &Path) -> Result<Option<bool>, FormatError> {
    match cfg.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(invalid(path, format!("'{key}' must be a boolean"))),
    }
}

fn opt_str<'a>(cfg: &'a Json, key: &str, path: &Path) -> Result<Option<&'a str>, FormatError> {
    match cfg.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(s)) => Ok(Some(s)),
        Some(_) => Err(invalid(path, format!("'{key}' must be a string"))),
    }
}

fn parse_id_list(value: Option<&Json>, key: &str, path: &Path) -> Result<Vec<u32>, FormatError> {
    let Some(v) = value else {
        return Ok(Vec::new());
    };
    match v {
        Json::Null => Ok(Vec::new()),
        Json::Number(n) => {
            let id = n
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| {
                    invalid(
                        path,
                        format!("'{key}' must be a non-negative 32-bit integer"),
                    )
                })?;
            Ok(vec![id])
        }
        Json::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let id = item
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| {
                        invalid(
                            path,
                            format!("'{key}' must contain non-negative 32-bit integers"),
                        )
                    })?;
                out.push(id);
            }
            Ok(out)
        }
        _ => Err(invalid(
            path,
            format!("'{key}' must be an integer or an array of integers"),
        )),
    }
}

fn u_val(n: usize) -> Value {
    match u32::try_from(n) {
        Ok(v) => Value::U32(v),
        Err(_) => Value::U64(n as u64),
    }
}

fn parse_rope_scaling(
    cfg: &Json,
    arch: &str,
    context_length: usize,
    path: &Path,
) -> Result<(HfRopeScaling, Vec<(String, Value)>), FormatError> {
    let mut keys = Vec::new();
    let rs = match cfg.get("rope_scaling") {
        None | Some(Json::Null) => return Ok((HfRopeScaling::None, keys)),
        Some(Json::Object(obj)) => obj,
        Some(_) => return Err(invalid(path, "'rope_scaling' must be an object or null")),
    };
    let rope_type = match rs.get("rope_type").or_else(|| rs.get("type")) {
        None | Some(Json::Null) => "default".to_string(),
        Some(Json::String(s)) => s.to_ascii_lowercase(),
        Some(_) => return Err(invalid(path, "'rope_scaling.rope_type' must be a string")),
    };
    let rs_f64 = |key: &str| -> Result<Option<f64>, FormatError> {
        match rs.get(key) {
            None | Some(Json::Null) => Ok(None),
            Some(v) => {
                let x = v.as_f64().ok_or_else(|| {
                    invalid(path, format!("'rope_scaling.{key}' must be a number"))
                })?;
                if !x.is_finite() {
                    return Err(invalid(
                        path,
                        format!("'rope_scaling.{key}' must be finite"),
                    ));
                }
                Ok(Some(x))
            }
        }
    };
    match rope_type.as_str() {
        "default" | "none" => Ok((HfRopeScaling::None, keys)),
        "linear" => {
            let factor = rs_f64("factor")?.ok_or_else(|| {
                invalid(path, "'rope_scaling.factor' is required for linear scaling")
            })?;
            if factor <= 0.0 || factor > f32::MAX as f64 {
                return Err(invalid(
                    path,
                    "'rope_scaling.factor' must be positive and finite",
                ));
            }
            keys.push((
                format!("{arch}.rope.scaling.type"),
                Value::String("linear".into()),
            ));
            keys.push((
                format!("{arch}.rope.scaling.factor"),
                Value::F32(factor as f32),
            ));
            Ok((
                HfRopeScaling::Linear {
                    factor: factor as f32,
                },
                keys,
            ))
        }
        "yarn" => {
            let factor = rs_f64("factor")?.ok_or_else(|| {
                invalid(path, "'rope_scaling.factor' is required for yarn scaling")
            })?;
            if factor <= 0.0 || factor > f32::MAX as f64 {
                return Err(invalid(
                    path,
                    "'rope_scaling.factor' must be positive and finite",
                ));
            }
            let original = match rs.get("original_max_position_embeddings") {
                None | Some(Json::Null) => context_length,
                Some(v) => {
                    let n = v.as_u64().ok_or_else(|| {
                        invalid(path, "'rope_scaling.original_max_position_embeddings' must be a positive integer")
                    })?;
                    if n == 0 {
                        return Err(invalid(
                            path,
                            "'rope_scaling.original_max_position_embeddings' must be positive",
                        ));
                    }
                    usize::try_from(n).map_err(|_| {
                        invalid(
                            path,
                            "'rope_scaling.original_max_position_embeddings' is too large",
                        )
                    })?
                }
            };
            let beta_fast = rs_f64("beta_fast")?.unwrap_or(32.0);
            let beta_slow = rs_f64("beta_slow")?.unwrap_or(1.0);
            if beta_fast <= 0.0 || beta_slow <= 0.0 {
                return Err(invalid(
                    path,
                    "'rope_scaling.beta_fast'/'beta_slow' must be positive",
                ));
            }
            // `truncate` selects whether the correction range is truncated
            // (floored/ceiled); the engine always uses the truncated range, so
            // reject `truncate: false` clearly.
            match rs.get("truncate") {
                None | Some(Json::Null) | Some(Json::Bool(true)) => {}
                Some(Json::Bool(false)) => {
                    return Err(unsupported(
                        "rope_scaling.truncate=false is not supported",
                        "the engine always truncates the yarn correction range; use truncate=true (default)",
                    ))
                }
                Some(_) => return Err(invalid(path, "'rope_scaling.truncate' must be a boolean")),
            }
            let explicit_attn_factor = rs_f64("attention_factor")?;
            if let Some(a) = explicit_attn_factor {
                if a <= 0.0 {
                    return Err(invalid(
                        path,
                        "'rope_scaling.attention_factor' must be positive",
                    ));
                }
            }
            let mscale = rs_f64("mscale")?;
            let mscale_all_dim = rs_f64("mscale_all_dim")?;
            for (key, value) in [("mscale", mscale), ("mscale_all_dim", mscale_all_dim)] {
                if let Some(v) = value {
                    if v < 0.0 {
                        return Err(invalid(
                            path,
                            format!("'rope_scaling.{key}' must be non-negative"),
                        ));
                    }
                }
            }
            // HF `_compute_yarn_parameters` semantics: an explicit
            // attention_factor wins; otherwise when both mscale and
            // mscale_all_dim are truthy use
            // get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim);
            // otherwise use the paper default
            // get_mscale(factor) = 1 + 0.1*ln(factor) (factor 4 -> 1.138629...).
            let get_mscale = |scale: f64, m: f64| -> f64 {
                if scale <= 1.0 {
                    1.0
                } else {
                    1.0 + 0.1 * m * scale.ln()
                }
            };
            let attn_factor = match explicit_attn_factor {
                Some(a) => a,
                None => {
                    let both = mscale.is_some_and(|v| v != 0.0)
                        && mscale_all_dim.is_some_and(|v| v != 0.0);
                    let a = if both {
                        get_mscale(factor, mscale.unwrap_or(1.0))
                            / get_mscale(factor, mscale_all_dim.unwrap_or(1.0))
                    } else {
                        get_mscale(factor, 1.0)
                    };
                    if !a.is_finite() || a <= 0.0 {
                        return Err(invalid(
                            path,
                            "computed yarn attention_factor is not positive and finite",
                        ));
                    }
                    a
                }
            };
            let attn_factor_f32 = attn_factor as f32;
            if !attn_factor_f32.is_finite() || attn_factor_f32 <= 0.0 {
                return Err(invalid(
                    path,
                    "yarn attention_factor is out of range for f32",
                ));
            }
            let log_multiplier = match mscale {
                Some(v) if v > 0.0 => v,
                _ => 1.0,
            };
            keys.push((
                format!("{arch}.rope.scaling.type"),
                Value::String("yarn".into()),
            ));
            keys.push((
                format!("{arch}.rope.scaling.factor"),
                Value::F32(factor as f32),
            ));
            keys.push((
                format!("{arch}.rope.scaling.original_context_length"),
                u_val(original),
            ));
            keys.push((
                format!("{arch}.rope.scaling.yarn_beta_fast"),
                Value::F32(beta_fast as f32),
            ));
            keys.push((
                format!("{arch}.rope.scaling.yarn_beta_slow"),
                Value::F32(beta_slow as f32),
            ));
            keys.push((
                format!("{arch}.rope.scaling.attn_factor"),
                Value::F32(attn_factor_f32),
            ));
            keys.push((
                format!("{arch}.rope.scaling.yarn_log_multiplier"),
                Value::F32(log_multiplier as f32),
            ));
            Ok((
                HfRopeScaling::Yarn {
                    factor: factor as f32,
                    original_context_length: original,
                    beta_fast: beta_fast as f32,
                    beta_slow: beta_slow as f32,
                    log_multiplier: log_multiplier as f32,
                    attn_factor: Some(attn_factor_f32),
                },
                keys,
            ))
        }
        other => Err(unsupported(
            format!("rope_scaling type '{other}' is not supported (supported: linear, yarn)"),
            "llama3/dynamic/longrope/mrope/su/dynamic-ntk rope scaling is not implemented",
        )),
    }
}

fn parse_config(cfg: &Json, dir: &Path, path: &Path) -> Result<HfConfig, FormatError> {
    let (arch, model_type) = canonical_arch(cfg, path)?;
    let mut warnings = Vec::new();

    // Reject features the engine does not implement instead of silently
    // ignoring math-changing options.
    let use_sliding_window = opt_bool(cfg, "use_sliding_window", path)?;
    if use_sliding_window == Some(true) {
        return Err(unsupported(
            "use_sliding_window=true is not supported",
            "only full causal attention is implemented",
        ));
    }
    if let Some(sw) = cfg.get("sliding_window") {
        // Qwen2.5-style configs carry a numeric sliding_window while
        // `use_sliding_window: false` explicitly disables it; that is inert and
        // safe. A non-null window without `use_sliding_window: false` means the
        // checkpoint expects sliding-window attention, which the engine lacks.
        if !sw.is_null() && use_sliding_window != Some(false) {
            return Err(unsupported(
                "sliding_window attention is not supported",
                "only full causal attention is implemented; convert to a GGUF without sliding windows",
            ));
        }
    }
    if opt_bool(cfg, "mlp_bias", path)? == Some(true) {
        return Err(unsupported(
            "mlp_bias=true is not supported",
            "the engine does not implement MLP projection biases",
        ));
    }
    if let Some(act) = opt_str(cfg, "hidden_act", path)? {
        if act != "silu" {
            return Err(unsupported(
                format!("hidden_act '{act}' is not supported (supported: silu)"),
                "convert the model or use a checkpoint with silu activations",
            ));
        }
    }

    let n_embd = req_usize(cfg, "hidden_size", path)?;
    let n_layer = req_usize(cfg, "num_hidden_layers", path)?;
    let n_head = req_usize(cfg, "num_attention_heads", path)?;
    let n_head_kv = opt_usize(cfg, "num_key_value_heads", path)?.unwrap_or(n_head);
    if n_head_kv == 0 {
        return Err(invalid(path, "'num_key_value_heads' must be positive"));
    }
    if n_head % n_head_kv != 0 {
        return Err(invalid(
            path,
            format!("num_attention_heads ({n_head}) must be divisible by num_key_value_heads ({n_head_kv})"),
        ));
    }
    let key_len = match opt_usize(cfg, "head_dim", path)? {
        Some(0) => return Err(invalid(path, "'head_dim' must be positive")),
        Some(v) => v,
        None => {
            if n_embd % n_head != 0 {
                return Err(invalid(
                    path,
                    format!("hidden_size ({n_embd}) is not divisible by num_attention_heads ({n_head}) and no head_dim is set"),
                ));
            }
            n_embd / n_head
        }
    };
    let value_len = key_len;
    let vocab_size = req_usize(cfg, "vocab_size", path)?;
    let context_length = req_usize(cfg, "max_position_embeddings", path)?;

    let rms_eps = match opt_f64(cfg, "rms_norm_eps", path)? {
        Some(v) => {
            let f = v as f32;
            if !(f > 0.0) || !f.is_finite() {
                return Err(invalid(path, "'rms_norm_eps' must be positive and finite"));
            }
            f
        }
        None => 1e-5,
    };
    let rope_freq_base = match opt_f64(cfg, "rope_theta", path)? {
        Some(v) => {
            if v <= 0.0 || v > f32::MAX as f64 {
                return Err(invalid(path, "'rope_theta' must be positive and finite"));
            }
            v as f32
        }
        None => 10_000.0,
    };
    let partial_rotary_factor = opt_f64(cfg, "partial_rotary_factor", path)?.unwrap_or(1.0);
    if !(partial_rotary_factor > 0.0 && partial_rotary_factor <= 1.0) {
        return Err(invalid(path, "'partial_rotary_factor' must be in (0, 1]"));
    }
    let rope_dim_f = key_len as f64 * partial_rotary_factor;
    let rope_dim_rounded = rope_dim_f.round();
    if (rope_dim_rounded - rope_dim_f).abs() > 1e-6 {
        return Err(unsupported(
            format!(
                "partial_rotary_factor {partial_rotary_factor} gives a non-integer rotary dimension ({rope_dim_f}) for head_dim {key_len}"
            ),
            "partial rotary dimensions must be whole numbers",
        ));
    }
    let rope_dim = rope_dim_rounded as usize;
    if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > key_len {
        return Err(unsupported(
            format!("computed rope dimension {rope_dim} is invalid for head_dim {key_len} (must be even, positive and <= head_dim)"),
            "unsupported rotary embedding geometry",
        ));
    }

    let (rope_scaling, rope_scaling_keys) = parse_rope_scaling(cfg, &arch, context_length, path)?;

    // Dense vs MoE geometry.
    let is_moe_arch = matches!(arch.as_str(), "qwen3moe" | "mixtral");
    let declared_experts = cfg
        .get("num_experts")
        .or_else(|| cfg.get("num_local_experts"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let (n_ff, n_ff_expert, n_expert, n_expert_used) = if is_moe_arch {
        let (experts_key, expect_shared) = if arch == "mixtral" {
            ("num_local_experts", false)
        } else {
            ("num_experts", true)
        };
        let n_expert = req_usize(cfg, experts_key, path)?;
        let n_expert_used = req_usize(cfg, "num_experts_per_tok", path)?;
        if n_expert_used > n_expert {
            return Err(invalid(
                path,
                format!("num_experts_per_tok ({n_expert_used}) exceeds {experts_key} ({n_expert})"),
            ));
        }
        if expect_shared {
            if let Some(shared) = opt_usize(cfg, "shared_expert_intermediate_size", path)? {
                if shared > 0 {
                    return Err(unsupported(
                        "shared experts (shared_expert_intermediate_size) are not supported",
                        "only MoE checkpoints without shared experts can be loaded directly",
                    ));
                }
            }
            if let Some(step) = opt_usize(cfg, "decoder_sparse_step", path)? {
                if step != 1 {
                    return Err(unsupported(
                        format!("decoder_sparse_step={step} is not supported (expected 1: every layer is MoE)"),
                        "hybrid dense/MoE layer schedules are not implemented",
                    ));
                }
            }
            if let Some(Json::Array(layers)) = cfg.get("mlp_only_layers") {
                if !layers.is_empty() {
                    return Err(unsupported(
                        "mlp_only_layers is non-empty (mixed dense/MoE layers are not supported)",
                        "only models with MoE layers throughout can be loaded directly",
                    ));
                }
            }
            // The engine always renormalizes the selected top-k expert
            // weights after routing, which matches Qwen3MoE only when
            // `norm_topk_prob` is true.
            match opt_bool(cfg, "norm_topk_prob", path)? {
                Some(true) => {}
                Some(false) => {
                    return Err(unsupported(
                        "qwen3moe norm_topk_prob=false is not supported",
                        "the engine always renormalizes the selected top-k expert weights; use a checkpoint with norm_topk_prob=true",
                    ))
                }
                None => {
                    return Err(unsupported(
                        "qwen3moe requires norm_topk_prob=true (field is missing or null)",
                        "the engine always renormalizes the selected top-k expert weights; set norm_topk_prob=true or use a checkpoint/config that does",
                    ))
                }
            }
        }
        let ff_exp = opt_usize(cfg, "moe_intermediate_size", path)?
            .or(opt_usize(cfg, "intermediate_size", path)?)
            .ok_or_else(|| {
                invalid(
                    path,
                    match arch.as_str() {
                        "mixtral" => "missing required field 'intermediate_size'",
                        _ => "missing required field 'moe_intermediate_size' (or 'intermediate_size')",
                    },
                )
            })?;
        if ff_exp == 0 {
            return Err(invalid(path, "expert intermediate size must be positive"));
        }
        (ff_exp, ff_exp, n_expert, n_expert_used)
    } else {
        if declared_experts > 0 {
            return Err(unsupported(
                format!(
                    "config declares {declared_experts} experts for dense architecture '{arch}'"
                ),
                "architecture/model_type mismatch or unsupported hybrid model",
            ));
        }
        let ff = req_usize(cfg, "intermediate_size", path)?;
        (ff, 0, 0, 0)
    };

    let tie_word_embeddings = opt_bool(cfg, "tie_word_embeddings", path)?.unwrap_or(false);
    let logit_scale = match opt_f64(cfg, "logit_scale", path)? {
        Some(v) if v > 0.0 && v <= f32::MAX as f64 => Some(v as f32),
        Some(_) => return Err(invalid(path, "'logit_scale' must be positive and finite")),
        None => None,
    };
    let final_logit_softcapping = match opt_f64(cfg, "final_logit_softcapping", path)? {
        Some(v) if v > 0.0 && v <= f32::MAX as f64 => Some(v as f32),
        Some(_) => {
            return Err(invalid(
                path,
                "'final_logit_softcapping' must be positive and finite",
            ))
        }
        None => None,
    };

    let name = match opt_str(cfg, "_name_or_path", path)? {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => dir
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("model")
            .to_string(),
    };

    // Special token IDs from config.json (tokenizer files can override them).
    let bos_token_id = parse_id_list(cfg.get("bos_token_id"), "bos_token_id", path)?
        .first()
        .copied();
    let eos_token_ids = parse_id_list(cfg.get("eos_token_id"), "eos_token_id", path)?;
    let pad_token_id = parse_id_list(cfg.get("pad_token_id"), "pad_token_id", path)?
        .first()
        .copied();

    let mut metadata = BTreeMap::new();
    let mut put = |k: String, v: Value| {
        metadata.insert(k, v);
    };
    put("general.architecture".into(), Value::String(arch.clone()));
    put("general.name".into(), Value::String(name.clone()));
    put(
        "general.source_format".into(),
        Value::String("safetensors".into()),
    );
    put(format!("{arch}.block_count"), u_val(n_layer));
    put(format!("{arch}.embedding_length"), u_val(n_embd));
    put(format!("{arch}.feed_forward_length"), u_val(n_ff));
    put(format!("{arch}.attention.head_count"), u_val(n_head));
    put(format!("{arch}.attention.head_count_kv"), u_val(n_head_kv));
    put(format!("{arch}.attention.key_length"), u_val(key_len));
    put(format!("{arch}.attention.value_length"), u_val(value_len));
    put(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(rms_eps),
    );
    put(format!("{arch}.context_length"), u_val(context_length));
    put(format!("{arch}.rope.freq_base"), Value::F32(rope_freq_base));
    put(format!("{arch}.rope.dimension_count"), u_val(rope_dim));
    for (k, v) in rope_scaling_keys {
        put(k, v);
    }
    if n_expert > 0 {
        put(format!("{arch}.expert_count"), u_val(n_expert));
        put(format!("{arch}.expert_used_count"), u_val(n_expert_used));
        put(
            format!("{arch}.expert_feed_forward_length"),
            u_val(n_ff_expert),
        );
    }
    if let Some(s) = logit_scale {
        put(format!("{arch}.logit_scale"), Value::F32(s));
    }
    if let Some(s) = final_logit_softcapping {
        put(format!("{arch}.final_logit_softcapping"), Value::F32(s));
    }

    if tie_word_embeddings {
        warnings.push("tie_word_embeddings=true: output head reuses token_embd.weight".to_string());
    }

    Ok(HfConfig {
        arch,
        model_type,
        name,
        dir: dir.to_path_buf(),
        config_path: path.to_path_buf(),
        n_embd,
        n_layer,
        n_head,
        n_head_kv,
        key_len,
        value_len,
        n_ff,
        n_ff_expert,
        n_expert,
        n_expert_used,
        vocab_size,
        context_length,
        rms_eps,
        rope_freq_base,
        rope_dim,
        rope_scaling,
        tie_word_embeddings,
        bos_token_id,
        eos_token_ids,
        pad_token_id,
        logit_scale,
        final_logit_softcapping,
        metadata,
        warnings,
    })
}
