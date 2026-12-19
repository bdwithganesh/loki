//! Weight layout validation and one-dimensional tensor loading.

use loki_gguf::GgufFile;

use crate::{config::ModelConfig, EngineError};

/// Which optional per-layer tensors exist in this checkpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct LayerFlags {
    pub q_bias: bool,
    pub k_bias: bool,
    pub v_bias: bool,
    pub o_bias: bool,
    pub q_norm: bool,
    pub k_norm: bool,
}

fn dims_string(dims: &[u64]) -> String {
    dims.iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x")
}

fn exp_string(expected: &[u64]) -> String {
    expected
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x")
}

/// Verify a tensor exists, has exactly `expected` dims and a supported quant type.
pub fn check_shape(gguf: &GgufFile, name: &str, expected: &[u64]) -> Result<(), EngineError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    if info.dims.as_slice() != expected {
        return Err(EngineError::TensorShape {
            name: name.to_string(),
            actual: dims_string(&info.dims),
            expected: exp_string(expected),
        });
    }
    if !info.ty.is_supported() {
        return Err(EngineError::UnsupportedTensorType {
            name: name.to_string(),
            ty: format!("{:?}", info.ty),
        });
    }
    Ok(())
}

fn check_optional(gguf: &GgufFile, name: &str, expected: &[u64]) -> Result<bool, EngineError> {
    if gguf.tensor(name).is_none() {
        return Ok(false);
    }
    check_shape(gguf, name, expected)?;
    Ok(true)
}

pub fn layer_flags(gguf: &GgufFile, layer: usize, cfg: &ModelConfig) -> LayerFlags {
    let p = |s: &str| format!("blk.{layer}.{s}");
    let kd = cfg.key_len as u64;
    let e = cfg.n_embd as u64;
    let has = |name: String, dims: &[u64]| {
        gguf.tensor(&name)
            .map(|t| t.dims.as_slice() == dims)
            .unwrap_or(false)
    };
    LayerFlags {
        q_bias: has(p("attn_q.bias"), &[cfg.q_dim() as u64]),
        k_bias: has(p("attn_k.bias"), &[(cfg.n_head_kv * cfg.key_len) as u64]),
        v_bias: has(p("attn_v.bias"), &[(cfg.n_head_kv * cfg.value_len) as u64]),
        o_bias: has(p("attn_output.bias"), &[e]),
        q_norm: has(p("attn_q_norm.weight"), &[kd]),
        k_norm: has(p("attn_k_norm.weight"), &[kd]),
    }
}

/// Load a 1-D tensor (norm weights, biases) as f32, verifying its length.
pub fn load_vector(
    gguf: &GgufFile,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, EngineError> {
    let v = gguf.tensor_f32(name)?;
    if v.len() != expected_len {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' has {} values, expected {expected_len}",
            v.len()
        )));
    }
    Ok(v)
}

pub fn load_optional_vector(
    gguf: &GgufFile,
    name: &str,
    expected_len: usize,
    present: bool,
) -> Result<Option<Vec<f32>>, EngineError> {
    if present {
        Ok(Some(load_vector(gguf, name, expected_len)?))
    } else {
        Ok(None)
    }
}

/// Check every required tensor and every optional tensor shape up front.
pub fn validate_model(gguf: &GgufFile, cfg: &ModelConfig) -> Result<(), EngineError> {
    let e = cfg.n_embd as u64;
    let vocab = cfg.n_vocab as u64;
    let qd = cfg.q_dim() as u64;
    let kd = (cfg.n_head_kv * cfg.key_len) as u64;
    let vd = (cfg.n_head_kv * cfg.value_len) as u64;
    let od = cfg.o_dim() as u64;
    let ff = cfg.n_ff as u64;
    let ffe = cfg.n_ff_expert as u64;
    let ne = cfg.n_expert as u64;

    check_shape(gguf, "token_embd.weight", &[e, vocab])?;
    check_shape(gguf, "output_norm.weight", &[e])?;
    check_optional(gguf, "output.weight", &[e, vocab])?;

    for l in 0..cfg.n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        check_shape(gguf, &p("attn_norm.weight"), &[e])?;
        if gguf.tensor(&p("attn_q.weight")).is_none()
            && gguf.tensor(&p("attn_qkv.weight")).is_some()
        {
            return Err(EngineError::UnsupportedFeature(format!(
                "fused QKV projections in layer {l}"
            )));
        }
        check_shape(gguf, &p("attn_q.weight"), &[e, qd])?;
        check_shape(gguf, &p("attn_k.weight"), &[e, kd])?;
        check_shape(gguf, &p("attn_v.weight"), &[e, vd])?;
        check_shape(gguf, &p("attn_output.weight"), &[od, e])?;
        check_optional(gguf, &p("attn_q.bias"), &[qd])?;
        check_optional(gguf, &p("attn_k.bias"), &[kd])?;
        check_optional(gguf, &p("attn_v.bias"), &[vd])?;
        check_optional(gguf, &p("attn_output.bias"), &[e])?;
        check_optional(gguf, &p("attn_q_norm.weight"), &[cfg.key_len as u64])?;
        check_optional(gguf, &p("attn_k_norm.weight"), &[cfg.key_len as u64])?;
        check_shape(gguf, &p("ffn_norm.weight"), &[e])?;

        if cfg.is_moe() {
            for shexp in [
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                if gguf.tensor(&p(shexp)).is_some() {
                    return Err(EngineError::UnsupportedFeature(format!(
                        "shared-expert MoE tensor '{shexp}'"
                    )));
                }
            }
            check_shape(gguf, &p("ffn_gate_inp.weight"), &[e, ne])?;
            check_shape(gguf, &p("ffn_gate_exps.weight"), &[e, ffe, ne])?;
            check_shape(gguf, &p("ffn_up_exps.weight"), &[e, ffe, ne])?;
            check_shape(gguf, &p("ffn_down_exps.weight"), &[ffe, e, ne])?;
        } else {
            check_shape(gguf, &p("ffn_gate.weight"), &[e, ff])?;
            check_shape(gguf, &p("ffn_up.weight"), &[e, ff])?;
            check_shape(gguf, &p("ffn_down.weight"), &[ff, e])?;
        }
    }
    Ok(())
}
