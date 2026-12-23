//! Vision tower inside a DeepSeek-V4.1 legacy v3 container.
//!
//! The container holds the tower next to the text model. It is opened as a
//! virtual `mmproj` GGUF over the same file, so that everything behind it works
//! as with a separate projector file. No tensor data is copied.

use std::collections::BTreeMap;
use std::path::Path;

use loki_gguf::{Backing, GgufFile, Value, VirtualTensorData, VirtualTensorSpec};
use serde_json::Value as Json;

use crate::error::FormatError;
use crate::legacy_v3::LegacyV3File;

const COMPONENT: &str = "vision";
const MODEL_TYPE: &str = "deepseek_v41_vision";

/// Bindings outside the blocks, and their names in the projector. The rows of
/// the first tensor are kernels of `[3, patch, patch]`.
const GLOBAL_TENSORS: [(&str, &str); 11] = [
    ("patch_embedding", "v.patch_embd.weight"),
    ("patch_bias", "v.patch_embd.bias"),
    ("final_norm", "v.post_ln.weight"),
    ("aligner/up", "mm.0.weight"),
    ("aligner/up_bias", "mm.0.bias"),
    ("aligner/out", "mm.2.weight"),
    ("aligner/out_bias", "mm.2.bias"),
    ("image_start", "mm.image_start"),
    ("image_end", "mm.image_end"),
    ("image_newline", "mm.image_newline"),
    ("image_router_bias", "mm.router_bias"),
];

const BLOCK_TENSORS: [(&str, &str); 9] = [
    ("attention_norm", "ln1.weight"),
    ("attention/qkv", "attn_qkv.weight"),
    ("attention/qkv_bias", "attn_qkv.bias"),
    ("attention/output", "attn_out.weight"),
    ("attention/output_bias", "attn_out.bias"),
    ("mlp_norm", "ln2.weight"),
    ("mlp/gate", "ffn_gate.weight"),
    ("mlp/up", "ffn_up.weight"),
    ("mlp/down", "ffn_down.weight"),
];

/// Whether the container holds a DeepSeek-V4.1 vision tower.
pub fn has_deepseek_v41_vision(file: &LegacyV3File) -> bool {
    file.component(COMPONENT)
        .is_some_and(|c| c.model_type.as_deref() == Some(MODEL_TYPE))
}

/// Open the vision tower of a DeepSeek-V4.1 container as a projector file.
/// Shapes are checked by [`crate::MmprojConfig::from_gguf`].
pub fn open_deepseek_v41_vision(path: &Path) -> Result<GgufFile, FormatError> {
    let file = LegacyV3File::open(path)?;
    if !has_deepseek_v41_vision(&file) {
        return Err(FormatError::UnsupportedFormat {
            detail: "the container has no DeepSeek-V4.1 vision tower".into(),
            hint: Some("pass the matching mmproj GGUF instead".into()),
        });
    }
    let invalid = |detail: String| FormatError::UnsupportedLayout {
        detail: format!("DeepSeek-V4.1 vision component: {detail}"),
    };
    let config = file.component(COMPONENT).and_then(|c| c.config.as_ref());
    let get = |key: &str| config.and_then(|c| c.get(key));
    let int = |key: &str| {
        get(key)
            .and_then(Json::as_u64)
            .filter(|v| (1..=u64::from(u32::MAX)).contains(v))
            .ok_or_else(|| invalid(format!("'{key}' is not a positive integer")))
    };
    let float = |key: &str| {
        get(key)
            .and_then(Json::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| invalid(format!("'{key}' is not a number")))
    };
    if get("max_wh_ratio").is_some_and(|v| !v.is_null()) {
        return Err(invalid("'max_wh_ratio' is not supported".into()));
    }
    let (layers, patch, merge) = (
        int("num_hidden_layers")?,
        int("patch_size")?,
        int("downsample_ratio")?,
    );
    if layers > 256 || patch > 128 || merge > 16 {
        return Err(invalid(format!(
            "{layers} layers with patches of {patch} pixels in groups of {merge} exceed the limits"
        )));
    }
    let max_pixels = (patch * merge)
        .pow(2)
        .checked_mul(int("max_image_tokens")?)
        .ok_or_else(|| invalid("'max_image_tokens' is too large".into()))?;

    let mut metadata = BTreeMap::new();
    let mut set = |key: &str, value: Value| metadata.insert(key.to_string(), value);
    let text = |v: &str| Value::String(v.into());
    set("general.architecture", text("clip"));
    set("general.type", text("mmproj"));
    set("general.name", text("DeepSeek-V4.1 vision"));
    set("clip.has_vision_encoder", Value::Bool(true));
    set("clip.projector_type", text("deepseek_v41"));
    for (key, value) in [
        // The tower has no position table, so this is only the side of the
        // smallest image that is not enlarged.
        ("image_size", int("min_pixels")?.isqrt()),
        ("patch_size", patch),
        ("temporal_patch_size", 1),
        ("embedding_length", int("hidden_size")?),
        ("feed_forward_length", int("intermediate_size")?),
        ("block_count", layers),
        ("attention.head_count", int("num_attention_heads")?),
        ("projection_dim", int("projection_dim")?),
        ("spatial_merge_size", merge),
        ("image_min_pixels", int("min_pixels")?),
        ("image_max_pixels", max_pixels),
    ] {
        set(&format!("clip.vision.{key}"), Value::U64(value));
    }
    set(
        "clip.vision.attention.layer_norm_epsilon",
        Value::F32(float("rms_norm_eps")?),
    );
    set(
        "clip.vision.rope.freq_base",
        Value::F32(float("rope_theta")?),
    );

    let mut names: Vec<(String, String)> = GLOBAL_TENSORS
        .iter()
        .map(|(from, to)| (format!("vision/{from}"), to.to_string()))
        .collect();
    for layer in 0..layers {
        names.extend(BLOCK_TENSORS.iter().map(|(from, to)| {
            (
                format!("vision/layers/{layer}/{from}"),
                format!("v.blk.{layer}.{to}"),
            )
        }));
    }
    let known = file
        .bindings()
        .keys()
        .filter(|name| name.starts_with("vision/"))
        .count();
    if known != names.len() {
        return Err(invalid(format!(
            "{known} tensors instead of {}",
            names.len()
        )));
    }
    let mut tensors = Vec::with_capacity(names.len());
    for (from, to) in names {
        let binding = file.resolve_binding(&from)?;
        let mut dims: Vec<u64> = binding.shape.iter().rev().copied().collect();
        if to == "v.patch_embd.weight" && dims.first() == Some(&(3 * patch * patch)) {
            dims.splice(..1, [patch, patch, 3]);
        }
        tensors.push(VirtualTensorSpec {
            name: to,
            dims,
            ty: binding.ty,
            data: VirtualTensorData::Range {
                buffer: 0,
                offset: binding.abs_offset,
                len: binding.byte_len,
            },
        });
    }
    Ok(GgufFile::from_virtual(
        vec![Backing::open(path)?],
        metadata,
        tensors,
    )?)
}
