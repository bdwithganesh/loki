//! Reusable multimodal vision support: multimodal-projection (`mmproj`, CLIP-style)
//! GGUF parsing/validation, pure-Rust image decoding and model image preprocessing.
//!
//! The engine executes the vision tower on the CPU using the mapped `mmproj`
//! tensors directly (no full weight materialization); this module owns the
//! format-level contract and the strict 12 GB-safe resource limits. See
//! `docs/VISION.md` for the supported-tower coverage table and limits.

use std::io::Read;
use std::path::Path;

use loki_gguf::{GgmlType, GgufFile, TensorInfo, Value};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum encoded image file size accepted by the decoder (32 MiB).
pub const MAX_IMAGE_FILE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum decoded source image dimensions (pixels); larger images are rejected
/// before any pixel buffer is allocated.
pub const MAX_IMAGE_PIXELS: u64 = 16 * 1024 * 1024;
/// Default limit on the pixels of a resized image. At patch size 14 this is
/// 1024 patches or 256 tokens, which the large models read in about 30 seconds.
pub const DEFAULT_VISION_PIXELS: u64 = 200_704;
/// The same for Qwen4, which reads its 980 tokens in a few seconds. Text in a
/// screenshot stays legible.
pub const DEFAULT_QWEN_VISION_PIXELS: u64 = 1_003_520;
/// The same for DeepSeek-V4.1: up to 341 tokens. It enlarges every image to at
/// least half of this.
pub const DEFAULT_DEEPSEEK_VISION_PIXELS: u64 = 602_112;
/// Maximum vision patches accepted by one tower forward pass.
pub const MAX_VISION_PATCHES: usize = 9216;
/// Maximum f32 elements in one tower activation buffer (64 MiB); caps
/// `patches * hidden_size` for pathological synthetic geometries.
pub const MAX_VISION_ACTIVATION_VALUES: usize = 16 * 1024 * 1024;
/// Maximum tensors in one `mmproj` GGUF.
pub const MAX_MMPROJ_TENSORS: usize = 4096;
/// Maximum total `mmproj` tensor bytes (8 GiB).
pub const MAX_MMPROJ_BYTES: u64 = 8 * 1024 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum VisionError {
    #[error("invalid mmproj metadata '{key}': {reason}")]
    InvalidMetadata { key: String, reason: String },
    #[error("unsupported vision projector '{0}'")]
    UnsupportedProjector(String),
    #[error("missing mmproj tensor '{0}'")]
    MissingTensor(String),
    #[error("unexpected mmproj tensor '{0}'")]
    UnexpectedTensor(String),
    #[error("mmproj tensor '{name}' has dims [{actual}], expected [{expected}]")]
    TensorShape {
        name: String,
        actual: String,
        expected: String,
    },
    #[error("mmproj tensor '{name}' uses unsupported type {ty}")]
    UnsupportedTensorType { name: String, ty: String },
    #[error("mmproj tensor '{name}': {detail}")]
    TensorLayout { name: String, detail: String },
    #[error("vision limit exceeded: {what} (limit {limit})")]
    Limit { what: String, limit: u64 },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("GGUF error: {0}")]
    Gguf(#[from] loki_gguf::GgufError),
    #[error("{0}")]
    Container(Box<crate::FormatError>),
    #[error("unsupported or corrupt image: {0}")]
    Image(String),
}

fn invalid(key: &str, reason: impl Into<String>) -> VisionError {
    VisionError::InvalidMetadata {
        key: key.to_string(),
        reason: reason.into(),
    }
}

/// Supported vision projector families.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionProjector {
    /// MiniMax-M3.1-Flash (`clip.projector_type = minimax_m3`).
    MinimaxM3,
    /// Qwen3-VL / Qwen4 merger (`qwen3vl_merger`).
    Qwen3VlMerger,
    /// GLM-5 vision (`glm5v`).
    Glm5V,
    /// MiMo-V2.6 vision (`mimovl`).
    MimoVl,
    /// Muse-Glimmer (`muse-glimmer` or `muse-glimmer-1.5`).
    MuseGlimmer,
    /// DeepSeek-V4.1, whose tower is inside its container (`deepseek_v41`).
    DeepSeekV41,
    /// Any other projector string.
    Other(String),
}

/// Projector types with an executable vision tower.
pub const SUPPORTED_PROJECTORS: &str =
    "minimax_m3, qwen3vl_merger, glm5v, mimovl, muse-glimmer, deepseek_v41";

impl VisionProjector {
    pub fn parse(name: &str) -> Self {
        match name {
            "minimax_m3" => VisionProjector::MinimaxM3,
            "qwen3vl_merger" => VisionProjector::Qwen3VlMerger,
            "glm5v" => VisionProjector::Glm5V,
            "mimovl" => VisionProjector::MimoVl,
            "muse-glimmer" | "muse-glimmer-1.5" => VisionProjector::MuseGlimmer,
            "deepseek_v41" => VisionProjector::DeepSeekV41,
            other => VisionProjector::Other(other.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            VisionProjector::MinimaxM3 => "minimax_m3",
            VisionProjector::Qwen3VlMerger => "qwen3vl_merger",
            VisionProjector::Glm5V => "glm5v",
            VisionProjector::MimoVl => "mimovl",
            VisionProjector::MuseGlimmer => "muse-glimmer",
            VisionProjector::DeepSeekV41 => "deepseek_v41",
            VisionProjector::Other(s) => s,
        }
    }
}

/// Patches that a patch attends to in one block of the tower.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionAttention {
    /// All of them.
    Full,
    /// Those at most so many places away, with the merged tokens row by row.
    Rows(usize),
    /// Those at most so many places away, with the merged tokens column by column.
    Columns(usize),
    /// Those in the same square, with so many patches per side.
    Window(usize),
}

/// Parsed `clip`/`mmproj` GGUF metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MmprojConfig {
    pub name: String,
    pub projector_type: VisionProjector,
    pub image_size: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    /// Heads of keys and values; each serves as many query heads.
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// One entry per block.
    pub attention: Vec<VisionAttention>,
    pub projection_dim: usize,
    pub spatial_merge_size: usize,
    /// Side of the learned position table, for towers that have one.
    pub position_grid: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub image_min_pixels: u64,
    pub image_max_pixels: u64,
    /// `clip.projector_hidden_size` style override when present in metadata.
    pub projector_hidden_size: Option<usize>,
    /// Limit on the pixels of a resized image, besides `image_max_pixels`.
    pub pixel_limit: u64,
    /// Limit on the gated feed-forward activations (GLM-5 vision).
    pub swiglu_clamp: Option<f32>,
}

/// Condensed summary exposed in engine `ModelInfo`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionSummary {
    pub mmproj_path: String,
    pub projector_type: String,
    pub supported: bool,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub image_size: usize,
    pub spatial_merge_size: usize,
    pub text_hidden_size: usize,
    pub projector_hidden_size: usize,
    pub tensor_count: usize,
    pub tensor_bytes: u64,
}

fn req_usize(gguf: &GgufFile, key: &str) -> Result<usize, VisionError> {
    let value = gguf
        .get(key)
        .ok_or_else(|| invalid(key, "missing required metadata"))?
        .as_u64()
        .ok_or_else(|| invalid(key, "expected a non-negative integer"))?;
    usize::try_from(value).map_err(|_| invalid(key, "value does not fit in usize"))
}

fn opt_usize(gguf: &GgufFile, key: &str) -> Result<Option<usize>, VisionError> {
    match gguf.get(key) {
        None => Ok(None),
        Some(v) => {
            let value = v
                .as_u64()
                .ok_or_else(|| invalid(key, "expected a non-negative integer"))?;
            usize::try_from(value)
                .map(Some)
                .map_err(|_| invalid(key, "value does not fit in usize"))
        }
    }
}

fn opt_f32(gguf: &GgufFile, key: &str) -> Result<Option<f32>, VisionError> {
    match gguf.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_f32()
            .filter(|v| v.is_finite())
            .map(Some)
            .ok_or_else(|| invalid(key, "expected a finite number")),
    }
}

fn rgb3(gguf: &GgufFile, key: &str, default: [f32; 3]) -> Result<[f32; 3], VisionError> {
    let Some(value) = gguf.get(key) else {
        return Ok(default);
    };
    let arr = value
        .as_f32_array()
        .ok_or_else(|| invalid(key, "expected a numeric array"))?;
    if arr.len() != 3 {
        return Err(invalid(
            key,
            format!("expected 3 values, got {}", arr.len()),
        ));
    }
    let mut out = [0f32; 3];
    for (i, v) in arr.iter().enumerate() {
        if !v.is_finite() {
            return Err(invalid(key, "values must be finite"));
        }
        out[i] = *v;
    }
    Ok(out)
}

fn checked_mul(key: &str, a: usize, b: usize) -> Result<usize, VisionError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid(key, format!("dimension overflow ({a} * {b})")))
}

const KNOWN_VISION_KEYS: &[&str] = &[
    "clip.vision.projection_dim",
    "clip.vision.image_size",
    "clip.vision.patch_size",
    "clip.vision.temporal_patch_size",
    "clip.vision.embedding_length",
    "clip.vision.feed_forward_length",
    "clip.vision.block_count",
    "clip.vision.attention.head_count",
    "clip.vision.attention.head_count_kv",
    "clip.vision.attention.layer_norm_epsilon",
    "clip.vision.image_mean",
    "clip.vision.image_std",
    "clip.vision.spatial_merge_size",
    "clip.vision.rope.freq_base",
    "clip.vision.is_deepstack_layers",
    "clip.vision.image_min_pixels",
    "clip.vision.image_max_pixels",
    "clip.vision.swiglu_clamp",
    "clip.vision.projector_hidden_size",
    "clip.vision.projector_type",
    "clip.vision.window_size",
    "clip.vision.wa_pattern_mode",
];

/// Tensors of an audio tower in the same file, which are not used.
fn is_audio_tensor(name: &str) -> bool {
    name.starts_with("a.") || name.starts_with("mm.a.")
}

/// Head size of a MiMo tower, which is not the hidden size divided by the heads.
fn mimo_head_dim(gguf: &GgufFile, heads: usize, kv_heads: usize) -> Result<usize, VisionError> {
    let qkv = tensor_named(gguf, "v.blk.0.attn_qkv.weight")?;
    let rows = qkv.dims.get(1).copied().unwrap_or(0) as usize;
    let parts = heads + 2 * kv_heads;
    if parts == 0 || rows == 0 || rows % parts != 0 {
        return Err(VisionError::TensorLayout {
            name: qkv.name.clone(),
            detail: format!("{rows} rows do not split into {parts} heads"),
        });
    }
    Ok(rows / parts)
}

/// Side of the position table of Muse, which is smaller than the largest image.
fn muse_position_grid(gguf: &GgufFile) -> Result<usize, VisionError> {
    let table = tensor_named(gguf, "v.position_embd.weight")?;
    let rows = table.dims.get(1).copied().unwrap_or(0) as usize;
    let side = rows.isqrt();
    if side == 0 || side * side != rows {
        return Err(VisionError::TensorLayout {
            name: table.name.clone(),
            detail: format!("{rows} positions are not a square"),
        });
    }
    Ok(side)
}

/// Attention of every MiMo block: -1 is full, 0 by rows and 1 by columns.
fn mimo_attention(gguf: &GgufFile, layers: usize) -> Result<Vec<VisionAttention>, VisionError> {
    let window = req_usize(gguf, "clip.vision.window_size")?;
    let key = "clip.vision.wa_pattern_mode";
    let modes = gguf
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| invalid(key, "expected an array"))?;
    if modes.len() != layers {
        return Err(invalid(key, format!("expected {layers} values")));
    }
    modes
        .iter()
        .map(|mode| match mode.as_i64() {
            Some(-1) => Ok(VisionAttention::Full),
            Some(0) => Ok(VisionAttention::Rows(window)),
            Some(1) => Ok(VisionAttention::Columns(window)),
            _ => Err(invalid(key, "expected -1, 0 or 1")),
        })
        .collect()
}

impl MmprojConfig {
    /// Parse and validate `mmproj` metadata without touching tensor payloads.
    pub fn parse_metadata(gguf: &GgufFile) -> Result<Self, VisionError> {
        if gguf.architecture() != Some("clip") {
            return Err(invalid(
                "general.architecture",
                format!(
                    "expected \"clip\" for a multimodal projector, got {:?}",
                    gguf.architecture()
                ),
            ));
        }
        if let Some(kind) = gguf.get_str("general.type") {
            if kind != "mmproj" {
                return Err(invalid(
                    "general.type",
                    format!("expected \"mmproj\", got {kind:?}"),
                ));
            }
        }
        if gguf.get_bool("clip.has_text_encoder") == Some(true) {
            return Err(VisionError::UnsupportedProjector(
                "clip.has_text_encoder (combined CLIP text+vision weights are not supported)"
                    .into(),
            ));
        }
        if gguf.get_bool("clip.has_vision_encoder") == Some(false) {
            return Err(VisionError::UnsupportedProjector(
                "mmproj has no vision encoder".into(),
            ));
        }
        for key in gguf.metadata().keys() {
            if key.starts_with("clip.vision.") && !KNOWN_VISION_KEYS.contains(&key.as_str()) {
                return Err(VisionError::UnsupportedProjector(format!(
                    "unknown vision metadata key '{key}'"
                )));
            }
        }
        let projector_name = gguf
            .get_str("clip.projector_type")
            .or_else(|| gguf.get_str("clip.vision.projector_type"))
            .ok_or_else(|| invalid("clip.projector_type", "missing required metadata"))?
            .to_string();
        let projector_type = VisionProjector::parse(&projector_name);

        let name = gguf.get_str("general.name").unwrap_or("mmproj").to_string();
        let image_size = req_usize(gguf, "clip.vision.image_size")?;
        let patch_size = req_usize(gguf, "clip.vision.patch_size")?;
        let temporal_patch_size = opt_usize(gguf, "clip.vision.temporal_patch_size")?.unwrap_or(2);
        let hidden_size = req_usize(gguf, "clip.vision.embedding_length")?;
        let intermediate_size = req_usize(gguf, "clip.vision.feed_forward_length")?;
        let num_hidden_layers = req_usize(gguf, "clip.vision.block_count")?;
        let num_attention_heads = req_usize(gguf, "clip.vision.attention.head_count")?;
        let projection_dim = req_usize(gguf, "clip.vision.projection_dim")?;
        let spatial_merge_size = opt_usize(gguf, "clip.vision.spatial_merge_size")?.unwrap_or(1);
        let layer_norm_eps =
            opt_f32(gguf, "clip.vision.attention.layer_norm_epsilon")?.unwrap_or(1e-5);
        let rope_theta = opt_f32(gguf, "clip.vision.rope.freq_base")?.unwrap_or(10_000.0);
        let image_mean = rgb3(gguf, "clip.vision.image_mean", [0.5, 0.5, 0.5])?;
        let image_std = rgb3(gguf, "clip.vision.image_std", [0.5, 0.5, 0.5])?;
        // Files of the Qwen family do not carry their limits: 8 to 4096 tokens.
        // Files of Muse do not either: 1 to 4096 tokens.
        let token_pixels = (patch_size * spatial_merge_size).pow(2) as u64;
        let (min_pixels, max_pixels) = match projector_type {
            VisionProjector::Qwen3VlMerger => (8 * token_pixels, 4096 * token_pixels),
            VisionProjector::MuseGlimmer => (token_pixels, 4096 * token_pixels),
            _ => (4 * 28 * 28, 28 * 28 * 1280),
        };
        let pixel_limit = match projector_type {
            VisionProjector::Qwen3VlMerger => DEFAULT_QWEN_VISION_PIXELS,
            VisionProjector::DeepSeekV41 => DEFAULT_DEEPSEEK_VISION_PIXELS,
            _ => DEFAULT_VISION_PIXELS,
        };
        let image_min_pixels =
            opt_usize(gguf, "clip.vision.image_min_pixels")?.map_or(min_pixels, |v| v as u64);
        let image_max_pixels =
            opt_usize(gguf, "clip.vision.image_max_pixels")?.map_or(max_pixels, |v| v as u64);
        let projector_hidden_size = opt_usize(gguf, "clip.vision.projector_hidden_size")?;
        let swiglu_clamp = opt_f32(gguf, "clip.vision.swiglu_clamp")?;
        if swiglu_clamp.is_some_and(|limit| limit <= 0.0) {
            return Err(invalid("clip.vision.swiglu_clamp", "must be positive"));
        }
        let deepstack = gguf
            .get("clip.vision.is_deepstack_layers")
            .and_then(Value::as_array);
        if deepstack.is_some_and(|layers| layers.iter().any(|v| v.as_bool() == Some(true))) {
            return Err(VisionError::UnsupportedProjector(
                "clip.vision.is_deepstack_layers (DeepStack features are not supported)".into(),
            ));
        }

        if image_size == 0
            || patch_size == 0
            || temporal_patch_size == 0
            || hidden_size == 0
            || intermediate_size == 0
            || num_hidden_layers == 0
            || num_attention_heads == 0
            || projection_dim == 0
            || spatial_merge_size == 0
        {
            return Err(invalid(
                "clip.vision",
                "geometry dimensions must all be positive",
            ));
        }
        if num_hidden_layers > 256
            || hidden_size > 16_384
            || intermediate_size > 131_072
            || num_attention_heads > 512
            || patch_size > 128
            || spatial_merge_size > 16
        {
            return Err(VisionError::Limit {
                what: "mmproj geometry".into(),
                limit: 16_384,
            });
        }
        if hidden_size % num_attention_heads != 0 {
            return Err(invalid(
                "clip.vision.attention.head_count",
                "embedding_length is not divisible by head_count",
            ));
        }
        let num_kv_heads = match opt_usize(gguf, "clip.vision.attention.head_count_kv")? {
            Some(heads) if projector_type == VisionProjector::MimoVl => heads,
            _ => num_attention_heads,
        };
        if num_kv_heads == 0 || num_attention_heads % num_kv_heads != 0 {
            return Err(invalid(
                "clip.vision.attention.head_count_kv",
                "head_count is not divisible by head_count_kv",
            ));
        }
        let head_dim = match projector_type {
            VisionProjector::MimoVl => mimo_head_dim(gguf, num_attention_heads, num_kv_heads)?,
            _ => hidden_size / num_attention_heads,
        };
        let position_grid = match projector_type {
            VisionProjector::MuseGlimmer => muse_position_grid(gguf)?,
            _ => image_size / patch_size,
        };
        let attention = match projector_type {
            VisionProjector::MimoVl => mimo_attention(gguf, num_hidden_layers)?,
            // Every fourth block and the last one see the whole image.
            VisionProjector::MuseGlimmer => (1..=num_hidden_layers)
                .map(|block| match block % 4 {
                    0 => VisionAttention::Full,
                    _ if block == num_hidden_layers => VisionAttention::Full,
                    _ => VisionAttention::Window(position_grid),
                })
                .collect(),
            _ => vec![VisionAttention::Full; num_hidden_layers],
        };
        if !(layer_norm_eps > 0.0 && layer_norm_eps <= 1e-2) {
            return Err(invalid(
                "clip.vision.attention.layer_norm_epsilon",
                "must be in (0, 1e-2]",
            ));
        }
        if !(rope_theta > 1.0 && rope_theta.is_finite()) {
            return Err(invalid("clip.vision.rope.freq_base", "must be > 1"));
        }
        if image_std.iter().any(|v| !(*v > 0.0)) {
            return Err(invalid("clip.vision.image_std", "values must be positive"));
        }
        if image_min_pixels == 0 || image_max_pixels < image_min_pixels {
            return Err(invalid(
                "clip.vision.image_max_pixels",
                "must be >= image_min_pixels > 0",
            ));
        }
        let _ = checked_mul("clip.vision.hidden", hidden_size, hidden_size)?;
        let _ = checked_mul("clip.vision.feed_forward", hidden_size, intermediate_size)?;
        let _ = checked_mul("clip.vision.projection", projection_dim, projection_dim)?;
        let _ = checked_mul(
            "clip.vision.spatial_merge",
            spatial_merge_size,
            spatial_merge_size,
        )?;
        Ok(Self {
            name,
            projector_type,
            image_size,
            patch_size,
            temporal_patch_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_kv_heads,
            head_dim,
            attention,
            projection_dim,
            spatial_merge_size,
            position_grid,
            layer_norm_eps,
            rope_theta,
            image_mean,
            image_std,
            image_min_pixels,
            image_max_pixels,
            projector_hidden_size,
            pixel_limit,
            swiglu_clamp,
        })
    }

    pub fn patch_dim(&self) -> Result<usize, VisionError> {
        let spatial = checked_mul("clip.vision.patch_size", self.patch_size, self.patch_size)?;
        let channels = checked_mul("clip.vision.in_channels", 3, spatial)?;
        checked_mul(
            "clip.vision.temporal_patch_size",
            channels,
            self.temporal_patch_size,
        )
    }

    pub fn merged_hidden_size(&self) -> Result<usize, VisionError> {
        let unit = checked_mul(
            "clip.vision.spatial_merge_size",
            self.spatial_merge_size,
            self.spatial_merge_size,
        )?;
        checked_mul("clip.vision.projection_dim", self.projection_dim, unit)
    }

    /// Side of the squares of patches that follow each other in the pixels.
    /// DeepSeek takes its patches row by row and merges them after the blocks.
    pub fn patch_block(&self) -> usize {
        match self.projector_type {
            VisionProjector::DeepSeekV41 => 1,
            _ => self.spatial_merge_size,
        }
    }

    /// Prompt tokens of an image with this grid of patches. DeepSeek adds one at
    /// the end of every row, one before the image and one after it.
    pub fn image_tokens(&self, grid_h: usize, grid_w: usize) -> usize {
        let merge = self.spatial_merge_size;
        let (rows, cols) = (grid_h.div_ceil(merge), grid_w.div_ceil(merge));
        match self.projector_type {
            VisionProjector::DeepSeekV41 => rows * (cols + 1) + 2,
            _ => rows * cols,
        }
    }

    /// Validate that the projector is executable by this build and return a
    /// clear error naming the supported projector otherwise.
    pub fn require_supported(&self) -> Result<(), VisionError> {
        match self.projector_type {
            VisionProjector::Other(ref name) => Err(VisionError::UnsupportedProjector(format!(
                "{name} (supported: {SUPPORTED_PROJECTORS})"
            ))),
            _ => Ok(()),
        }
    }

    /// Validate the complete tensor inventory, shapes, quantized types and
    /// mapped byte ranges for a supported tower.
    pub fn validate_tensors(&self, gguf: &GgufFile) -> Result<MmprojTensorLayout, VisionError> {
        self.require_supported()?;
        if gguf.tensors().len() > MAX_MMPROJ_TENSORS {
            return Err(VisionError::Limit {
                what: "mmproj tensor count".into(),
                limit: MAX_MMPROJ_TENSORS as u64,
            });
        }
        let total_bytes = gguf
            .tensors()
            .iter()
            .try_fold(0u64, |acc, t| acc.checked_add(t.byte_len))
            .ok_or(VisionError::Limit {
                what: "mmproj tensor bytes".into(),
                limit: MAX_MMPROJ_BYTES,
            })?;
        if total_bytes > MAX_MMPROJ_BYTES {
            return Err(VisionError::Limit {
                what: "mmproj tensor bytes".into(),
                limit: MAX_MMPROJ_BYTES,
            });
        }
        for info in gguf.tensors() {
            if !info.ty.is_supported() {
                return Err(VisionError::UnsupportedTensorType {
                    name: info.name.clone(),
                    ty: format!("{:?}", info.ty),
                });
            }
            let raw = gguf
                .tensor_bytes_of(info)
                .map_err(|e| VisionError::TensorLayout {
                    name: info.name.clone(),
                    detail: format!("byte range check failed: {e}"),
                })?;
            if raw.len() as u64 != info.byte_len {
                return Err(VisionError::TensorLayout {
                    name: info.name.clone(),
                    detail: format!(
                        "mapped {} bytes but tensor declares {}",
                        raw.len(),
                        info.byte_len
                    ),
                });
            }
        }

        let text = self.projection_dim;
        let (proj_hidden, merged, expected) = self.expected_tensors(gguf)?;

        let mut by_name = std::collections::BTreeMap::new();
        for info in gguf.tensors() {
            if by_name.insert(info.name.as_str(), info).is_some() {
                return Err(VisionError::TensorLayout {
                    name: info.name.clone(),
                    detail: "duplicate tensor name".into(),
                });
            }
        }
        for (name, dims, kind) in &expected {
            let Some(info) = gguf.tensor(name) else {
                return Err(VisionError::MissingTensor(name.clone()));
            };
            if info.dims != *dims {
                return Err(shape_err(info, dims));
            }
            match kind {
                TensorKind::Bias => {
                    if !matches!(info.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
                        return Err(VisionError::UnsupportedTensorType {
                            name: name.clone(),
                            ty: format!("{:?}", info.ty),
                        });
                    }
                }
                TensorKind::Supported => {}
            }
            // Convolution kernels are read as matrices, one row per output.
            let row_len = if info.dims.len() == 4 {
                info.numel / info.ne(3)
            } else {
                info.ne(0)
            };
            if info.ty.block_size() > 1 && row_len % info.ty.block_size() as u64 != 0 {
                return Err(VisionError::TensorLayout {
                    name: name.clone(),
                    detail: format!(
                        "row length {row_len} is not a multiple of block size {} for {}",
                        info.ty.block_size(),
                        info.ty.name()
                    ),
                });
            }
            let expected_bytes = if info.ty.block_size() > 1 {
                let blocks = info.numel / info.ty.block_size() as u64;
                blocks.checked_mul(info.ty.type_size() as u64)
            } else {
                info.numel.checked_mul(info.ty.type_size() as u64)
            }
            .ok_or(VisionError::TensorLayout {
                name: name.clone(),
                detail: "tensor byte size overflow".into(),
            })?;
            if expected_bytes != info.byte_len {
                return Err(VisionError::TensorLayout {
                    name: name.clone(),
                    detail: format!(
                        "declared byte length {} does not match {} * type size",
                        info.byte_len, info.numel
                    ),
                });
            }
            let _ = info;
        }
        for info in gguf.tensors().iter().filter(|t| !is_audio_tensor(&t.name)) {
            if !expected.iter().any(|(name, _, _)| name == &info.name) {
                return Err(VisionError::UnexpectedTensor(info.name.clone()));
            }
        }

        let opt_layout = MmprojTensorLayout {
            projector_hidden_size: proj_hidden,
            text_hidden_size: text,
            merged_hidden_size: merged,
            tensor_count: gguf.tensors().len(),
            tensor_bytes: total_bytes,
        };
        Ok(opt_layout)
    }

    /// Projector hidden size, width of a merged token before the projector, and
    /// the complete tensor inventory of the tower.
    #[allow(clippy::type_complexity)]
    fn expected_tensors(
        &self,
        gguf: &GgufFile,
    ) -> Result<(usize, usize, Vec<(String, Vec<u64>, TensorKind)>), VisionError> {
        let [hidden, inner, text, patch, merge] = [
            self.hidden_size,
            self.intermediate_size,
            self.projection_dim,
            self.patch_size,
            self.spatial_merge_size,
        ]
        .map(|v| v as u64);
        // A projector matrix `[.., proj_hidden]` or `[proj_hidden, ..]` tells
        // the hidden size, which the metadata need not repeat.
        let proj_hidden = |name: &str, dim: usize| -> Result<u64, VisionError> {
            let info = tensor_named(gguf, name)?;
            let size = match self.projector_hidden_size {
                Some(size) => size as u64,
                None => info.dims.get(dim).copied().unwrap_or(0),
            };
            if size == 0 || size > 65_536 {
                return Err(VisionError::TensorLayout {
                    name: name.into(),
                    detail: format!("invalid projector hidden size {size}"),
                });
            }
            Ok(size)
        };
        let mut expected: Vec<(String, Vec<u64>, TensorKind)> = Vec::new();
        let mut add = |name: &str, dims: &[u64]| {
            let kind = if name.ends_with(".bias") {
                TensorKind::Bias
            } else {
                TensorKind::Supported
            };
            expected.push((name.to_string(), dims.to_vec(), kind));
        };
        add("v.patch_embd.weight", &[patch, patch, 3, hidden]);
        // Some Muse files hold the sum of both kernels, which is all an image needs.
        let muse = self.projector_type == VisionProjector::MuseGlimmer;
        let deepseek = self.projector_type == VisionProjector::DeepSeekV41;
        if !(muse || deepseek) || gguf.tensor("v.patch_embd.weight.1").is_some() {
            add("v.patch_embd.weight.1", &[patch, patch, 3, hidden]);
        }
        let mimo = self.projector_type == VisionProjector::MimoVl;
        let glm = self.projector_type == VisionProjector::Glm5V;
        let fused_qkv = !muse && self.projector_type != VisionProjector::MinimaxM3;
        let gated = glm || mimo || deepseek;
        let norm_bias = !gated;
        let queries = (self.num_attention_heads * self.head_dim) as u64;
        let kv = (self.num_kv_heads * self.head_dim) as u64;
        for layer in 0..self.num_hidden_layers {
            let mut block = |name: &str, dims: &[u64]| add(&format!("v.blk.{layer}.{name}"), dims);
            for norm in ["ln1", "ln2"] {
                block(&format!("{norm}.weight"), &[hidden]);
                if norm_bias {
                    block(&format!("{norm}.bias"), &[hidden]);
                }
            }
            let mut linear = |name: &str, cols: u64, rows: u64| {
                block(&format!("{name}.weight"), &[cols, rows]);
                block(&format!("{name}.bias"), &[rows]);
            };
            if fused_qkv {
                linear("attn_qkv", hidden, queries + 2 * kv);
            } else {
                for name in ["attn_q", "attn_k", "attn_v"] {
                    linear(name, hidden, hidden);
                }
            }
            linear("attn_out", queries, hidden);
            if deepseek {
                block("ffn_gate.weight", &[hidden, inner]);
                block("ffn_up.weight", &[hidden, inner]);
                block("ffn_down.weight", &[inner, hidden]);
            } else {
                linear("ffn_up", hidden, inner);
                if gated {
                    linear("ffn_gate", hidden, inner);
                }
                linear("ffn_down", inner, hidden);
            }
            if self.attention[layer] != VisionAttention::Full && mimo {
                block("attn_sinks", &[self.num_attention_heads as u64]);
            }
            if glm {
                block("attn_q_norm.weight", &[self.head_dim as u64]);
                block("attn_k_norm.weight", &[self.head_dim as u64]);
            }
        }
        let unit = merge * merge;
        let (proj_hidden, merged) = match self.projector_type {
            VisionProjector::MinimaxM3 => {
                // hidden -> proj -> text per patch, then merged text rows
                // -> proj -> text.
                let w2 = tensor_named(gguf, "mm.2.weight")?;
                if w2.dims.len() != 2 || w2.dims[1] != text {
                    return Err(shape_err(w2, &[text, text]));
                }
                let proj = proj_hidden("mm.2.weight", 0)?;
                let merged = self.merged_hidden_size()? as u64;
                add("v.pre_ln.weight", &[hidden]);
                add("v.pre_ln.bias", &[hidden]);
                for (name, cols, rows) in [
                    ("mm.1", hidden, proj),
                    ("mm.2", proj, text),
                    ("mm.merger.fc1", merged, proj),
                    ("mm.merger.fc2", proj, text),
                ] {
                    add(&format!("{name}.weight"), &[cols, rows]);
                    add(&format!("{name}.bias"), &[rows]);
                }
                (proj, merged)
            }
            VisionProjector::Qwen3VlMerger => {
                let grid = self.position_grid as u64;
                let merged = hidden * unit;
                let proj = proj_hidden("mm.0.weight", 1)?;
                add("v.patch_embd.bias", &[hidden]);
                add("v.position_embd.weight", &[hidden, grid * grid]);
                add("v.post_ln.weight", &[hidden]);
                add("v.post_ln.bias", &[hidden]);
                for (name, cols, rows) in [("mm.0", merged, proj), ("mm.2", proj, text)] {
                    add(&format!("{name}.weight"), &[cols, rows]);
                    add(&format!("{name}.bias"), &[rows]);
                }
                (proj, merged)
            }
            VisionProjector::Glm5V => {
                let proj = proj_hidden("mm.up.weight", 1)?;
                add("v.patch_embd.bias", &[hidden]);
                add("v.post_ln.weight", &[hidden]);
                add("mm.patch_merger.weight", &[merge, merge, hidden, text]);
                add("mm.patch_merger.bias", &[text]);
                add("mm.model.fc.weight", &[text, text]);
                add("mm.post_norm.weight", &[text]);
                add("mm.post_norm.bias", &[text]);
                add("mm.up.weight", &[text, proj]);
                add("mm.gate.weight", &[text, proj]);
                add("mm.down.weight", &[proj, text]);
                (proj, hidden * unit)
            }
            VisionProjector::MimoVl => {
                let merged = hidden * unit;
                let proj = proj_hidden("mm.0.weight", 1)?;
                add("v.post_ln.weight", &[hidden]);
                add("mm.0.weight", &[merged, proj]);
                add("mm.2.weight", &[proj, text]);
                (proj, merged)
            }
            VisionProjector::MuseGlimmer => {
                let grid = self.position_grid as u64;
                let merged = hidden * unit;
                let proj = proj_hidden("mm.0.weight", 1)?;
                add("v.position_embd.weight", &[hidden, grid * grid]);
                for norm in ["v.pre_ln", "v.post_ln"] {
                    add(&format!("{norm}.weight"), &[hidden]);
                    add(&format!("{norm}.bias"), &[hidden]);
                }
                add("mm.0.weight", &[merged, proj]);
                add("mm.1.weight", &[proj, proj]);
                add("mm.2.weight", &[proj, text]);
                (proj, merged)
            }
            VisionProjector::DeepSeekV41 => {
                let merged = hidden * unit;
                let proj = proj_hidden("mm.0.weight", 1)?;
                add("v.patch_embd.bias", &[hidden]);
                add("v.post_ln.weight", &[hidden]);
                for (name, cols, rows) in [("mm.0", merged, proj), ("mm.2", proj, text)] {
                    add(&format!("{name}.weight"), &[cols, rows]);
                    add(&format!("{name}.bias"), &[rows]);
                }
                for name in ["mm.image_start", "mm.image_end", "mm.image_newline"] {
                    add(name, &[text]);
                }
                // One value per expert and layer, which only the text model knows.
                let router = tensor_named(gguf, "mm.router_bias")?;
                match router.dims[..] {
                    [experts, layers] => add("mm.router_bias", &[experts, layers]),
                    _ => return Err(shape_err(router, &[0, 0])),
                }
                (proj, merged)
            }
            VisionProjector::Other(_) => {
                self.require_supported()?;
                unreachable!("require_supported rejects unknown projectors")
            }
        };
        Ok((proj_hidden as usize, merged as usize, expected))
    }

    /// Convenience: parse metadata and validate tensors in one call.
    pub fn from_gguf(gguf: &GgufFile) -> Result<(Self, MmprojTensorLayout), VisionError> {
        let cfg = Self::parse_metadata(gguf)?;
        let layout = cfg.validate_tensors(gguf)?;
        Ok((cfg, layout))
    }

    /// Open and validate an `mmproj` GGUF from disk, or the vision tower inside
    /// a DeepSeek-V4.1 container.
    pub fn open(path: &Path) -> Result<(GgufFile, Self, MmprojTensorLayout), VisionError> {
        let container = crate::detect_format(path)
            .is_ok_and(|found| found.format == crate::ModelFormat::LegacyV3);
        let gguf = if container {
            crate::legacy_v3_vision::open_deepseek_v41_vision(path)
                .map_err(|e| VisionError::Container(Box::new(e)))?
        } else {
            GgufFile::open(path)?
        };
        let (cfg, layout) = Self::from_gguf(&gguf)?;
        Ok((gguf, cfg, layout))
    }

    pub fn summary(&self, layout: &MmprojTensorLayout, path: &Path) -> VisionSummary {
        VisionSummary {
            mmproj_path: path.display().to_string(),
            projector_type: self.projector_type.as_str().to_string(),
            supported: self.require_supported().is_ok(),
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            head_dim: self.head_dim,
            intermediate_size: self.intermediate_size,
            patch_size: self.patch_size,
            temporal_patch_size: self.temporal_patch_size,
            image_size: self.image_size,
            spatial_merge_size: self.spatial_merge_size,
            text_hidden_size: layout.text_hidden_size,
            projector_hidden_size: layout.projector_hidden_size,
            tensor_count: layout.tensor_count,
            tensor_bytes: layout.tensor_bytes,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum TensorKind {
    Supported,
    Bias,
}

/// Validated tensor geometry/projector dims of an `mmproj`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MmprojTensorLayout {
    pub projector_hidden_size: usize,
    pub text_hidden_size: usize,
    pub merged_hidden_size: usize,
    pub tensor_count: usize,
    pub tensor_bytes: u64,
}

fn tensor_named<'a>(gguf: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, VisionError> {
    gguf.tensor(name)
        .ok_or_else(|| VisionError::MissingTensor(name.to_string()))
}

fn shape_err(info: &TensorInfo, expected: &[u64]) -> VisionError {
    VisionError::TensorShape {
        name: info.name.clone(),
        actual: info
            .dims
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("x"),
        expected: expected
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("x"),
    }
}

/// Decoded RGB8 image (tightly packed `width * height * 3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let idx = (y * self.width + x) * 3;
        [self.data[idx], self.data[idx + 1], self.data[idx + 2]]
    }
}

/// Decode a PNG or JPEG byte buffer into RGB8 with strict dimension caps.
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, VisionError> {
    if bytes.is_empty() {
        return Err(VisionError::Image("empty image data".into()));
    }
    if bytes.len() > MAX_IMAGE_FILE_BYTES {
        return Err(VisionError::Limit {
            what: "encoded image bytes".into(),
            limit: MAX_IMAGE_FILE_BYTES as u64,
        });
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        decode_jpeg(bytes)
    } else {
        Err(VisionError::Image(
            "unrecognized image format (supported: PNG, JPEG)".into(),
        ))
    }
}

/// Decode an image from a `data:image/...;base64,...` URL.
pub fn decode_data_url(url: &str) -> Result<Vec<u8>, VisionError> {
    let rest = url
        .strip_prefix("data:")
        .ok_or_else(|| VisionError::Image("data URL must start with 'data:'".into()))?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| VisionError::Image("data URL is missing ',' payload separator".into()))?;
    let mut parts = meta.split(';');
    let mime = parts.next().unwrap_or("");
    let is_base64 = parts.any(|p| p.eq_ignore_ascii_case("base64"));
    if !matches!(
        mime.to_ascii_lowercase().as_str(),
        "image/png" | "image/jpeg" | "image/jpg"
    ) {
        return Err(VisionError::Image(format!(
            "unsupported image data URL media type '{mime}' (expected image/png or image/jpeg)"
        )));
    }
    if !is_base64 {
        return Err(VisionError::Image(
            "data URL image payload must be base64-encoded".into(),
        ));
    }
    let max_encoded = MAX_IMAGE_FILE_BYTES / 3 * 4 + 4;
    if payload.len() > max_encoded {
        return Err(VisionError::Limit {
            what: "data URL payload bytes".into(),
            limit: MAX_IMAGE_FILE_BYTES as u64,
        });
    }
    let decoded = base64_decode(payload)?;
    if decoded.len() > MAX_IMAGE_FILE_BYTES {
        return Err(VisionError::Limit {
            what: "decoded image bytes".into(),
            limit: MAX_IMAGE_FILE_BYTES as u64,
        });
    }
    Ok(decoded)
}

fn base64_decode(input: &str) -> Result<Vec<u8>, VisionError> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(VisionError::Image(
            "invalid base64 image payload length".into(),
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks_exact(4) {
        let pad = chunk.iter().filter(|&&b| b == b'=').count();
        if pad > 2 {
            return Err(VisionError::Image("invalid base64 padding".into()));
        }
        let mut acc = 0u32;
        for (i, &b) in chunk.iter().enumerate() {
            let v = if b == b'=' {
                if i < 4 - pad {
                    return Err(VisionError::Image("invalid base64 padding".into()));
                }
                0
            } else {
                val(b).ok_or_else(|| VisionError::Image("invalid base64 character".into()))?
            };
            acc = (acc << 6) | v as u32;
        }
        out.push((acc >> 16) as u8);
        if pad < 2 {
            out.push((acc >> 8) as u8);
        }
        if pad < 1 {
            out.push(acc as u8);
        }
    }
    Ok(out)
}

fn check_image_dims(width: u64, height: u64) -> Result<(usize, usize), VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::Image("image has zero width or height".into()));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| VisionError::Image("image dimensions overflow".into()))?;
    if pixels > MAX_IMAGE_PIXELS {
        return Err(VisionError::Limit {
            what: "decoded image pixels".into(),
            limit: MAX_IMAGE_PIXELS,
        });
    }
    Ok((width as usize, height as usize))
}

fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage, VisionError> {
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    use zune_jpeg::JpegDecoder;

    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_use_unsafe(false)
        .set_strict_mode(true);
    let mut decoder = JpegDecoder::new_with_options(std::io::Cursor::new(bytes), options);
    decoder
        .decode_headers()
        .map_err(|e| VisionError::Image(format!("JPEG header error: {e}")))?;
    let info = decoder
        .info()
        .ok_or_else(|| VisionError::Image("JPEG has no image info".into()))?;
    let (width, height) = check_image_dims(info.width as u64, info.height as u64)?;
    let expected = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| VisionError::Image("decoded image size overflow".into()))?;
    let mut data = vec![0u8; expected];
    decoder
        .decode_into(&mut data)
        .map_err(|e| VisionError::Image(format!("JPEG decode error: {e}")))?;
    Ok(RgbImage {
        width,
        height,
        data,
    })
}

fn decode_png(bytes: &[u8]) -> Result<RgbImage, VisionError> {
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut color_type = 0u8;
    let mut palette: Option<Vec<[u8; 3]>> = None;
    let mut trns: Option<Vec<u8>> = None;
    let mut idat = Vec::new();
    let mut seen_ihdr = false;
    let mut seen_iend = false;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| VisionError::Image("PNG chunk length overflow".into()))?;
        if data_end + 4 > bytes.len() {
            return Err(VisionError::Image("truncated PNG chunk".into()));
        }
        let data = &bytes[data_start..data_end];
        match kind {
            b"IHDR" => {
                if seen_ihdr || len != 13 {
                    return Err(VisionError::Image("malformed PNG IHDR".into()));
                }
                width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
                height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
                let _ = check_image_dims(width as u64, height as u64)?;
                let bit_depth = data[8];
                color_type = data[9];
                let compression = data[10];
                let filter = data[11];
                let interlace = data[12];
                if compression != 0 || filter != 0 {
                    return Err(VisionError::Image(
                        "PNG compression/filter method must be 0".into(),
                    ));
                }
                if bit_depth != 8 {
                    return Err(VisionError::Image(format!(
                        "PNG bit depth {bit_depth} is not supported (8-bit only)"
                    )));
                }
                if !matches!(color_type, 0 | 2 | 3 | 4 | 6) {
                    return Err(VisionError::Image(format!(
                        "PNG color type {color_type} is not supported"
                    )));
                }
                if interlace != 0 {
                    return Err(VisionError::Image(
                        "interlaced (Adam7) PNG is not supported".into(),
                    ));
                }
                seen_ihdr = true;
            }
            b"PLTE" => {
                if len % 3 != 0 || len == 0 || len > 768 {
                    return Err(VisionError::Image("malformed PNG palette".into()));
                }
                let mut p = Vec::with_capacity(len / 3);
                for c in data.chunks_exact(3) {
                    p.push([c[0], c[1], c[2]]);
                }
                palette = Some(p);
            }
            b"tRNS" => trns = Some(data.to_vec()),
            b"IDAT" => {
                if !seen_ihdr {
                    return Err(VisionError::Image("PNG IDAT before IHDR".into()));
                }
                idat.extend_from_slice(data);
            }
            b"IEND" => {
                seen_iend = true;
                break;
            }
            _ => {
                if kind[0].is_ascii_uppercase() {
                    return Err(VisionError::Image(format!(
                        "unsupported critical PNG chunk {:?}",
                        String::from_utf8_lossy(kind)
                    )));
                }
            }
        }
        pos = data_end + 4;
    }
    if !seen_ihdr || !seen_iend {
        return Err(VisionError::Image("PNG is missing IHDR or IEND".into()));
    }
    let channels = match color_type {
        0 => 1usize,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => unreachable!(),
    };
    let row_bytes = width
        .checked_mul(channels)
        .ok_or_else(|| VisionError::Image("PNG row size overflow".into()))?;
    let expected = height
        .checked_mul(row_bytes + 1)
        .ok_or_else(|| VisionError::Image("PNG raw size overflow".into()))?;
    let mut raw = vec![0u8; expected];
    let mut decoder = flate2::read::ZlibDecoder::new(idat.as_slice());
    let mut read = 0usize;
    while read < expected {
        let n = decoder
            .read(&mut raw[read..])
            .map_err(|e| VisionError::Image(format!("PNG zlib error: {e}")))?;
        if n == 0 {
            break;
        }
        read += n;
    }
    if read != expected {
        return Err(VisionError::Image(format!(
            "PNG decompressed {read} bytes, expected {expected}"
        )));
    }
    let mut extra = [0u8; 1];
    if decoder
        .read(&mut extra)
        .map_err(|e| VisionError::Image(format!("PNG zlib error: {e}")))?
        != 0
    {
        return Err(VisionError::Image(
            "PNG has trailing decompressed data".into(),
        ));
    }
    // Unfilter rows in place.
    let mut out = vec![0u8; height * row_bytes];
    let bpp = channels;
    for y in 0..height {
        let filter = raw[y * (row_bytes + 1)];
        let src = &raw[y * (row_bytes + 1) + 1..(y + 1) * (row_bytes + 1)];
        let prev_start = y.saturating_sub(1) * row_bytes;
        for x in 0..row_bytes {
            let a = if x >= bpp {
                out[y * row_bytes + x - bpp]
            } else {
                0
            };
            let b = if y > 0 { out[prev_start + x] } else { 0 };
            let c = if y > 0 && x >= bpp {
                out[prev_start + x - bpp]
            } else {
                0
            };
            let v = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((a as u16 + b as u16) / 2) as u8),
                4 => {
                    let p = a as i16 + b as i16 - c as i16;
                    let pa = (p - a as i16).abs();
                    let pb = (p - b as i16).abs();
                    let pc = (p - c as i16).abs();
                    let pred = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    src[x].wrapping_add(pred)
                }
                other => {
                    return Err(VisionError::Image(format!(
                        "invalid PNG filter type {other}"
                    )))
                }
            };
            out[y * row_bytes + x] = v;
        }
    }
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        let row = &out[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..width {
            match color_type {
                0 => {
                    let g = row[x];
                    rgb.extend_from_slice(&[g, g, g]);
                }
                2 => {
                    let i = x * 3;
                    rgb.extend_from_slice(&[row[i], row[i + 1], row[i + 2]]);
                }
                3 => {
                    let pal = palette
                        .as_ref()
                        .ok_or_else(|| VisionError::Image("indexed PNG is missing PLTE".into()))?;
                    let idx = row[x] as usize;
                    let color = pal.get(idx).copied().ok_or_else(|| {
                        VisionError::Image("PNG palette index out of range".into())
                    })?;
                    rgb.extend_from_slice(&color);
                }
                4 => {
                    let i = x * 2;
                    let g = row[i];
                    let a = row[i + 1];
                    rgb.extend_from_slice(&[g, g, g]);
                    let _ = a;
                }
                6 => {
                    let i = x * 4;
                    rgb.extend_from_slice(&[row[i], row[i + 1], row[i + 2]]);
                }
                _ => unreachable!(),
            }
        }
    }
    let _ = trns;
    Ok(RgbImage {
        width,
        height,
        data: rgb,
    })
}

/// Fractional bits of the resize weights.
const RESIZE_WEIGHT_BITS: u32 = 22;

/// Weight of an input pixel by its distance, and the distance where it ends.
#[derive(Clone, Copy)]
struct ResizeKernel {
    weight: fn(f64) -> f64,
    radius: f64,
}

const BICUBIC: ResizeKernel = ResizeKernel {
    weight: cubic_weight,
    radius: 2.0,
};

const LANCZOS: ResizeKernel = ResizeKernel {
    weight: lanczos_weight,
    radius: 3.0,
};

/// Bicubic (a = -0.5) [`resize`].
pub fn resize_bicubic(src: &RgbImage, new_width: usize, new_height: usize) -> RgbImage {
    resize(src, new_width, new_height, BICUBIC)
}

/// Resize to the same bytes as Pillow, which the reference image processors use:
/// the kernel is widened when downscaling, and each of the two passes has 8-bit
/// results.
fn resize(src: &RgbImage, new_width: usize, new_height: usize, kernel: ResizeKernel) -> RgbImage {
    if src.width == 0 || src.height == 0 || new_width == 0 || new_height == 0 {
        return RgbImage {
            width: 0,
            height: 0,
            data: Vec::new(),
        };
    }
    let mut image = src.clone();
    if new_width != src.width {
        let windows = resize_windows(src.width, new_width, kernel);
        let mut data = Vec::with_capacity(new_width * src.height * 3);
        for row in src.data.chunks_exact(src.width * 3) {
            for (start, weights) in &windows {
                data.extend(weighted_pixel(&row[start * 3..], 3, weights));
            }
        }
        image.width = new_width;
        image.data = data;
    }
    if new_height != src.height {
        let stride = new_width * 3;
        let mut data = Vec::with_capacity(stride * new_height);
        for (start, weights) in resize_windows(src.height, new_height, kernel) {
            let rows = &image.data[start * stride..];
            for x in 0..new_width {
                data.extend(weighted_pixel(&rows[x * 3..], stride, &weights));
            }
        }
        image.height = new_height;
        image.data = data;
    }
    image
}

/// Weighted sum of RGB pixels that are `stride` bytes apart.
fn weighted_pixel(pixels: &[u8], stride: usize, weights: &[i32]) -> [u8; 3] {
    let mut sum = [1i32 << (RESIZE_WEIGHT_BITS - 1); 3];
    for (pixel, weight) in pixels.chunks(stride).zip(weights) {
        for (sum, &value) in sum.iter_mut().zip(pixel) {
            *sum += i32::from(value) * weight;
        }
    }
    sum.map(|v| (v >> RESIZE_WEIGHT_BITS).clamp(0, 255) as u8)
}

/// First input pixel and weights of the input pixels for every output pixel.
fn resize_windows(in_len: usize, out_len: usize, kernel: ResizeKernel) -> Vec<(usize, Vec<i32>)> {
    let scale = in_len as f64 / out_len as f64;
    // When downscaling, one output pixel covers several input pixels.
    let filter_scale = scale.max(1.0);
    let support = kernel.radius * filter_scale;
    (0..out_len)
        .map(|at| {
            let center = (at as f64 + 0.5) * scale;
            let start = (center - support + 0.5).max(0.0) as usize;
            let end = ((center + support + 0.5) as usize).min(in_len);
            let weights: Vec<f64> = (start..end)
                .map(|from| (kernel.weight)((from as f64 - center + 0.5) / filter_scale))
                .collect();
            let sum: f64 = weights.iter().sum();
            let fixed = |w: f64| (w / sum * f64::from(1u32 << RESIZE_WEIGHT_BITS)).round() as i32;
            (start, weights.into_iter().map(fixed).collect())
        })
        .collect()
}

fn cubic_weight(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn lanczos_weight(x: f64) -> f64 {
    let sinc = |x: f64| match x * std::f64::consts::PI {
        0.0 => 1.0,
        x => x.sin() / x,
    };
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// Size `(height, width)` of a Muse image: of the grids next to the exact size,
/// within the pixel limit, the one closest to the shape of the image.
fn muse_size(height: usize, width: usize, factor: usize, max_pixels: u64) -> (usize, usize) {
    let max_tokens = (max_pixels / (factor * factor) as u64).max(1) as usize;
    let side = |v: usize| v as f64 / factor as f64;
    let (mut rows, mut cols) = (side(height), side(width));
    if rows * cols > max_tokens as f64 {
        let ratio = cols / rows;
        rows = (max_tokens as f64 / ratio).sqrt();
        cols = rows * ratio;
    }
    let shape = height as f64 / width as f64;
    let mut best: Option<(f64, usize, usize)> = None;
    for r in [rows.floor() as usize, rows.ceil() as usize] {
        for c in [cols.floor() as usize, cols.ceil() as usize] {
            if r == 0 || c == 0 || r * c > max_tokens {
                continue;
            }
            let off = (r as f64 / c as f64 - shape).abs();
            if best.is_none_or(|(b, br, bc)| off < b || (off == b && r * c > br * bc)) {
                best = Some((off, r, c));
            }
        }
    }
    let nearest = |v: f64| (v.round() as usize).clamp(1, max_tokens);
    let (rows, cols) = best.map_or((nearest(rows), nearest(cols)), |(_, r, c)| (r, c));
    (rows * factor, cols * factor)
}

/// `smart_resize` of MiniMax, Qwen and MiMo: round each axis to a multiple of `factor`, then
/// keep the pixel count within `[min_pixels, max_pixels]` preserving aspect.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(usize, usize), VisionError> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(VisionError::Image(
            "smart_resize requires positive dimensions and factor".into(),
        ));
    }
    let (h, w) = (height as f64, width as f64);
    if h.max(w) / h.min(w) > 200.0 {
        return Err(VisionError::Image("image aspect ratio exceeds 200".into()));
    }
    let round_factor = |v: f64| -> f64 { (v / factor as f64).round_ties_even() * factor as f64 };
    let mut h_bar = round_factor(h);
    let mut w_bar = round_factor(w);
    let max_px = max_pixels as f64;
    let min_px = min_pixels as f64;
    if h_bar * w_bar > max_px {
        let beta = (h * w / max_px).sqrt();
        h_bar = ((h / beta) / factor as f64).floor().max(1.0) * factor as f64;
        w_bar = ((w / beta) / factor as f64).floor().max(1.0) * factor as f64;
    } else if h_bar * w_bar < min_px {
        let beta = (min_px / (h * w)).sqrt();
        h_bar = ((h * beta) / factor as f64).ceil() * factor as f64;
        w_bar = ((w * beta) / factor as f64).ceil() * factor as f64;
    }
    if h_bar < factor as f64 || w_bar < factor as f64 {
        return Err(VisionError::Image(
            "smart_resize produced a zero-size grid".into(),
        ));
    }
    let (rh, rw) = (h_bar as usize, w_bar as usize);
    Ok((rh, rw))
}

/// Canvas `(height, width)` of a GLM-5 image: sides rounded up to `factor`, and
/// the largest such canvas within the pixel limits.
fn glm_canvas(height: u64, width: u64, factor: u64, min: u64, max: u64) -> (u64, u64) {
    let align = |v: u64| v.max(1).div_ceil(factor) * factor;
    let mut canvas = (align(height), align(width));
    if canvas.0 * canvas.1 < min {
        let scale = (min as f64 / (height * width) as f64).sqrt();
        let grow = |v: u64| align((v as f64 * scale).ceil() as u64);
        canvas = (grow(height), grow(width));
    }
    if canvas.0 * canvas.1 > max {
        // Largest content height whose aligned canvas fits.
        let fit = |h: u64| (align(h), align(width * h / height));
        let (mut low, mut high) = (0, height);
        while low < high {
            let middle = (low + high).div_ceil(2);
            let (h, w) = fit(middle);
            if h * w <= max {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        canvas = fit(low);
    }
    canvas
}

/// GLM-5 keeps the size of an image that fits. It sits at the top left of a
/// black canvas.
fn glm_resize(image: &RgbImage, factor: usize, min: u64, max: u64) -> RgbImage {
    let (height, width) = (image.height as u64, image.width as u64);
    let (canvas_h, canvas_w) = glm_canvas(height, width, factor as u64, min, max);
    let mut scale = (canvas_h as f64 / height as f64).min(canvas_w as f64 / width as f64);
    if height * width >= min {
        scale = scale.min(1.0);
    }
    let side = |v: u64, canvas: u64| ((v as f64 * scale).floor() as u64).clamp(1, canvas) as usize;
    let content = resize_bicubic(image, side(width, canvas_w), side(height, canvas_h));
    let (canvas_h, canvas_w) = (canvas_h as usize, canvas_w as usize);
    let mut data = vec![0u8; canvas_h * canvas_w * 3];
    for (row, pixels) in data
        .chunks_exact_mut(canvas_w * 3)
        .zip(content.data.chunks_exact(content.width * 3))
    {
        row[..pixels.len()].copy_from_slice(pixels);
    }
    RgbImage {
        width: canvas_w,
        height: canvas_h,
        data,
    }
}

/// Size `(height, width)` of a DeepSeek image with at most `max_tokens` tokens:
/// the sides rounded up to patches, or the largest that fits in the same shape.
fn deepseek_size(
    height: usize,
    width: usize,
    cfg: &MmprojConfig,
    max_tokens: usize,
) -> (usize, usize) {
    let (patch, cell) = (cfg.patch_size, cfg.patch_size * cfg.spatial_merge_size);
    let (mut height, mut width) = (height, width);
    let (pixels, min_pixels) = ((height * width) as f64, cfg.image_min_pixels as f64);
    if pixels < min_pixels {
        let scale = (min_pixels / pixels).sqrt();
        height = (height as f64 * scale) as usize;
        width = (width as f64 * scale) as usize;
    }
    let (rows, cols) = (height.div_ceil(patch), width.div_ceil(patch));
    if cfg.image_tokens(rows, cols) <= max_tokens {
        return (rows * patch, cols * patch);
    }
    let shape = height as f64 / width as f64;
    let cols = ((max_tokens - 2) as f64 / shape + 0.25).sqrt() - 0.5;
    let rows = cols * shape;
    if cols < 1.0 {
        return ((max_tokens - 2) / 2 * cell, cell);
    }
    if rows < 1.0 {
        return (cell, (max_tokens - 3) * cell);
    }
    let fit = |cells: f64, side: usize| cells.floor() * cell as f64 / side as f64;
    let scale = fit(cols, width).min(fit(rows, height));
    let side = |v: usize| (v as f64 * scale / patch as f64).floor() as usize * patch;
    (side(height), side(width))
}

/// Resize without changing the shape, in the middle of a gray canvas.
fn resize_with_border(image: &RgbImage, height: usize, width: usize) -> RgbImage {
    let (source_h, source_w) = (image.height as f64, image.width as f64);
    let shape = source_w / source_h;
    let canvas_shape = width as f64 / height as f64;
    let side = |v: f64| (v.round_ties_even() as usize).max(1);
    let (mut content_h, mut content_w) = (height, width);
    if shape > canvas_shape {
        content_h = side(source_h / source_w * width as f64);
    } else if shape < canvas_shape {
        content_w = side(source_w / source_h * height as f64);
    }
    let content = resize_bicubic(image, content_w, content_h);
    let middle = |free: usize| (free as f64 * 0.5).round_ties_even() as usize;
    let (top, left) = (middle(height - content_h), middle(width - content_w));
    let mut data = vec![127u8; height * width * 3];
    for (row, pixels) in data
        .chunks_exact_mut(width * 3)
        .skip(top)
        .zip(content.data.chunks_exact(content_w * 3))
    {
        row[left * 3..][..pixels.len()].copy_from_slice(pixels);
    }
    RgbImage {
        width,
        height,
        data,
    }
}

/// Preprocessed image ready for the vision tower.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub source_width: usize,
    pub source_height: usize,
    pub resized_width: usize,
    pub resized_height: usize,
    /// Patch grid `(t, h, w)`; images use `t = 1`.
    pub grid_thw: (usize, usize, usize),
    /// Normalized patches in squares of [`MmprojConfig::patch_block`], each
    /// `patch_dim()` wide.
    pub pixels: Vec<f32>,
    /// Number of prompt tokens this image produces.
    pub merged_tokens: usize,
}

/// Preprocess a decoded RGB image: resize as the model expects, rescale,
/// normalize and patchify (`[C,T,ps,ps]` per patch).
pub fn preprocess_image(
    image: &RgbImage,
    cfg: &MmprojConfig,
) -> Result<PreparedImage, VisionError> {
    if image.width == 0 || image.height == 0 || image.width * image.height * 3 != image.data.len() {
        return Err(VisionError::Image("invalid RGB image buffer".into()));
    }
    let factor = cfg
        .patch_size
        .checked_mul(cfg.spatial_merge_size)
        .ok_or(VisionError::Image("resize factor overflow".into()))?;
    let patch_pixels = (cfg.patch_size * cfg.patch_size) as u64;
    let max_pixels = cfg
        .image_max_pixels
        .min(cfg.pixel_limit)
        .min(MAX_VISION_PATCHES as u64 * patch_pixels);
    let deepseek = cfg.projector_type == VisionProjector::DeepSeekV41;
    if cfg.image_min_pixels > max_pixels && !deepseek {
        return Err(VisionError::Limit {
            what: "vision image pixels".into(),
            limit: max_pixels,
        });
    }
    let resized = match cfg.projector_type {
        VisionProjector::Glm5V => glm_resize(image, factor, cfg.image_min_pixels, max_pixels),
        VisionProjector::MuseGlimmer => {
            let (height, width) = muse_size(image.height, image.width, factor, max_pixels);
            resize(image, width, height, LANCZOS)
        }
        VisionProjector::DeepSeekV41 => {
            // Fewer than 4 tokens do not fit an image.
            let max_tokens = (max_pixels / (factor * factor) as u64).max(4) as usize;
            let (height, width) = deepseek_size(image.height, image.width, cfg, max_tokens);
            resize_with_border(image, height, width)
        }
        _ => {
            let (height, width) = smart_resize(
                image.height,
                image.width,
                factor,
                cfg.image_min_pixels,
                max_pixels,
            )?;
            resize_bicubic(image, width, height)
        }
    };
    let (resized_height, resized_width) = (resized.height, resized.width);
    let grid_h = resized_height / cfg.patch_size;
    let grid_w = resized_width / cfg.patch_size;
    let patch_count = grid_h
        .checked_mul(grid_w)
        .ok_or(VisionError::Image("patch count overflow".into()))?;
    if patch_count > MAX_VISION_PATCHES {
        return Err(VisionError::Limit {
            what: "vision patches".into(),
            limit: MAX_VISION_PATCHES as u64,
        });
    }
    let merge = cfg.patch_block();
    if grid_h % merge != 0 || grid_w % merge != 0 {
        return Err(VisionError::Image(
            "resized grid is not divisible by spatial merge size".into(),
        ));
    }
    let patch_dim = cfg.patch_dim()?;
    let total = patch_count
        .checked_mul(patch_dim)
        .ok_or(VisionError::Image("pixel buffer size overflow".into()))?;
    let mut pixels = vec![0f32; total];
    let mut out_patch = 0usize;
    let ps = cfg.patch_size;
    for bh in 0..grid_h / merge {
        for bw in 0..grid_w / merge {
            for ih in 0..merge {
                for iw in 0..merge {
                    let gy = bh * merge + ih;
                    let gx = bw * merge + iw;
                    let base = out_patch * patch_dim;
                    let mut idx = 0usize;
                    for c in 0..3usize {
                        let mean = cfg.image_mean[c];
                        let std = cfg.image_std[c];
                        for _t in 0..cfg.temporal_patch_size {
                            for py in 0..ps {
                                for px in 0..ps {
                                    let p = resized.pixel(gx * ps + px, gy * ps + py);
                                    let v = (p[c] as f32 / 255.0 - mean) / std;
                                    pixels[base + idx] = v;
                                    idx += 1;
                                }
                            }
                        }
                    }
                    out_patch += 1;
                }
            }
        }
    }
    Ok(PreparedImage {
        source_width: image.width,
        source_height: image.height,
        resized_width,
        resized_height,
        grid_thw: (1, grid_h, grid_w),
        pixels,
        merged_tokens: cfg.image_tokens(grid_h, grid_w),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
        assert_eq!(rgb.len(), (width * height * 3) as usize);
        let mut raw = Vec::new();
        for y in 0..height as usize {
            raw.push(0u8);
            raw.extend_from_slice(&rgb[y * width as usize * 3..(y + 1) * width as usize * 3]);
        }
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        std::io::Write::write_all(&mut z, &raw).unwrap();
        let idat = z.finish().unwrap();
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut chunk = |kind: &[u8; 4], data: &[u8]| {
            png.extend_from_slice(&(data.len() as u32).to_be_bytes());
            png.extend_from_slice(kind);
            png.extend_from_slice(data);
            png.extend_from_slice(&[0u8; 4]);
        };
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        chunk(b"IHDR", &ihdr);
        chunk(b"IDAT", &idat);
        chunk(b"IEND", &[]);
        png
    }

    #[test]
    fn png_decode_rgb_and_data_url() {
        let png = tiny_png(2, 1, &[10, 20, 30, 40, 50, 60]);
        let img = decode_image(&png).unwrap();
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.pixel(0, 0), [10, 20, 30]);
        assert_eq!(img.pixel(1, 0), [40, 50, 60]);
        // Round-trip through a data URL.
        let mut b64 = String::new();
        const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for chunk in png.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            b64.push(T[(b[0] >> 2) as usize] as char);
            b64.push(T[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
            if chunk.len() > 1 {
                b64.push(T[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char);
            } else {
                b64.push('=');
            }
            if chunk.len() > 2 {
                b64.push(T[(b[2] & 63) as usize] as char);
            } else {
                b64.push('=');
            }
        }
        let decoded = decode_data_url(&format!("data:image/png;base64,{b64}")).unwrap();
        assert_eq!(decoded, png);
        assert!(decode_data_url("data:text/plain;base64,AAAA").is_err());
        assert!(decode_image(b"not an image").is_err());
        // Malformed JPEG (SOI + EOI only) is rejected without panicking.
        assert!(decode_image(&[0xFF, 0xD8, 0xFF, 0xD9]).is_err());
    }

    #[test]
    fn png_rejects_oversize_and_unknown() {
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&100000u32.to_be_bytes());
        ihdr.extend_from_slice(&100000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&(ihdr.len() as u32).to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&ihdr);
        png.extend_from_slice(&[0; 4]);
        let err = decode_image(&png).unwrap_err();
        assert!(matches!(err, VisionError::Limit { .. }), "{err}");
        assert!(decode_image(&vec![0u8; MAX_IMAGE_FILE_BYTES + 1]).is_err());
    }

    #[test]
    fn smart_resize_matches_reference_formula() {
        // 56x56 is already 2x2 merge blocks at 28-pixel factor.
        assert_eq!(smart_resize(56, 56, 28, 3136, 200_704).unwrap(), (56, 56));
        // 112x56 -> 4x2 merge blocks.
        assert_eq!(smart_resize(112, 56, 28, 3136, 200_704).unwrap(), (112, 56));
        // Very wide input scales under the pixel cap preserving aspect.
        let (h, w) = smart_resize(28, 2800, 28, 3136, 200_704).unwrap();
        assert!(h * w <= 200_704);
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!(smart_resize(10, 5000, 28, 3136, 200_704).is_err());
    }

    fn minimax_cfg() -> MmprojConfig {
        MmprojConfig {
            name: "tiny".into(),
            projector_type: VisionProjector::MinimaxM3,
            image_size: 14,
            patch_size: 14,
            temporal_patch_size: 2,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_kv_heads: 2,
            head_dim: 4,
            attention: vec![VisionAttention::Full],
            projection_dim: 8,
            spatial_merge_size: 2,
            position_grid: 1,
            layer_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            image_min_pixels: 4 * 14 * 14,
            image_max_pixels: 28 * 28 * 4,
            projector_hidden_size: None,
            pixel_limit: DEFAULT_VISION_PIXELS,
            swiglu_clamp: None,
        }
    }

    #[test]
    fn preprocess_patchify_order_and_normalization() {
        let cfg = minimax_cfg();
        // 28x28 RGB image: grid 2x2, one merged token.
        let mut data = Vec::new();
        for y in 0..28u32 {
            for x in 0..28u32 {
                data.extend_from_slice(&[x as u8, y as u8, 128u8]);
            }
        }
        let img = RgbImage {
            width: 28,
            height: 28,
            data,
        };
        let prep = preprocess_image(&img, &cfg).unwrap();
        assert_eq!(prep.grid_thw, (1, 2, 2));
        assert_eq!(prep.merged_tokens, 1);
        let patch_dim = 3 * 2 * 14 * 14;
        assert_eq!(prep.pixels.len(), 4 * patch_dim);
        // Token order is merge-block order: (r0,c0),(r0,c1),(r1,c0),(r1,c1).
        for (tok, (gy, gx)) in [(0, (0, 0)), (1, (0, 1)), (2, (1, 0)), (3, (1, 1))] {
            let base = tok * patch_dim;
            // First channel c=0, t=0, inside patch at (0,0) is pixel (gx*14, gy*14).
            let px = gx * 14;
            let py = gy * 14;
            let expected = (px as f32 / 255.0 - 0.5) / 0.5;
            assert!((prep.pixels[base] - expected).abs() < 1e-6);
            // Temporal slice t=1 duplicates the same spatial patch.
            let t1_off = base + 14 * 14;
            assert_eq!(prep.pixels[base], prep.pixels[t1_off]);
            // Channel c=1 starts at patch_size^2 * temporal_patch_size.
            let c1_off = base + 2 * 14 * 14;
            let expected_y = (py as f32 / 255.0 - 0.5) / 0.5;
            assert!((prep.pixels[c1_off] - expected_y).abs() < 1e-6);
        }
    }

    #[test]
    fn resize_identity_and_shapes() {
        let img = RgbImage {
            width: 2,
            height: 2,
            data: vec![0, 0, 0, 255, 255, 255, 10, 20, 30, 40, 50, 60],
        };
        let same = resize_bicubic(&img, 2, 2);
        assert_eq!(same, img);
        let up = resize_bicubic(&img, 4, 4);
        assert_eq!((up.width, up.height, up.data.len()), (4, 4, 48));
        let down = resize_bicubic(&img, 1, 1);
        assert_eq!(down.data.len(), 3);
    }

    /// The expected bytes come from a separate implementation of the same
    /// fixed-point arithmetic.
    #[test]
    fn lanczos_resize_matches_reference_bytes() {
        let at = |x: usize, y: usize, c: usize| ((x * 37 + y * 91 + c * 53) % 256) as u8;
        let data = (0..7 * 9 * 3)
            .map(|i| at(i / 3 % 9, i / 27, i % 3))
            .collect();
        let img = RgbImage {
            width: 9,
            height: 7,
            data,
        };
        let expected = [
            65, 112, 160, 127, 175, 125, 163, 153, 152, 109, 98, 109, 76, 116, 171, 131, 122, 107,
            87, 115, 131, 125, 153, 122, 135, 156, 167, 140, 120, 117, 114, 154, 169, 142, 128,
            126, 87, 116, 117, 127, 150, 123, 127, 143, 176, 134, 128, 115, 91, 124, 175, 141, 151,
            151, 105, 125, 95, 133, 133, 119,
        ];
        assert_eq!(resize(&img, 5, 4, LANCZOS).data, expected);
    }

    #[test]
    fn muse_grid_keeps_the_shape_within_the_limit() {
        let most = 4096 * 28 * 28;
        assert_eq!(muse_size(563, 900, 28, most), (560, 896));
        assert_eq!(muse_size(563, 900, 28, 256 * 28 * 28), (336, 560));
        assert_eq!(muse_size(4000, 4000, 28, most), (1792, 1792));
        assert_eq!(muse_size(30, 5000, 28, most), (28, 4984));
        assert_eq!(muse_size(10, 10, 28, most), (28, 28));
    }

    /// Downscaling averages all input pixels, so a fine pattern turns gray.
    #[test]
    fn downscaling_does_not_alias() {
        let data = (0..64 * 64)
            .flat_map(|i| [if (i / 64 + i % 64) % 2 == 0 { 255u8 } else { 0 }; 3])
            .collect();
        let img = RgbImage {
            width: 64,
            height: 64,
            data,
        };
        let down = resize_bicubic(&img, 16, 16);
        let off = down.data.iter().map(|&v| v.abs_diff(128)).max().unwrap();
        assert!(off <= 12, "off by {off}");
    }

    #[test]
    fn glm_canvas_stays_within_the_limits() {
        // Fits: only the sides are rounded up.
        assert_eq!(glm_canvas(300, 500, 28, 12_544, 6_272_000), (308, 504));
        // Too small: scaled up to the minimum.
        assert_eq!(glm_canvas(10, 10, 28, 12_544, 6_272_000), (112, 112));
        // Too large: the largest canvas of that shape that fits.
        let (h, w) = glm_canvas(3000, 4000, 28, 12_544, 200_704);
        assert!(h * w <= 200_704 && h * w > 150_000 && h < w);
    }

    #[test]
    fn glm_images_keep_their_size_at_the_top_left() {
        let mut cfg = minimax_cfg();
        cfg.projector_type = VisionProjector::Glm5V;
        cfg.image_min_pixels = 28 * 28;
        let img = RgbImage {
            width: 30,
            height: 20,
            data: vec![255; 30 * 20 * 3],
        };
        let prep = preprocess_image(&img, &cfg).unwrap();
        assert_eq!((prep.resized_height, prep.resized_width), (28, 56));
        assert_eq!(prep.grid_thw, (1, 2, 4));
        // White content ends after 30 columns and 20 rows; the rest is black.
        let first_patch = &prep.pixels[..14 * 14];
        assert!(first_patch.iter().all(|&v| v == 1.0));
        let last_patch = &prep.pixels[prep.pixels.len() - 14 * 14..];
        assert!(last_patch.iter().all(|&v| v == -1.0));
    }

    fn deepseek_cfg() -> MmprojConfig {
        MmprojConfig {
            projector_type: VisionProjector::DeepSeekV41,
            temporal_patch_size: 1,
            spatial_merge_size: 3,
            image_min_pixels: 544 * 544,
            image_max_pixels: 1024 * 42 * 42,
            pixel_limit: DEFAULT_DEEPSEEK_VISION_PIXELS,
            ..minimax_cfg()
        }
    }

    /// The expected sizes come from the image processor of the model.
    #[test]
    fn deepseek_sizes_match_the_reference() {
        let cfg = deepseek_cfg();
        for (height, width, max_tokens, expected) in [
            (720, 1280, 1024, (728, 1288, 578)),
            (720, 1280, 341, (546, 966, 314)),
            (50, 100, 1024, (392, 770, 202)),
            (544, 544, 1024, (546, 546, 184)),
            (3000, 4000, 1024, (1134, 1512, 1001)),
            (1777, 333, 341, (1568, 294, 306)),
            (9000, 20, 341, (7098, 42, 340)),
            (20, 9000, 341, (28, 11550, 278)),
            (3000, 3000, 8, (84, 84, 8)),
            (1, 1, 1024, (546, 546, 184)),
        ] {
            let (h, w) = deepseek_size(height, width, &cfg, max_tokens);
            let tokens = cfg.image_tokens(h / 14, w / 14);
            assert_eq!((h, w, tokens), expected, "{height}x{width}, {max_tokens}");
        }
    }

    /// The expected bytes come from Pillow's `ImageOps.pad`.
    #[test]
    fn a_border_keeps_the_shape_like_the_reference() {
        let data = (0..4usize)
            .flat_map(|y| (0..7usize).map(move |x| (x, y)))
            .flat_map(|(x, y)| [x * 37 + y * 11, x * x * 9 + y * 50, 200 - x * 20 + y * 13])
            .map(|v| (v % 256) as u8)
            .collect();
        let image = RgbImage {
            width: 7,
            height: 4,
            data,
        };
        let expected = [
            127, 127, 127, 127, 127, 127, 0, 0, 200, 22, 2, 187, 53, 17, 170, 82, 42, 155, 111, 79,
            139, 140, 125, 123, 169, 209, 108, 200, 186, 91, 224, 58, 78, 127, 127, 127, 127, 127,
            127, 127, 127, 127, 6, 32, 209, 29, 36, 196, 60, 51, 179, 89, 76, 164, 118, 113, 148,
            147, 173, 132, 176, 119, 117, 207, 74, 100, 231, 102, 87, 127, 127, 127, 127, 127, 127,
            127, 127, 127, 14, 75, 221, 39, 79, 208, 70, 94, 191, 99, 119, 176, 128, 156, 160, 157,
            236, 144, 186, 114, 129, 217, 50, 112, 241, 149, 99, 127, 127, 127, 127, 127, 127, 127,
            127, 127, 24, 118, 232, 48, 122, 219, 79, 137, 202, 108, 163, 187, 137, 199, 171, 166,
            199, 155, 195, 124, 140, 226, 111, 123, 249, 191, 110, 127, 127, 127, 127, 127, 127,
            127, 127, 127, 31, 152, 241, 55, 156, 228, 86, 171, 211, 115, 201, 196, 144, 233, 180,
            173, 59, 164, 202, 64, 149, 233, 160, 132, 255, 225, 119, 127, 127, 127,
        ];
        let padded = resize_with_border(&image, 5, 12);
        assert_eq!((padded.width, padded.height), (12, 5));
        assert_eq!(padded.data, expected);
        let tall = resize_with_border(&image, 9, 9);
        let gray = |row: usize| tall.data[row * 27..][..27].iter().all(|&v| v == 127);
        let rows: Vec<bool> = (0..9).map(gray).collect();
        assert_eq!(
            rows,
            [true, true, false, false, false, false, false, true, true]
        );
    }

    #[test]
    fn deepseek_patches_go_row_by_row() {
        let cfg = deepseek_cfg();
        let image = RgbImage {
            width: 560,
            height: 546,
            data: (0..560 * 546)
                .flat_map(|i| [(i % 560 / 14) as u8, (i / 560 / 14) as u8, 0])
                .collect(),
        };
        let prepared = preprocess_image(&image, &cfg).unwrap();
        assert_eq!(prepared.grid_thw, (1, 39, 40));
        // 13 rows of 14 tokens, the last of which covers one column of patches.
        assert_eq!(prepared.merged_tokens, 13 * 15 + 2);
        let patch_dim = 3 * 14 * 14;
        assert_eq!(prepared.pixels.len(), 39 * 40 * patch_dim);
        for (patch, pixels) in prepared.pixels.chunks_exact(patch_dim).enumerate() {
            let value = |v: usize| (v as f32 / 255.0 - 0.5) / 0.5;
            assert_eq!(pixels[0], value(patch % 40));
            assert_eq!(pixels[14 * 14], value(patch / 40));
        }
        // A limit below the smallest size still gives an image.
        let small = MmprojConfig {
            pixel_limit: 64 * 42 * 42,
            ..cfg
        };
        assert!(preprocess_image(&image, &small).unwrap().merged_tokens <= 64);
    }
}
