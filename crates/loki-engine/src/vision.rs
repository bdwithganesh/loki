//! CPU vision tower execution for multimodal projection (`mmproj`) files.
//!
//! The tower reads the memory-mapped `mmproj` GGUF tensors directly through
//! the shared quantized matrix-vector kernels (no full weight materialization)
//! and keeps per-request activations bounded. Currently implemented:
//! MiniMax-M3.1-Flash (`clip.projector_type = minimax_m3`). Unsupported
//! projectors are rejected with a clear `UnsupportedFeature`/`Vision` error.

use std::path::Path;
use std::sync::Arc;

use loki_formats::{
    decode_image, preprocess_minimax, MmprojConfig, MmprojTensorLayout, PreparedImage, VisionError,
    VisionProjector, VisionSummary,
};
use loki_gguf::GgufFile;
use loki_tokenizer::Tokenizer;

use crate::cpu_moe::matmul_batch_exact_view;
use crate::forward::MatView;
use crate::EngineError;

fn inference(msg: impl Into<String>) -> EngineError {
    EngineError::Inference(msg.into())
}

fn erf(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7.
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-a * a).exp())
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn layer_norm(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<(), EngineError> {
    let n = weight.len();
    if x.len() != n || bias.len() != n || out.len() != n || n == 0 {
        return Err(inference("vision layer_norm: dimension mismatch"));
    }
    let mut sum = 0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum / n as f32;
    let mut var = 0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
    Ok(())
}

fn linear_batch_cols(
    gguf: &GgufFile,
    name: &str,
    cols_override: Option<usize>,
    x: &[f32],
    batch: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>, EngineError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| inference(format!("vision: missing mmproj tensor '{name}'")))?;
    let bytes = gguf.tensor_bytes(name)?;
    let cols = cols_override.unwrap_or(info.cols() as usize);
    if cols == 0 {
        return Err(inference(format!("vision linear '{name}': zero columns")));
    }
    let bs = info.ty.block_size();
    let ts = info.ty.type_size();
    if cols % bs != 0 {
        return Err(inference(format!(
            "vision linear '{name}': {cols} columns not a multiple of block size {bs}"
        )));
    }
    let row_bytes = cols / bs * ts;
    if bytes.is_empty() || bytes.len() % row_bytes != 0 {
        return Err(inference(format!(
            "vision linear '{name}': byte length {} is not a multiple of row size {row_bytes}",
            bytes.len()
        )));
    }
    let rows = bytes.len() / row_bytes;
    let view = MatView {
        bytes,
        rows,
        cols,
        ty: info.ty,
        row_bytes,
    };
    let total = batch
        .checked_mul(rows)
        .ok_or_else(|| inference(format!("vision linear '{name}': output size overflow")))?;
    if x.len() != batch * cols {
        return Err(inference(format!(
            "vision linear '{name}': input {} does not match batch {batch} * cols {cols}",
            x.len()
        )));
    }
    let mut out = vec![0f32; total];
    matmul_batch_exact_view(&view, 0, x, batch, &mut out)?;
    if let Some(bias) = bias {
        if bias.len() != rows {
            return Err(inference(format!(
                "vision linear '{name}': bias {} does not match rows {rows}",
                bias.len()
            )));
        }
        for t in 0..batch {
            let row = &mut out[t * rows..(t + 1) * rows];
            for (o, &b) in bias.iter().enumerate() {
                row[o] += b;
            }
        }
    }
    Ok(out)
}

fn linear_batch(
    gguf: &GgufFile,
    name: &str,
    x: &[f32],
    batch: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>, EngineError> {
    linear_batch_cols(gguf, name, None, x, batch, bias)
}

struct LayerNorms {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    q_b: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    out_b: Vec<f32>,
    up_b: Vec<f32>,
    down_b: Vec<f32>,
}

/// MiniMax-M3.1 vision tower bound to a mapped `mmproj` GGUF.
pub struct VisionTower {
    gguf: GgufFile,
    cfg: MmprojConfig,
    layout: MmprojTensorLayout,
    pre_ln_w: Vec<f32>,
    pre_ln_b: Vec<f32>,
    layers: Vec<LayerNorms>,
    proj1_b: Vec<f32>,
    proj2_b: Vec<f32>,
    merge1_b: Vec<f32>,
    merge2_b: Vec<f32>,
    inv_freq: Vec<f32>,
}

fn read_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>, EngineError> {
    let values = gguf.tensor_f32(name)?;
    if values.len() != expected {
        return Err(inference(format!(
            "mmproj tensor '{name}' has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

impl VisionTower {
    /// Open and validate an `mmproj` GGUF, requiring a supported projector.
    pub fn open(path: &Path) -> Result<Self, EngineError> {
        let (gguf, cfg, layout) = MmprojConfig::open(path).map_err(|e| match e {
            VisionError::UnsupportedProjector(_) => {
                EngineError::UnsupportedFeature(format!("vision: {e}"))
            }
            other => EngineError::Vision(other),
        })?;
        Self::from_parts(gguf, cfg, layout)
    }

    /// Construct from an already parsed/validated layout (used by tests and
    /// in-memory synthetic fixtures).
    pub fn from_parts(
        gguf: GgufFile,
        cfg: MmprojConfig,
        layout: MmprojTensorLayout,
    ) -> Result<Self, EngineError> {
        if cfg.projector_type != VisionProjector::MinimaxM3 {
            return Err(EngineError::UnsupportedFeature(format!(
                "vision: unsupported projector '{}' (supported: minimax_m3)",
                cfg.projector_type.as_str()
            )));
        }
        if cfg.temporal_patch_size != 2 {
            return Err(EngineError::UnsupportedFeature(format!(
                "vision: minimax_m3 tower requires temporal_patch_size 2, got {}",
                cfg.temporal_patch_size
            )));
        }
        let hidden = cfg.hidden_size;
        let inner = cfg.intermediate_size;
        let text = layout.text_hidden_size;
        let proj = layout.projector_hidden_size;
        if cfg.projection_dim != text {
            return Err(EngineError::Vision(VisionError::InvalidMetadata {
                key: "clip.vision.projection_dim".into(),
                reason: format!(
                    "projection_dim {text} does not match projector output {}",
                    layout.text_hidden_size
                ),
            }));
        }
        let head_dim = cfg.head_dim();
        let spatial_dim = 2 * ((head_dim / 3) / 2);
        if spatial_dim < 2 || 3 * (spatial_dim / 2) * 2 > head_dim {
            return Err(EngineError::UnsupportedFeature(format!(
                "vision: head_dim {head_dim} is too small for MiniMax 3-axis rotary embeddings"
            )));
        }
        let pre_ln_w = read_vec(&gguf, "v.pre_ln.weight", hidden)?;
        let pre_ln_b = read_vec(&gguf, "v.pre_ln.bias", hidden)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer in 0..cfg.num_hidden_layers {
            let b = format!("v.blk.{layer}.");
            layers.push(LayerNorms {
                ln1_w: read_vec(&gguf, &format!("{b}ln1.weight"), hidden)?,
                ln1_b: read_vec(&gguf, &format!("{b}ln1.bias"), hidden)?,
                ln2_w: read_vec(&gguf, &format!("{b}ln2.weight"), hidden)?,
                ln2_b: read_vec(&gguf, &format!("{b}ln2.bias"), hidden)?,
                q_b: read_vec(&gguf, &format!("{b}attn_q.bias"), hidden)?,
                k_b: read_vec(&gguf, &format!("{b}attn_k.bias"), hidden)?,
                v_b: read_vec(&gguf, &format!("{b}attn_v.bias"), hidden)?,
                out_b: read_vec(&gguf, &format!("{b}attn_out.bias"), hidden)?,
                up_b: read_vec(&gguf, &format!("{b}ffn_up.bias"), inner)?,
                down_b: read_vec(&gguf, &format!("{b}ffn_down.bias"), hidden)?,
            });
        }
        let proj1_b = read_vec(&gguf, "mm.1.bias", proj)?;
        let proj2_b = read_vec(&gguf, "mm.2.bias", text)?;
        let merge1_b = read_vec(&gguf, "mm.merger.fc1.bias", proj)?;
        let merge2_b = read_vec(&gguf, "mm.merger.fc2.bias", text)?;
        let inv_freq = (0..spatial_dim / 2)
            .map(|i| {
                let exponent = (2 * i) as f32 / spatial_dim as f32;
                1.0 / cfg.rope_theta.powf(exponent)
            })
            .collect();
        Ok(Self {
            gguf,
            cfg,
            layout,
            pre_ln_w,
            pre_ln_b,
            layers,
            proj1_b,
            proj2_b,
            merge1_b,
            merge2_b,
            inv_freq,
        })
    }

    pub fn config(&self) -> &MmprojConfig {
        &self.cfg
    }

    pub fn layout(&self) -> &MmprojTensorLayout {
        &self.layout
    }

    pub fn summary(&self, path: &Path) -> VisionSummary {
        self.cfg.summary(&self.layout, path)
    }

    /// Encode a preprocessed image (merged text-aligned rows, row-major
    /// `[merged_tokens, text_hidden]`).
    pub fn encode(&self, prepared: &PreparedImage) -> Result<Vec<f32>, EngineError> {
        if prepared.grid_thw.0 != 1 {
            return Err(EngineError::UnsupportedFeature(
                "vision: only single-frame images are supported in MiniMax-M3 (video temporal grids are deferred)"
                    .into(),
            ));
        }
        self.encode_pixels(&prepared.pixels, prepared.grid_thw)
    }

    /// Encode normalized patch pixels `[t*h*w, patch_dim]` with grid `(t,h,w)`.
    pub fn encode_pixels(
        &self,
        pixels: &[f32],
        grid_thw: (usize, usize, usize),
    ) -> Result<Vec<f32>, EngineError> {
        let (gt, gh, gw) = grid_thw;
        if gt != 1 || gh == 0 || gw == 0 {
            return Err(EngineError::UnsupportedFeature(
                "vision: encode requires a single-frame image grid (t=1, h>0, w>0)".into(),
            ));
        }
        let merge = self.cfg.spatial_merge_size;
        if gh % merge != 0 || gw % merge != 0 {
            return Err(inference(format!(
                "vision: grid {gh}x{gw} is not divisible by spatial merge size {merge}"
            )));
        }
        let n = gh
            .checked_mul(gw)
            .ok_or_else(|| inference("vision: patch grid overflow"))?;
        if n > loki_formats::vision::MAX_VISION_PATCHES {
            return Err(EngineError::Vision(VisionError::Limit {
                what: "vision patches".into(),
                limit: loki_formats::vision::MAX_VISION_PATCHES as u64,
            }));
        }
        let patch_dim = self.cfg.patch_dim()?;
        if pixels.len() != n * patch_dim {
            return Err(inference(format!(
                "vision: pixel buffer has {} values, expected {n} patches * {patch_dim}",
                pixels.len()
            )));
        }
        let hidden = self.cfg.hidden_size;
        let act_values = n.checked_mul(hidden).ok_or(VisionError::Limit {
            what: "vision activation elements".into(),
            limit: loki_formats::vision::MAX_VISION_ACTIVATION_VALUES as u64,
        })?;
        if act_values > loki_formats::vision::MAX_VISION_ACTIVATION_VALUES {
            return Err(EngineError::Vision(VisionError::Limit {
                what: "vision activation elements".into(),
                limit: loki_formats::vision::MAX_VISION_ACTIVATION_VALUES as u64,
            }));
        }
        let eps = self.cfg.layer_norm_eps;

        // 1. Patch embedding: Conv3d with temporal kernel 2 over duplicated
        // spatial frames (temporal slices 0 and 1), no bias.
        let ps = self.cfg.patch_size;
        let slice_dim = 3 * ps * ps;
        let spatial_patch = ps * ps;
        let mut x = vec![0f32; n * hidden];
        for t in 0..self.cfg.temporal_patch_size {
            let mut slice = vec![0f32; n * slice_dim];
            for p in 0..n {
                let src = &pixels[p * patch_dim..(p + 1) * patch_dim];
                let dst = &mut slice[p * slice_dim..(p + 1) * slice_dim];
                for c in 0..3usize {
                    let s = (c * self.cfg.temporal_patch_size + t) * spatial_patch;
                    let d = c * spatial_patch;
                    dst[d..d + spatial_patch].copy_from_slice(&src[s..s + spatial_patch]);
                }
            }
            let weight = if t == 0 {
                "v.patch_embd.weight"
            } else {
                "v.patch_embd.weight.1"
            };
            let part = linear_batch_cols(&self.gguf, weight, Some(slice_dim), &slice, n, None)?;
            for i in 0..x.len() {
                x[i] += part[i];
            }
        }

        // 2. Pre-LayerNorm.
        let mut normed = vec![0f32; n * hidden];
        for p in 0..n {
            layer_norm(
                &x[p * hidden..(p + 1) * hidden],
                &self.pre_ln_w,
                &self.pre_ln_b,
                eps,
                &mut normed[p * hidden..(p + 1) * hidden],
            )?;
        }
        let mut hidden_states = normed;

        // 3. Vision blocks.
        let head_dim = self.cfg.head_dim();
        let heads = self.cfg.num_attention_heads;
        let spatial_dim = 2 * ((head_dim / 3) / 2);
        let n_freq = spatial_dim / 2;
        let pair_half = 3 * n_freq;
        let scale = 1.0 / (head_dim as f32).sqrt();
        // Token coordinates in merge-block order.
        let bw_count = gw / merge;
        let bh_count = gh / merge;
        let coords: Vec<(usize, usize)> = {
            let mut v = Vec::with_capacity(n);
            for bh in 0..bh_count {
                for bw in 0..bw_count {
                    for ih in 0..merge {
                        for iw in 0..merge {
                            v.push((bh * merge + ih, bw * merge + iw));
                        }
                    }
                }
            }
            v
        };
        // Precompute per-token cos/sin pairs (n * 2 * pair_half) since every
        // layer reuses the same rotary angles.
        let mut rope_cos = vec![0f32; n * pair_half];
        let mut rope_sin = vec![0f32; n * pair_half];
        for (p, &(h_coord, w_coord)) in coords.iter().enumerate() {
            for axis in 0..3usize {
                let coord = match axis {
                    0 => 0f32,
                    1 => h_coord as f32,
                    _ => w_coord as f32,
                };
                for i in 0..n_freq {
                    let idx = axis * n_freq + i;
                    let angle = coord * self.inv_freq[i];
                    let (s, c) = angle.sin_cos();
                    rope_cos[p * pair_half + idx] = c;
                    rope_sin[p * pair_half + idx] = s;
                }
            }
        }
        let mut scratch_scores = vec![0f32; n];
        for (layer_idx, norms) in self.layers.iter().enumerate() {
            let base = format!("v.blk.{layer_idx}.");
            // Self-attention.
            let mut ln = vec![0f32; n * hidden];
            for p in 0..n {
                layer_norm(
                    &hidden_states[p * hidden..(p + 1) * hidden],
                    &norms.ln1_w,
                    &norms.ln1_b,
                    eps,
                    &mut ln[p * hidden..(p + 1) * hidden],
                )?;
            }
            let mut q = linear_batch(
                &self.gguf,
                &format!("{base}attn_q.weight"),
                &ln,
                n,
                Some(&norms.q_b),
            )?;
            let mut k = linear_batch(
                &self.gguf,
                &format!("{base}attn_k.weight"),
                &ln,
                n,
                Some(&norms.k_b),
            )?;
            let v = linear_batch(
                &self.gguf,
                &format!("{base}attn_v.weight"),
                &ln,
                n,
                Some(&norms.v_b),
            )?;
            // 3D axial partial RoPE on Q and K.
            for vec in [&mut q, &mut k] {
                for p in 0..n {
                    let cos_row = &rope_cos[p * pair_half..(p + 1) * pair_half];
                    let sin_row = &rope_sin[p * pair_half..(p + 1) * pair_half];
                    let tok = &mut vec[p * hidden..(p + 1) * hidden];
                    for head in 0..heads {
                        let hd = &mut tok[head * head_dim..(head + 1) * head_dim];
                        for i in 0..pair_half {
                            let a = hd[i];
                            let b = hd[i + pair_half];
                            let c = cos_row[i];
                            let s = sin_row[i];
                            hd[i] = a * c - b * s;
                            hd[i + pair_half] = b * c + a * s;
                        }
                        // Remaining dims (2 * pair_half..head_dim) pass through.
                    }
                }
            }
            // Attention over the single image segment, per head, streaming
            // scores (bounded memory: O(n) scratch per head).
            let mut attn = vec![0f32; n * hidden];
            for head in 0..heads {
                let ho = head * head_dim;
                for i in 0..n {
                    let qi = &q[i * hidden + ho..i * hidden + ho + head_dim];
                    let mut max_score = f32::NEG_INFINITY;
                    for j in 0..n {
                        let kj = &k[j * hidden + ho..j * hidden + ho + head_dim];
                        let mut dot = 0f32;
                        for d in 0..head_dim {
                            dot += qi[d] * kj[d];
                        }
                        let s = dot * scale;
                        scratch_scores[j] = s;
                        if s > max_score {
                            max_score = s;
                        }
                    }
                    let mut sum = 0f32;
                    for j in 0..n {
                        let e = (scratch_scores[j] - max_score).exp();
                        scratch_scores[j] = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    let dst = &mut attn[i * hidden + ho..i * hidden + ho + head_dim];
                    for j in 0..n {
                        let w = scratch_scores[j] * inv;
                        let vj = &v[j * hidden + ho..j * hidden + ho + head_dim];
                        for d in 0..head_dim {
                            dst[d] += w * vj[d];
                        }
                    }
                }
            }
            let proj = linear_batch(
                &self.gguf,
                &format!("{base}attn_out.weight"),
                &attn,
                n,
                Some(&norms.out_b),
            )?;
            for (dst, &add) in hidden_states.iter_mut().zip(proj.iter()) {
                *dst += add;
            }
            // MLP.
            let mut ln2 = vec![0f32; n * hidden];
            for p in 0..n {
                layer_norm(
                    &hidden_states[p * hidden..(p + 1) * hidden],
                    &norms.ln2_w,
                    &norms.ln2_b,
                    eps,
                    &mut ln2[p * hidden..(p + 1) * hidden],
                )?;
            }
            let mut up = linear_batch(
                &self.gguf,
                &format!("{base}ffn_up.weight"),
                &ln2,
                n,
                Some(&norms.up_b),
            )?;
            for value in up.iter_mut() {
                *value = gelu_exact(*value);
            }
            let down = linear_batch(
                &self.gguf,
                &format!("{base}ffn_down.weight"),
                &up,
                n,
                Some(&norms.down_b),
            )?;
            for (dst, &add) in hidden_states.iter_mut().zip(down.iter()) {
                *dst += add;
            }
        }

        // 4. Projector: linear_1 -> GELU -> linear_2 (to text hidden).
        let mut proj = linear_batch(
            &self.gguf,
            "mm.1.weight",
            &hidden_states,
            n,
            Some(&self.proj1_b),
        )?;
        for value in proj.iter_mut() {
            *value = gelu_exact(*value);
        }
        let projected = linear_batch(&self.gguf, "mm.2.weight", &proj, n, Some(&self.proj2_b))?;
        let text_hidden = self.layout.text_hidden_size;
        let merge_unit = merge * merge;
        let merged_tokens = n / merge_unit;
        let merged_width = self.layout.merged_hidden_size;
        let mut merged = vec![0f32; merged_tokens * merged_width];
        for (m, chunk) in merged.chunks_exact_mut(merged_width).enumerate() {
            for g in 0..merge_unit {
                let tok = m * merge_unit + g;
                chunk[g * text_hidden..(g + 1) * text_hidden]
                    .copy_from_slice(&projected[tok * text_hidden..(tok + 1) * text_hidden]);
            }
        }
        let mut fused = linear_batch(
            &self.gguf,
            "mm.merger.fc1.weight",
            &merged,
            merged_tokens,
            Some(&self.merge1_b),
        )?;
        for value in fused.iter_mut() {
            *value = gelu_exact(*value);
        }
        linear_batch(
            &self.gguf,
            "mm.merger.fc2.weight",
            &fused,
            merged_tokens,
            Some(&self.merge2_b),
        )
    }
}

/// Multimodal placeholder marker used in chat/prompt text for one image. The
/// engine expands each marker to the model-specific vision start/image/end
/// special tokens once the image is preprocessed (the number of image tokens
/// depends on the resized grid).
pub const IMAGE_PLACEHOLDER: &str = "\u{FFFC}";

/// MiniMax-M3 vision prompt special tokens.
pub const MINIMAX_IMAGE_TOKEN: &str = "]<]image[>[";
pub const MINIMAX_VISION_START_TOKEN: &str = "]<]start of image[>[";
pub const MINIMAX_VISION_END_TOKEN: &str = "]<]end of image[>[";
/// MiniMax-M3 image token id in the real vocabulary.
pub const MINIMAX_IMAGE_TOKEN_ID: u32 = 200_025;

/// Prepared image embeddings ready to inject at prompt image-token positions.
#[derive(Debug, Clone)]
pub struct PreparedVisionBatch {
    pub image_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub text_hidden: usize,
    /// Number of image tokens (rows in `embeddings`).
    pub rows: usize,
    /// Row-major `[rows, text_hidden]` projected embeddings, in image order.
    pub embeddings: Vec<f32>,
    /// Merged-token count per input image, in image order.
    pub token_counts: Vec<usize>,
}

impl PreparedVisionBatch {
    /// Map prompt token ids to the sorted absolute positions of image tokens
    /// and validate the marker/feature counts.
    pub fn image_positions(&self, prompt_ids: &[u32]) -> Result<Vec<usize>, EngineError> {
        let mut positions = Vec::with_capacity(self.rows);
        let mut starts = 0usize;
        let mut ends = 0usize;
        for (idx, &id) in prompt_ids.iter().enumerate() {
            if id == self.image_token_id {
                positions.push(idx);
            } else if id == self.vision_start_token_id {
                starts += 1;
            } else if id == self.vision_end_token_id {
                ends += 1;
            }
        }
        if positions.len() != self.rows {
            return Err(inference(format!(
                "vision: prompt has {} image token(s) but images produced {} merged token(s); ensure one '{IMAGE_PLACEHOLDER}' placeholder per image",
                positions.len(),
                self.rows
            )));
        }
        if starts != self.token_counts.len() || ends != self.token_counts.len() {
            return Err(inference(format!(
                "vision: prompt has {starts} vision-start and {ends} vision-end tokens, expected {} images",
                self.token_counts.len()
            )));
        }
        Ok(positions)
    }
}

/// Engine-held vision runtime: the loaded tower plus the model's image-token
/// contract.
pub struct VisionRuntime {
    tower: Arc<VisionTower>,
    summary: VisionSummary,
    image_token_id: u32,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
}

impl VisionRuntime {
    /// Open and validate an `mmproj` for a text model of `text_hidden` width.
    pub fn open(
        path: &Path,
        text_hidden: usize,
        tokenizer: &Tokenizer,
    ) -> Result<Self, EngineError> {
        let tower = VisionTower::open(path)?;
        if tower.layout().text_hidden_size != text_hidden {
            return Err(EngineError::UnsupportedFeature(format!(
                "vision: mmproj projection_dim {} does not match text model hidden size {text_hidden}",
                tower.layout().text_hidden_size
            )));
        }
        let token_id = |text: &str| -> Result<u32, EngineError> {
            tokenizer
                .special_token_id(text)
                .or_else(|| tokenizer.token_to_id(text))
                .ok_or_else(|| {
                    EngineError::UnsupportedFeature(format!(
                        "vision: model tokenizer lacks required image special token {text:?}"
                    ))
                })
        };
        let image_token_id = token_id(MINIMAX_IMAGE_TOKEN)?;
        let vision_start_token_id = token_id(MINIMAX_VISION_START_TOKEN)?;
        let vision_end_token_id = token_id(MINIMAX_VISION_END_TOKEN)?;
        let summary = tower.summary(path);
        Ok(Self {
            tower: Arc::new(tower),
            summary,
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
        })
    }

    pub fn summary(&self) -> &VisionSummary {
        &self.summary
    }

    pub fn tower(&self) -> &VisionTower {
        &self.tower
    }

    pub fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    pub fn image_token_text(&self) -> &'static str {
        MINIMAX_IMAGE_TOKEN
    }

    pub fn vision_start_token_text(&self) -> &'static str {
        MINIMAX_VISION_START_TOKEN
    }

    pub fn vision_end_token_text(&self) -> &'static str {
        MINIMAX_VISION_END_TOKEN
    }

    /// Count placeholders in prompt text.
    pub fn placeholder_count(prompt: &str) -> usize {
        prompt.matches(IMAGE_PLACEHOLDER).count()
    }

    /// Expand each `U+FFFC` placeholder in `prompt` into the model's vision
    /// start token, the required number of image tokens, and the vision end
    /// token. `token_counts` has one merged-token count per image in order.
    pub fn expand_prompt(
        &self,
        prompt: &str,
        token_counts: &[usize],
    ) -> Result<String, EngineError> {
        let parts: Vec<&str> = prompt.split(IMAGE_PLACEHOLDER).collect();
        if parts.len() - 1 != token_counts.len() {
            return Err(EngineError::UnsupportedFeature(format!(
                "vision: prompt has {} image placeholder(s) ({IMAGE_PLACEHOLDER:?}) but {} image(s) were provided; provide one U+FFFC marker per image",
                parts.len() - 1,
                token_counts.len()
            )));
        }
        let mut out = String::with_capacity(prompt.len() + token_counts.len() * 64);
        for (i, count) in token_counts.iter().enumerate() {
            out.push_str(parts[i]);
            out.push_str(MINIMAX_VISION_START_TOKEN);
            for _ in 0..*count {
                out.push_str(MINIMAX_IMAGE_TOKEN);
            }
            out.push_str(MINIMAX_VISION_END_TOKEN);
        }
        out.push_str(parts[token_counts.len()]);
        Ok(out)
    }

    /// Decode, preprocess and encode one image; returns `(prepared, embeddings)`.
    pub fn encode_image(&self, bytes: &[u8]) -> Result<(PreparedImage, Vec<f32>), EngineError> {
        let image = decode_image(bytes)?;
        let prepared = preprocess_minimax(&image, self.tower.config())?;
        let embeddings = self.tower.encode(&prepared)?;
        Ok((prepared, embeddings))
    }

    /// Decode, preprocess and encode all images, concatenating their rows.
    pub fn prepare_images(&self, images: &[Vec<u8>]) -> Result<PreparedVisionBatch, EngineError> {
        let text_hidden = self.tower.layout().text_hidden_size;
        let mut token_counts = Vec::with_capacity(images.len());
        let mut rows = 0usize;
        let mut embeddings = Vec::new();
        for (idx, bytes) in images.iter().enumerate() {
            let (prepared, encoded) = self
                .encode_image(bytes)
                .map_err(|e| EngineError::Inference(format!("vision image {}: {e}", idx + 1)))?;
            if encoded.len() != prepared.merged_tokens * text_hidden {
                return Err(inference(format!(
                    "vision image {}: tower returned {} values, expected {} rows * {text_hidden}",
                    idx + 1,
                    encoded.len(),
                    prepared.merged_tokens
                )));
            }
            token_counts.push(prepared.merged_tokens);
            rows = rows
                .checked_add(prepared.merged_tokens)
                .ok_or_else(|| inference("vision: merged token count overflow"))?;
            embeddings.extend_from_slice(&encoded);
        }
        Ok(PreparedVisionBatch {
            image_token_id: self.image_token_id,
            vision_start_token_id: self.vision_start_token_id,
            vision_end_token_id: self.vision_end_token_id,
            text_hidden,
            rows,
            embeddings,
            token_counts,
        })
    }
}
