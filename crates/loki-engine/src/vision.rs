//! CPU vision tower execution for multimodal projection (`mmproj`) files.
//!
//! The tower reads the memory-mapped `mmproj` GGUF tensors directly through
//! the shared quantized matrix-vector kernels (no full weight materialization)
//! and keeps per-request activations bounded. One Transformer implementation
//! serves all projectors; [`Projector`] holds what differs after the blocks:
//!
//! - `minimax_m3` (MiniMax-M3.1-Flash)
//! - `qwen3vl_merger` (Qwen4)
//! - `glm5v` (GLM-5.3-Flash)
//!
//! Other projectors are rejected with a clear error.

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use loki_formats::{
    decode_image, preprocess_image, MmprojConfig, MmprojTensorLayout, PreparedImage, VisionError,
    VisionProjector, VisionSummary,
};
use loki_gguf::quant::{dequantize_row, simd_backend, SimdBackend};
use loki_gguf::GgufFile;
use loki_tokenizer::Tokenizer;
use rayon::prelude::*;

use crate::forward::dot_f32;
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

fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn gelu_tanh(x: f32) -> f32 {
    let scaled = std::f32::consts::FRAC_2_PI.sqrt() * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + scaled.tanh())
}

/// One pass through the tower: its file and buffers to use again. Every layer
/// needs several megabytes, and fresh memory costs more than filling it.
struct Pass<'a> {
    gguf: &'a GgufFile,
    spare: RefCell<Vec<Vec<f32>>>,
}

impl Pass<'_> {
    /// A buffer of `len` values with arbitrary contents.
    fn take(&self, len: usize) -> Vec<f32> {
        let mut spare = self.spare.borrow_mut();
        let fit = (0..spare.len())
            .filter(|&i| spare[i].capacity() >= len)
            .min_by_key(|&i| spare[i].capacity());
        let mut buffer = fit.map(|i| spare.swap_remove(i)).unwrap_or_default();
        buffer.resize(len, 0.0);
        buffer
    }

    fn give(&self, buffer: Vec<f32>) {
        self.spare.borrow_mut().push(buffer);
    }
}

fn map_in_place(values: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    values
        .par_chunks_mut(4096)
        .for_each(|chunk| chunk.iter_mut().for_each(|v| *v = f(*v)));
}

fn add_in_place(values: &mut [f32], other: &[f32]) {
    for (value, other) in values.iter_mut().zip(other) {
        *value += other;
    }
}

/// LayerNorm, or RMSNorm where the tower has no bias.
struct Norm {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    eps: f32,
}

impl Norm {
    fn load(gguf: &GgufFile, name: &str, eps: f32) -> Result<Self, EngineError> {
        Ok(Self {
            weight: gguf.tensor_f32(&format!("{name}.weight"))?,
            bias: optional_vector(gguf, &format!("{name}.bias"))?,
            eps,
        })
    }

    /// Normalize every row of `x` in place.
    fn apply(&self, x: &mut [f32]) {
        x.par_chunks_exact_mut(self.weight.len()).for_each(|row| {
            let n = row.len() as f32;
            let mean = match self.bias {
                Some(_) => row.iter().sum::<f32>() / n,
                None => 0.0,
            };
            let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let inv = 1.0 / (variance + self.eps).sqrt();
            for (v, w) in row.iter_mut().zip(&self.weight) {
                *v = (*v - mean) * inv * w;
            }
            if let Some(bias) = &self.bias {
                add_in_place(row, bias);
            }
        });
    }
}

fn optional_vector(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>, EngineError> {
    match gguf.tensor(name) {
        Some(_) => Ok(Some(gguf.tensor_f32(name)?)),
        None => Ok(None),
    }
}

/// Weights decoded at a time: they stay in the L2 cache for all inputs.
const LINEAR_BLOCK_VALUES: usize = 64 * 1024;

/// A matrix in the mapped file, or a convolution kernel whose stride is its
/// size, plus its bias.
struct Linear {
    weight: String,
    bias: Option<Vec<f32>>,
    rows: usize,
    cols: usize,
}

impl Linear {
    fn load(gguf: &GgufFile, name: &str) -> Result<Self, EngineError> {
        Self::load_tensor(gguf, format!("{name}.weight"), &format!("{name}.bias"))
    }

    fn load_tensor(gguf: &GgufFile, weight: String, bias: &str) -> Result<Self, EngineError> {
        let info = gguf
            .tensor(&weight)
            .ok_or_else(|| inference(format!("vision: missing mmproj tensor '{weight}'")))?;
        let rows = *info.dims.last().unwrap_or(&0) as usize;
        let cols = info.numel as usize / rows.max(1);
        if cols == 0 || cols % info.ty.block_size() != 0 {
            return Err(inference(format!(
                "vision linear '{weight}': {cols} columns do not fit {}",
                info.ty.name()
            )));
        }
        let bias = optional_vector(gguf, bias)?;
        if bias.as_ref().is_some_and(|bias| bias.len() != rows) {
            return Err(inference(format!(
                "vision linear '{weight}': bias does not match {rows} rows"
            )));
        }
        Ok(Self {
            weight,
            bias,
            rows,
            cols,
        })
    }

    /// Multiply every row of `x`.
    fn apply(&self, pass: &Pass, x: &[f32]) -> Result<Vec<f32>, EngineError> {
        let gguf = pass.gguf;
        let info = gguf
            .tensor(&self.weight)
            .ok_or_else(|| inference(format!("vision: missing tensor '{}'", self.weight)))?;
        let row_bytes = self.cols / info.ty.block_size() * info.ty.type_size();
        let weight = gguf.tensor_bytes(&self.weight)?;
        let batch = x.len() / self.cols;
        if x.len() != batch * self.cols || weight.len() != self.rows * row_bytes {
            return Err(inference(format!(
                "vision linear '{}': input {} does not match {} columns",
                self.weight,
                x.len(),
                self.cols
            )));
        }
        // Decode a few weight rows at a time and run all inputs through them.
        let dot = dot_f32();
        let block = (LINEAR_BLOCK_VALUES / self.cols).max(1);
        let mut by_row = pass.take(self.rows * batch);
        by_row
            .par_chunks_mut(block * batch)
            .zip(weight.par_chunks(block * row_bytes))
            .try_for_each_init(
                || vec![0f32; block * self.cols],
                |decoded, (out, rows)| -> Result<(), EngineError> {
                    for (row, bytes) in decoded
                        .chunks_exact_mut(self.cols)
                        .zip(rows.chunks_exact(row_bytes))
                    {
                        dequantize_row(info.ty, bytes, row)?;
                    }
                    for (b, x) in x.chunks_exact(self.cols).enumerate() {
                        for (out, row) in out
                            .chunks_exact_mut(batch)
                            .zip(decoded.chunks_exact(self.cols))
                        {
                            out[b] = dot(row, x);
                        }
                    }
                    Ok(())
                },
            )?;
        let mut out = pass.take(batch * self.rows);
        out.par_chunks_exact_mut(self.rows)
            .enumerate()
            .for_each(|(b, out)| {
                for (value, row) in out.iter_mut().zip(by_row.chunks_exact(batch)) {
                    *value = row[b];
                }
                if let Some(bias) = &self.bias {
                    add_in_place(out, bias);
                }
            });
        pass.give(by_row);
        Ok(out)
    }
}

/// Up projection, activation and down projection; with a gate, SwiGLU.
struct FeedForward {
    up: Linear,
    gate: Option<Linear>,
    down: Linear,
    activation: fn(f32) -> f32,
    /// Limit on the gate and up activations.
    clamp: f32,
}

impl FeedForward {
    fn apply(&self, pass: &Pass, x: &[f32]) -> Result<Vec<f32>, EngineError> {
        let mut hidden = self.up.apply(pass, x)?;
        match &self.gate {
            None => map_in_place(&mut hidden, self.activation),
            Some(gate) => {
                let limit = self.clamp;
                let gates = gate.apply(pass, x)?;
                for (up, gate) in hidden.iter_mut().zip(&gates) {
                    let gate = gate.min(limit);
                    *up = gate / (1.0 + (-gate).exp()) * up.clamp(-limit, limit);
                }
                pass.give(gates);
            }
        }
        let out = self.down.apply(pass, &hidden)?;
        pass.give(hidden);
        Ok(out)
    }
}

/// Query, key and value projections: one matrix or three.
enum Qkv {
    Fused(Linear),
    Split([Linear; 3]),
}

impl Qkv {
    fn apply(&self, pass: &Pass, x: &[f32]) -> Result<[Vec<f32>; 3], EngineError> {
        match self {
            Qkv::Split([q, k, v]) => Ok([q.apply(pass, x)?, k.apply(pass, x)?, v.apply(pass, x)?]),
            Qkv::Fused(qkv) => {
                let all = qkv.apply(pass, x)?;
                let part = qkv.rows / 3;
                let parts = [0, 1, 2].map(|i| {
                    let mut out = pass.take(all.len() / 3);
                    out.par_chunks_exact_mut(part)
                        .zip(all.par_chunks_exact(qkv.rows))
                        .for_each(|(out, row)| {
                            out.copy_from_slice(&row[i * part..(i + 1) * part]);
                        });
                    out
                });
                pass.give(all);
                Ok(parts)
            }
        }
    }
}

struct Block {
    ln1: Norm,
    qkv: Qkv,
    /// Per-head normalization of queries and keys.
    qk_norm: Option<(Norm, Norm)>,
    out: Linear,
    ln2: Norm,
    ffn: FeedForward,
}

/// Rotation angles of every patch. A head starts with `groups` groups of
/// `2 * pairs` values, in which value `i` rotates with value `i + pairs`.
struct Rotary {
    groups: usize,
    pairs: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rotary {
    fn new(cfg: &MmprojConfig, coords: &[(usize, usize)]) -> Self {
        let head_dim = cfg.head_dim();
        // MiniMax files keep the values of one axis together, and the first of
        // its three axes is time, which is 0 in images. The other models rotate
        // the first half of a head, rows then columns, with the second half.
        let (axes, freqs, groups) = match cfg.projector_type {
            VisionProjector::MinimaxM3 => (3, head_dim / 3 / 2, 3),
            _ => (2, head_dim / 4, 1),
        };
        let angles: Vec<f32> = coords
            .iter()
            .flat_map(|&(row, col)| [0.0, row as f32, col as f32].into_iter().skip(3 - axes))
            .flat_map(|at| {
                (0..freqs).map(move |i| at / cfg.rope_theta.powf(i as f32 / freqs as f32))
            })
            .collect();
        Self {
            groups,
            pairs: axes * freqs / groups,
            cos: angles.iter().map(|a| a.cos()).collect(),
            sin: angles.iter().map(|a| a.sin()).collect(),
        }
    }

    /// Rotate the heads of every row of `x` (one row per patch).
    fn apply(&self, x: &mut [f32], width: usize, head_dim: usize) {
        let (pairs, angles) = (self.pairs, self.groups * self.pairs);
        x.par_chunks_exact_mut(width)
            .zip(self.cos.par_chunks_exact(angles))
            .zip(self.sin.par_chunks_exact(angles))
            .for_each(|((row, cos), sin)| {
                for head in row.chunks_exact_mut(head_dim) {
                    for ((group, cos), sin) in head
                        .chunks_exact_mut(2 * pairs)
                        .zip(cos.chunks_exact(pairs))
                        .zip(sin.chunks_exact(pairs))
                    {
                        let (low, high) = group.split_at_mut(pairs);
                        for i in 0..pairs {
                            let (a, b) = (low[i], high[i]);
                            low[i] = a * cos[i] - b * sin[i];
                            high[i] = b * cos[i] + a * sin[i];
                        }
                    }
                }
            });
    }
}

/// Every patch attends to every patch. Rows are independent, so memory beyond
/// the inputs stays at one score row per thread.
fn attention(
    pass: &Pass,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    width: usize,
    head_dim: usize,
) -> Vec<f32> {
    let n = q.len() / width;
    // Keys as `[width, n]`: the scores of one query then add up whole rows.
    let mut columns = pass.take(k.len());
    columns
        .par_chunks_exact_mut(n)
        .enumerate()
        .for_each(|(d, column)| {
            for (value, key) in column.iter_mut().zip(k.chunks_exact(width)) {
                *value = key[d];
            }
        });
    let attend: AttendFn = match simd_backend() {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 => attend_avx512,
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2 => attend_avx2,
        _ => attend,
    };
    let mut out = pass.take(q.len());
    out.par_chunks_exact_mut(width)
        .zip(q.par_chunks_exact(width))
        .for_each_init(
            || vec![0f32; n],
            // SAFETY: `attend` was selected for the features of this CPU.
            |scores, (out, query)| unsafe { attend(query, &columns, v, head_dim, scores, out) },
        );
    pass.give(columns);
    out
}

type AttendFn = unsafe fn(&[f32], &[f32], &[f32], usize, &mut [f32], &mut [f32]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn attend_avx512(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    head_dim: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    attend(query, keys, values, head_dim, scores, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn attend_avx2(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    head_dim: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    attend(query, keys, values, head_dim, scores, out)
}

/// Attention of one patch: `keys` is `[width, n]`, `values` is `[n, width]`.
/// Plain loops, compiled for each instruction set by its callers.
#[inline(always)]
fn attend(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    head_dim: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let (n, width) = (scores.len(), query.len());
    let scale = 1.0 / (head_dim as f32).sqrt();
    for (head, out) in out.chunks_exact_mut(head_dim).enumerate() {
        let first = head * head_dim;
        out.fill(0.0);
        scores.fill(0.0);
        for d in first..first + head_dim {
            let q = query[d] * scale;
            for (score, key) in scores.iter_mut().zip(&keys[d * n..(d + 1) * n]) {
                *score += q * key;
            }
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for score in scores.iter_mut() {
            *score = (*score - max).exp();
            sum += *score;
        }
        for (score, value) in scores.iter().zip(values.chunks_exact(width)) {
            let weight = score / sum;
            for (out, value) in out.iter_mut().zip(&value[first..first + head_dim]) {
                *out += weight * value;
            }
        }
    }
}

/// The layers between the last block and the text model.
enum Projector {
    /// Project every patch to the text width, then fuse merged patches.
    Minimax {
        patch: FeedForward,
        fuse: FeedForward,
    },
    /// Normalize, then fuse merged patches.
    Qwen { norm: Norm, fuse: FeedForward },
    /// Fuse merged patches with a strided convolution, then a gated MLP.
    Glm {
        norm: Norm,
        merge: Linear,
        fc: Linear,
        post_norm: Norm,
        ffn: FeedForward,
    },
}

/// Vision tower bound to a mapped `mmproj` GGUF.
pub struct VisionTower {
    gguf: GgufFile,
    cfg: MmprojConfig,
    layout: MmprojTensorLayout,
    patch_embed: [Linear; 2],
    patch_bias: Option<Vec<f32>>,
    /// Learned position table `[grid * grid, hidden]` and `grid`.
    positions: Option<(Vec<f32>, usize)>,
    pre_norm: Option<Norm>,
    blocks: Vec<Block>,
    projector: Projector,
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
        let unsupported = |what: String| Err(EngineError::UnsupportedFeature(what));
        if let Err(e) = cfg.require_supported() {
            return unsupported(format!("vision: {e}"));
        }
        if cfg.temporal_patch_size != 2 {
            return unsupported(format!(
                "vision: the tower requires temporal_patch_size 2, got {}",
                cfg.temporal_patch_size
            ));
        }
        if cfg.projection_dim != layout.text_hidden_size {
            return Err(EngineError::Vision(VisionError::InvalidMetadata {
                key: "clip.vision.projection_dim".into(),
                reason: format!(
                    "projection_dim {} does not match projector output {}",
                    cfg.projection_dim, layout.text_hidden_size
                ),
            }));
        }
        let head_dim = cfg.head_dim();
        let minimax = cfg.projector_type == VisionProjector::MinimaxM3;
        if head_dim < 6 || (!minimax && head_dim % 4 != 0) {
            return unsupported(format!(
                "vision: head_dim {head_dim} does not fit the axial rotary embedding"
            ));
        }
        let eps = cfg.layer_norm_eps;
        let linear = |name: &str| Linear::load(&gguf, name);
        let norm = |name: &str| Norm::load(&gguf, name, eps);
        let feed_forward = |up: &str, gate: Option<&str>, down: &str, activation| {
            Ok::<_, EngineError>(FeedForward {
                up: linear(up)?,
                gate: gate.map(linear).transpose()?,
                down: linear(down)?,
                activation,
                clamp: cfg.swiglu_clamp.unwrap_or(f32::INFINITY),
            })
        };
        // The blocks of Qwen use the tanh approximation, its merger does not.
        let activation = match cfg.projector_type {
            VisionProjector::Qwen3VlMerger => gelu_tanh,
            _ => gelu_exact,
        };
        let glm = cfg.projector_type == VisionProjector::Glm5V;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for layer in 0..cfg.num_hidden_layers {
            let name = |part: &str| format!("v.blk.{layer}.{part}");
            blocks.push(Block {
                ln1: norm(&name("ln1"))?,
                qkv: if minimax {
                    Qkv::Split([
                        linear(&name("attn_q"))?,
                        linear(&name("attn_k"))?,
                        linear(&name("attn_v"))?,
                    ])
                } else {
                    Qkv::Fused(linear(&name("attn_qkv"))?)
                },
                qk_norm: if glm {
                    Some((norm(&name("attn_q_norm"))?, norm(&name("attn_k_norm"))?))
                } else {
                    None
                },
                out: linear(&name("attn_out"))?,
                ln2: norm(&name("ln2"))?,
                ffn: feed_forward(
                    &name("ffn_up"),
                    glm.then(|| name("ffn_gate")).as_deref(),
                    &name("ffn_down"),
                    activation,
                )?,
            });
        }
        let projector = match cfg.projector_type {
            VisionProjector::Qwen3VlMerger => Projector::Qwen {
                norm: norm("v.post_ln")?,
                fuse: feed_forward("mm.0", None, "mm.2", gelu_exact)?,
            },
            VisionProjector::Glm5V => Projector::Glm {
                norm: norm("v.post_ln")?,
                merge: linear("mm.patch_merger")?,
                fc: linear("mm.model.fc")?,
                post_norm: Norm::load(&gguf, "mm.post_norm", 1e-5)?,
                ffn: feed_forward("mm.up", Some("mm.gate"), "mm.down", gelu_exact)?,
            },
            _ => Projector::Minimax {
                patch: feed_forward("mm.1", None, "mm.2", gelu_exact)?,
                fuse: feed_forward("mm.merger.fc1", None, "mm.merger.fc2", gelu_exact)?,
            },
        };
        let kernel = |suffix: &str| {
            // The bias belongs to the sum of both kernels.
            Linear::load_tensor(&gguf, format!("v.patch_embd.weight{suffix}"), "")
        };
        let positions = optional_vector(&gguf, "v.position_embd.weight")?;
        Ok(Self {
            patch_embed: [kernel("")?, kernel(".1")?],
            patch_bias: optional_vector(&gguf, "v.patch_embd.bias")?,
            positions: positions.map(|table| (table, cfg.image_size / cfg.patch_size)),
            pre_norm: if minimax {
                Some(norm("v.pre_ln")?)
            } else {
                None
            },
            blocks,
            projector,
            gguf,
            cfg,
            layout,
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
        let limit = |what: &str, value: Option<usize>, limit: usize| match value {
            Some(value) if value <= limit => Ok(value),
            _ => Err(EngineError::Vision(VisionError::Limit {
                what: what.into(),
                limit: limit as u64,
            })),
        };
        let hidden = self.cfg.hidden_size;
        let n = limit(
            "vision patches",
            gh.checked_mul(gw),
            loki_formats::vision::MAX_VISION_PATCHES,
        )?;
        limit(
            "vision activation elements",
            n.checked_mul(hidden),
            loki_formats::vision::MAX_VISION_ACTIVATION_VALUES,
        )?;
        let patch_dim = self.cfg.patch_dim()?;
        if pixels.len() != n * patch_dim {
            return Err(inference(format!(
                "vision: pixel buffer has {} values, expected {n} patches * {patch_dim}",
                pixels.len()
            )));
        }
        // Patches come in merge-block order.
        let coords: Vec<(usize, usize)> = (0..gh * gw)
            .map(|p| {
                let (block, inner) = (p / (merge * merge), p % (merge * merge));
                let blocks = gw / merge;
                let row = block / blocks * merge + inner / merge;
                (row, block % blocks * merge + inner % merge)
            })
            .collect();

        let pass = &Pass {
            gguf: &self.gguf,
            spare: RefCell::default(),
        };
        let mut x = self.embed_patches(pass, pixels, n)?;
        if let Some((table, grid)) = &self.positions {
            add_positions(&mut x, table, *grid, (gh, gw), &coords);
        }
        if let Some(norm) = &self.pre_norm {
            norm.apply(&mut x);
        }
        let head_dim = self.cfg.head_dim();
        let rotary = Rotary::new(&self.cfg, &coords);
        for block in &self.blocks {
            let mut h = pass.take(x.len());
            h.copy_from_slice(&x);
            block.ln1.apply(&mut h);
            let [mut q, mut k, v] = block.qkv.apply(pass, &h)?;
            if let Some((q_norm, k_norm)) = &block.qk_norm {
                q_norm.apply(&mut q);
                k_norm.apply(&mut k);
            }
            rotary.apply(&mut q, hidden, head_dim);
            rotary.apply(&mut k, hidden, head_dim);
            let mixed = attention(pass, &q, &k, &v, hidden, head_dim);
            let attended = block.out.apply(pass, &mixed)?;
            add_in_place(&mut x, &attended);
            h.copy_from_slice(&x);
            block.ln2.apply(&mut h);
            let fed = block.ffn.apply(pass, &h)?;
            add_in_place(&mut x, &fed);
            for buffer in [h, q, k, v, mixed, attended, fed] {
                pass.give(buffer);
            }
        }
        self.project(pass, x)
    }

    /// Convolution over patch and time: one kernel per temporal slice.
    fn embed_patches(
        &self,
        pass: &Pass,
        pixels: &[f32],
        n: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let area = self.cfg.patch_size * self.cfg.patch_size;
        let mut x = vec![0f32; n * self.cfg.hidden_size];
        for (t, kernel) in self.patch_embed.iter().enumerate() {
            // `[channel, time, y, x]` per patch.
            let slice: Vec<f32> = pixels
                .chunks_exact(area)
                .skip(t)
                .step_by(self.patch_embed.len())
                .flatten()
                .copied()
                .collect();
            add_in_place(&mut x, &kernel.apply(pass, &slice)?);
        }
        if let Some(bias) = &self.patch_bias {
            for row in x.chunks_exact_mut(bias.len()) {
                add_in_place(row, bias);
            }
        }
        Ok(x)
    }

    /// Map the final patch states to one text-width row per merged token.
    fn project(&self, pass: &Pass, mut x: Vec<f32>) -> Result<Vec<f32>, EngineError> {
        // Patches of one merged token are adjacent, so fusing them is a reshape.
        match &self.projector {
            Projector::Minimax { patch, fuse } => fuse.apply(pass, &patch.apply(pass, &x)?),
            Projector::Qwen { norm, fuse } => {
                norm.apply(&mut x);
                fuse.apply(pass, &x)
            }
            Projector::Glm {
                norm,
                merge,
                fc,
                post_norm,
                ffn,
            } => {
                norm.apply(&mut x);
                // The convolution kernel runs over the patches of a channel first.
                let hidden = self.cfg.hidden_size;
                let unit = merge.cols / hidden;
                let mut channels = vec![0f32; x.len()];
                for (to, from) in channels
                    .chunks_exact_mut(merge.cols)
                    .zip(x.chunks_exact(merge.cols))
                {
                    for (i, value) in to.iter_mut().enumerate() {
                        *value = from[i % unit * hidden + i / unit];
                    }
                }
                let mut merged = fc.apply(pass, &merge.apply(pass, &channels)?)?;
                post_norm.apply(&mut merged);
                map_in_place(&mut merged, gelu_exact);
                ffn.apply(pass, &merged)
            }
        }
    }
}

/// Add the learned position table, resized bilinearly so that the corners of
/// the image take the corners of the table.
fn add_positions(
    x: &mut [f32],
    table: &[f32],
    grid: usize,
    (gh, gw): (usize, usize),
    coords: &[(usize, usize)],
) {
    let hidden = x.len() / coords.len();
    let sample = |at: usize, len: usize| {
        let at = at as f32 * (grid - 1) as f32 / (len.max(2) - 1) as f32;
        let low = (at as usize).min(grid - 1);
        (low, (low + 1).min(grid - 1), at - low as f32)
    };
    for (row, &(y, x)) in x.chunks_exact_mut(hidden).zip(coords) {
        let (y0, y1, fy) = sample(y, gh);
        let (x0, x1, fx) = sample(x, gw);
        for (y, x, weight) in [
            (y0, x0, (1.0 - fy) * (1.0 - fx)),
            (y0, x1, (1.0 - fy) * fx),
            (y1, x0, fy * (1.0 - fx)),
            (y1, x1, fy * fx),
        ] {
            let entry = &table[(y * grid + x) * hidden..][..hidden];
            for (value, entry) in row.iter_mut().zip(entry) {
                *value += weight * entry;
            }
        }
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

/// Special tokens around and in place of an image.
#[derive(Debug, Clone, Copy)]
struct ImageTokens {
    start: &'static str,
    image: &'static str,
    end: &'static str,
}

impl ImageTokens {
    fn of(projector: &VisionProjector) -> Self {
        match projector {
            VisionProjector::Qwen3VlMerger => Self {
                start: "<|vision_start|>",
                image: "<|image_pad|>",
                end: "<|vision_end|>",
            },
            VisionProjector::Glm5V => Self {
                start: "<|begin_of_image|>",
                image: "<|image|>",
                end: "<|end_of_image|>",
            },
            _ => Self {
                start: MINIMAX_VISION_START_TOKEN,
                image: MINIMAX_IMAGE_TOKEN,
                end: MINIMAX_VISION_END_TOKEN,
            },
        }
    }
}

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
    /// Merged-token rows and columns per input image, in image order.
    pub grids: Vec<(usize, usize)>,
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

    /// Time, row and column of every prompt token for models with multimodal
    /// rotary positions, given the image token positions. Text counts up on all
    /// three axes; an image takes one step in time and spans its grid, and the
    /// text after it continues behind the longer side.
    pub fn rope_positions(&self, prompt_len: usize, images: &[usize]) -> Vec<[u32; 3]> {
        let mut out = Vec::with_capacity(prompt_len);
        let mut next = 0u32;
        let text_until = |out: &mut Vec<[u32; 3]>, end: usize, next: &mut u32| {
            while out.len() < end {
                out.push([*next; 3]);
                *next += 1;
            }
        };
        let mut first = 0;
        for &(rows, cols) in &self.grids {
            let Some(&start) = images.get(first) else {
                break;
            };
            text_until(&mut out, start, &mut next);
            for token in 0..rows * cols {
                let (row, col) = ((token / cols) as u32, (token % cols) as u32);
                out.push([next, next + row, next + col]);
            }
            next += rows.max(cols) as u32;
            first += rows * cols;
        }
        text_until(&mut out, prompt_len, &mut next);
        out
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
    tokens: ImageTokens,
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
        let tokens = ImageTokens::of(&tower.config().projector_type);
        let image_token_id = token_id(tokens.image)?;
        let vision_start_token_id = token_id(tokens.start)?;
        let vision_end_token_id = token_id(tokens.end)?;
        let summary = tower.summary(path);
        Ok(Self {
            tower: Arc::new(tower),
            summary,
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
            tokens,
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
        self.tokens.image
    }

    pub fn vision_start_token_text(&self) -> &'static str {
        self.tokens.start
    }

    pub fn vision_end_token_text(&self) -> &'static str {
        self.tokens.end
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
            out.push_str(self.tokens.start);
            for _ in 0..*count {
                out.push_str(self.tokens.image);
            }
            out.push_str(self.tokens.end);
        }
        out.push_str(parts[token_counts.len()]);
        Ok(out)
    }

    /// Decode, preprocess and encode one image; returns `(prepared, embeddings)`.
    pub fn encode_image(&self, bytes: &[u8]) -> Result<(PreparedImage, Vec<f32>), EngineError> {
        let image = decode_image(bytes)?;
        let prepared = preprocess_image(&image, self.tower.config())?;
        let embeddings = self.tower.encode(&prepared)?;
        Ok((prepared, embeddings))
    }

    /// Decode, preprocess and encode all images, concatenating their rows.
    pub fn prepare_images(&self, images: &[Vec<u8>]) -> Result<PreparedVisionBatch, EngineError> {
        let text_hidden = self.tower.layout().text_hidden_size;
        let mut token_counts = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len());
        let merge = self.tower.config().spatial_merge_size;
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
            grids.push((prepared.grid_thw.1 / merge, prepared.grid_thw.2 / merge));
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
            grids,
        })
    }
}
