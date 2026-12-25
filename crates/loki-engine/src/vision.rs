//! Vision tower execution for multimodal projection (`mmproj`) files.
//!
//! The tower computes on the processor, or its blocks on the GPU (`vision/gpu.rs`). It reads the memory-mapped `mmproj` GGUF tensors directly through
//! the shared quantized matrix-vector kernels (no full weight materialization)
//! and keeps per-request activations bounded. One Transformer implementation
//! serves all projectors; [`Projector`] holds what differs after the blocks:
//!
//! - `minimax_m3` (MiniMax-M3.1-Flash)
//! - `qwen3vl_merger` (Qwen4)
//! - `glm5v` (GLM-5.3-Flash)
//! - `mimovl` (MiMo-V2.6-Flash)
//! - `muse-glimmer` (Muse-Glimmer 1.5)
//! - `deepseek_v41` (DeepSeek-V4.1-Flash, from its own container)
//!
//! Other projectors are rejected with a clear error.

use std::cell::RefCell;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use loki_formats::{
    decode_image, preprocess_image, MmprojConfig, MmprojTensorLayout, PreparedImage,
    VisionAttention, VisionError, VisionProjector, VisionSummary,
};
use loki_gguf::quant::dequantize_row;
use loki_gguf::GgufFile;
use loki_tokenizer::Tokenizer;
use rayon::prelude::*;

use crate::chat::ChatMessage;
use crate::matmul::{products, Output};
use crate::EngineError;

#[cfg(feature = "gpu")]
mod gpu;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Activation {
    Gelu,
    /// An approximation that some models were trained with.
    GeluTanh,
}

impl Activation {
    fn apply(self, values: &mut [f32]) {
        match self {
            Self::Gelu => map_in_place(values, gelu_exact),
            Self::GeluTanh => map_in_place(values, gelu_tanh),
        }
    }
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

/// LayerNorm, or RMSNorm without `center`: towers that use it have no bias.
struct Norm {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    center: bool,
    eps: f32,
}

impl Norm {
    fn load(gguf: &GgufFile, name: &str, eps: f32) -> Result<Self, EngineError> {
        let bias = optional_vector(gguf, &format!("{name}.bias"))?;
        Ok(Self {
            weight: gguf.tensor_f32(&format!("{name}.weight"))?,
            center: bias.is_some(),
            bias,
            eps,
        })
    }

    /// Normalize every row of `x` in place.
    fn apply(&self, x: &mut [f32]) {
        x.par_chunks_exact_mut(self.weight.len()).for_each(|row| {
            let n = row.len() as f32;
            let mean = if self.center {
                row.iter().sum::<f32>() / n
            } else {
                0.0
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
        let block = (LINEAR_BLOCK_VALUES / self.cols).max(1);
        let mut out = pass.take(batch * self.rows);
        let to = Output {
            ptr: out.as_mut_ptr(),
            row_stride: 1,
            input_stride: self.rows,
        };
        weight
            .par_chunks(block * row_bytes)
            .enumerate()
            .try_for_each_init(
                || vec![0f32; block * self.cols],
                |decoded, (i, bytes)| -> Result<(), EngineError> {
                    let decoded = &mut decoded[..bytes.len() / row_bytes * self.cols];
                    for (row, bytes) in decoded
                        .chunks_exact_mut(self.cols)
                        .zip(bytes.chunks_exact(row_bytes))
                    {
                        dequantize_row(info.ty, bytes, row)?;
                    }
                    // SAFETY: `out` holds `batch` rows of `self.rows` values,
                    // and every task writes the columns of its own weight rows.
                    unsafe { products(decoded, x, self.cols, to.at(i * block, 0)) };
                    Ok(())
                },
            )?;
        if let Some(bias) = &self.bias {
            out.par_chunks_exact_mut(self.rows)
                .for_each(|row| add_in_place(row, bias));
        }
        Ok(out)
    }
}

/// Up projection, activation and down projection; with a gate, SwiGLU.
struct FeedForward {
    up: Linear,
    gate: Option<Linear>,
    down: Linear,
    activation: Activation,
    /// Limit on the gate and up activations.
    clamp: f32,
}

impl FeedForward {
    fn apply(&self, pass: &Pass, x: &[f32]) -> Result<Vec<f32>, EngineError> {
        let mut hidden = self.up.apply(pass, x)?;
        match &self.gate {
            None => self.activation.apply(&mut hidden),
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
    /// `kv` is the width of the keys and of the values.
    fn apply(&self, pass: &Pass, x: &[f32], kv: usize) -> Result<[Vec<f32>; 3], EngineError> {
        match self {
            Qkv::Split([q, k, v]) => Ok([q.apply(pass, x)?, k.apply(pass, x)?, v.apply(pass, x)?]),
            Qkv::Fused(qkv) => {
                let all = qkv.apply(pass, x)?;
                let queries = qkv.rows - 2 * kv;
                let part = |from: usize, width: usize| {
                    let mut out = pass.take(all.len() / qkv.rows * width);
                    out.par_chunks_exact_mut(width)
                        .zip(all.par_chunks_exact(qkv.rows))
                        .for_each(|(out, row)| out.copy_from_slice(&row[from..from + width]));
                    out
                };
                let parts = [part(0, queries), part(queries, kv), part(queries + kv, kv)];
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
    attention: VisionAttention,
    /// Score of a key without a value, per head.
    sinks: Option<Vec<f32>>,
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
        let head_dim = cfg.head_dim;
        // Position of a patch on every axis, frequencies per axis and groups.
        // MiniMax files keep the values of one axis together, and the first of
        // its three axes is time, which is 0 in images. Muse rotates neighbours,
        // counts from 1 and starts with the column. The other models rotate the
        // first half of a head, rows then columns, with the second half.
        type Axes = fn((usize, usize)) -> Vec<usize>;
        let (axes, freqs, groups): (Axes, _, _) = match cfg.projector_type {
            VisionProjector::MinimaxM3 => (|(row, col)| vec![0, row, col], head_dim / 3 / 2, 3),
            VisionProjector::MuseGlimmer => (
                |(row, col)| vec![col + 1, row + 1],
                head_dim / 4,
                head_dim / 2,
            ),
            _ => (|(row, col)| vec![row, col], head_dim / 4, 1),
        };
        let angles: Vec<f32> = coords
            .iter()
            .flat_map(|&at| axes(at))
            .flat_map(|at| {
                (0..freqs).map(move |i| at as f32 / cfg.rope_theta.powf(i as f32 / freqs as f32))
            })
            .collect();
        Self {
            groups,
            pairs: angles.len() / coords.len() / groups,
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

/// Queries of one head that a task handles at a time.
const ATTENTION_QUERIES: usize = 48;

/// Patches in the order of an attention pattern, in which every patch attends to
/// a range of places.
struct Reach {
    /// Patch at every place.
    order: Vec<usize>,
    /// Places that the patch at a place attends to.
    ranges: Vec<Range<usize>>,
}

impl Reach {
    /// `None` if every patch attends to every patch.
    fn new(attention: VisionAttention, coords: &[(usize, usize)], merge: usize) -> Option<Self> {
        let n = coords.len();
        let mut order: Vec<usize> = (0..n).collect();
        let near = |by: usize| {
            (0..n)
                .map(|p| p.saturating_sub(by)..(p + by + 1).min(n))
                .collect()
        };
        let ranges = match attention {
            VisionAttention::Full => return None,
            VisionAttention::Rows(by) => near(by),
            VisionAttention::Columns(by) => {
                // The sort is stable, so patches of a merged token stay together.
                order.sort_by_key(|&p| (coords[p].1 / merge, coords[p].0 / merge));
                near(by)
            }
            VisionAttention::Window(side) => {
                let window = |p: usize| (coords[p].0 / side, coords[p].1 / side);
                order.sort_by_key(|&p| window(p));
                let mut ranges: Vec<Range<usize>> = Vec::with_capacity(n);
                for group in order.chunk_by(|&a, &b| window(a) == window(b)) {
                    let first = ranges.len();
                    ranges.resize(first + group.len(), first..first + group.len());
                }
                ranges
            }
        };
        let limited = ranges.iter().any(|range| *range != (0..n));
        limited.then_some(Self { order, ranges })
    }
}

/// Heads of queries, heads of keys and values, and their size.
#[derive(Clone, Copy)]
struct Heads {
    queries: usize,
    kv: usize,
    dim: usize,
}

/// Every patch attends to the patches in its `reach`, or to all.
fn attention(
    pass: &Pass,
    [q, k, v]: [&[f32]; 3],
    heads: Heads,
    reach: Option<&Reach>,
    sinks: Option<&[f32]>,
) -> Vec<f32> {
    let dim = heads.dim;
    let width = heads.queries * dim;
    let n = q.len() / width;
    let patch = |place: usize| reach.map_or(place, |reach| reach.order[place]);
    // One matrix per head: queries and keys by patch, values by dimension.
    let split = |x: &[f32], by_patch: bool| {
        let width = x.len() / n;
        let mut out = pass.take(x.len());
        out.par_chunks_exact_mut(n * dim)
            .enumerate()
            .for_each(|(head, out)| {
                for p in 0..n {
                    let row = &x[patch(p) * width + head * dim..][..dim];
                    for (d, value) in row.iter().enumerate() {
                        out[if by_patch { p * dim + d } else { d * n + p }] = *value;
                    }
                }
            });
        out
    };
    let (queries, keys, values) = (split(q, true), split(k, true), split(v, false));
    let scale = 1.0 / (dim as f32).sqrt();
    let mut out = pass.take(q.len());
    let to = Output {
        ptr: out.as_mut_ptr(),
        row_stride: 1,
        input_stride: width,
    };
    let tasks_per_head = n.div_ceil(ATTENTION_QUERIES);
    (0..heads.queries * tasks_per_head)
        .into_par_iter()
        .for_each_init(
            || (vec![0f32; ATTENTION_QUERIES * n], Vec::new()),
            |(scores, near_values), task| {
                let (head, first) = (task / tasks_per_head, task % tasks_per_head);
                let first = first * ATTENTION_QUERIES;
                let last = (first + ATTENTION_QUERIES).min(n);
                let of_head = |head: usize| head * n * dim..(head + 1) * n * dim;
                let kv_head = head * heads.kv / heads.queries;
                let queries = &queries[of_head(head)][first * dim..last * dim];
                let keys = &keys[of_head(kv_head)];
                let mut values = &values[of_head(kv_head)];
                // Keys that any query of this task attends to.
                let near = match reach {
                    None => 0..n,
                    Some(reach) => {
                        let ranges = &reach.ranges[first..last];
                        let start = ranges.iter().map(|r| r.start).min().unwrap_or(0);
                        start..ranges.iter().map(|r| r.end).max().unwrap_or(n)
                    }
                };
                if near.len() < n {
                    near_values.clear();
                    for row in values.chunks_exact(n) {
                        near_values.extend_from_slice(&row[near.clone()]);
                    }
                    values = near_values;
                }
                let scores = &mut scores[..(last - first) * near.len()];
                let score = Output {
                    ptr: scores.as_mut_ptr(),
                    row_stride: 1,
                    input_stride: near.len(),
                };
                // SAFETY: `scores` holds a value per key and query of this task.
                unsafe { products(&keys[near.start * dim..near.end * dim], queries, dim, score) };
                let sink = sinks.map(|sinks| sinks[head]);
                for (query, scores) in scores.chunks_exact_mut(near.len()).enumerate() {
                    let allowed = match reach {
                        None => 0..n,
                        Some(reach) => {
                            let range = &reach.ranges[first + query];
                            range.start - near.start..range.end - near.start
                        }
                    };
                    scores[..allowed.start].fill(0.0);
                    scores[allowed.end..].fill(0.0);
                    softmax(&mut scores[allowed], scale, sink);
                }
                // SAFETY: `out` holds `width` values per query, and every task
                // writes the part of its head in the rows of its queries.
                unsafe { products(values, scores, near.len(), to.at(head * dim, first)) };
            },
        );
    if let Some(reach) = reach {
        let mut by_patch = pass.take(out.len());
        for (&patch, row) in reach.order.iter().zip(out.chunks_exact(width)) {
            by_patch[patch * width..][..width].copy_from_slice(row);
        }
        pass.give(std::mem::replace(&mut out, by_patch));
    }
    for buffer in [queries, keys, values] {
        pass.give(buffer);
    }
    out
}

/// Softmax of `scores * scale`. A `sink` takes its share without a value.
fn softmax(scores: &mut [f32], scale: f32, sink: Option<f32>) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max) * scale;
    let max = max.max(sink.unwrap_or(f32::NEG_INFINITY));
    let mut sum = sink.map_or(0.0, |sink| (sink - max).exp());
    for score in scores.iter_mut() {
        *score = (*score * scale - max).exp();
        sum += *score;
    }
    let inv = 1.0 / sum;
    scores.iter_mut().for_each(|score| *score *= inv);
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
    /// Normalize, then fuse merged patches by channel with three matrices.
    Muse {
        norm: Norm,
        fuse: FeedForward,
        out: Linear,
    },
    /// Normalize, then fuse squares of patches by channel. Learned rows stand
    /// before the image, after each of its rows and after the image.
    DeepSeek {
        norm: Norm,
        fuse: FeedForward,
        start: Vec<f32>,
        newline: Vec<f32>,
        end: Vec<f32>,
    },
}

/// Vision tower bound to a mapped `mmproj` GGUF.
pub struct VisionTower {
    gguf: GgufFile,
    cfg: MmprojConfig,
    layout: MmprojTensorLayout,
    /// One kernel per temporal slice, or their sum.
    patch_embed: Vec<Linear>,
    patch_bias: Option<Vec<f32>>,
    /// Learned position table `[grid * grid, hidden]`.
    positions: Option<Vec<f32>>,
    pre_norm: Option<Norm>,
    blocks: Vec<Block>,
    projector: Projector,
    /// Router bias of the text model for image tokens, `[layer, expert]`.
    router_bias: Vec<f32>,
    #[cfg(feature = "gpu")]
    gpu: Mutex<Gpu>,
}

/// Where the blocks compute.
#[cfg(feature = "gpu")]
#[derive(Default)]
enum Gpu {
    /// On the processor.
    #[default]
    Unused,
    /// On the GPU, which is opened for the first image.
    Wanted,
    Open(Arc<gpu::GpuEncoder>),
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
        let deepseek = cfg.projector_type == VisionProjector::DeepSeekV41;
        let frames = if deepseek { 1 } else { 2 };
        if cfg.temporal_patch_size != frames {
            return unsupported(format!(
                "vision: the tower requires temporal_patch_size {frames}, got {}",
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
        let head_dim = cfg.head_dim;
        let minimax = cfg.projector_type == VisionProjector::MinimaxM3;
        let muse = cfg.projector_type == VisionProjector::MuseGlimmer;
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
            VisionProjector::Qwen3VlMerger => Activation::GeluTanh,
            _ => Activation::Gelu,
        };
        let glm = cfg.projector_type == VisionProjector::Glm5V;
        let gated = glm || deepseek || cfg.projector_type == VisionProjector::MimoVl;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for layer in 0..cfg.num_hidden_layers {
            let name = |part: &str| format!("v.blk.{layer}.{part}");
            blocks.push(Block {
                ln1: norm(&name("ln1"))?,
                qkv: if minimax || muse {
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
                    gated.then(|| name("ffn_gate")).as_deref(),
                    &name("ffn_down"),
                    activation,
                )?,
                attention: cfg.attention[layer],
                sinks: optional_vector(&gguf, &name("attn_sinks"))?,
            });
        }
        let projector = match cfg.projector_type {
            VisionProjector::Qwen3VlMerger => Projector::Qwen {
                norm: norm("v.post_ln")?,
                fuse: feed_forward("mm.0", None, "mm.2", Activation::Gelu)?,
            },
            VisionProjector::Glm5V => Projector::Glm {
                norm: norm("v.post_ln")?,
                merge: linear("mm.patch_merger")?,
                fc: linear("mm.model.fc")?,
                post_norm: Norm::load(&gguf, "mm.post_norm", 1e-5)?,
                ffn: feed_forward("mm.up", Some("mm.gate"), "mm.down", Activation::Gelu)?,
            },
            VisionProjector::MimoVl => Projector::Qwen {
                norm: Norm {
                    center: true,
                    ..Norm::load(&gguf, "v.post_ln", 1e-6)?
                },
                fuse: feed_forward("mm.0", None, "mm.2", Activation::Gelu)?,
            },
            VisionProjector::MuseGlimmer => Projector::Muse {
                norm: norm("v.post_ln")?,
                fuse: feed_forward("mm.0", None, "mm.1", Activation::Gelu)?,
                out: linear("mm.2")?,
            },
            VisionProjector::DeepSeekV41 => Projector::DeepSeek {
                norm: norm("v.post_ln")?,
                fuse: feed_forward("mm.0", None, "mm.2", Activation::Gelu)?,
                start: gguf.tensor_f32("mm.image_start")?,
                newline: gguf.tensor_f32("mm.image_newline")?,
                end: gguf.tensor_f32("mm.image_end")?,
            },
            _ => Projector::Minimax {
                patch: feed_forward("mm.1", None, "mm.2", Activation::Gelu)?,
                fuse: feed_forward("mm.merger.fc1", None, "mm.merger.fc2", Activation::Gelu)?,
            },
        };
        let kernel = |suffix: &str| {
            // The bias belongs to the sum of both kernels.
            Linear::load_tensor(&gguf, format!("v.patch_embd.weight{suffix}"), "")
        };
        let mut patch_embed = vec![kernel("")?];
        if gguf.tensor("v.patch_embd.weight.1").is_some() {
            patch_embed.push(kernel(".1")?);
        }
        Ok(Self {
            patch_embed,
            patch_bias: optional_vector(&gguf, "v.patch_embd.bias")?,
            positions: optional_vector(&gguf, "v.position_embd.weight")?,
            pre_norm: if minimax || muse {
                Some(norm("v.pre_ln")?)
            } else {
                None
            },
            blocks,
            projector,
            router_bias: optional_vector(&gguf, "mm.router_bias")?.unwrap_or_default(),
            #[cfg(feature = "gpu")]
            gpu: Mutex::default(),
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

    /// Router bias `[layer, expert]` that replaces the one of the text model for
    /// image tokens. Empty if they use the same.
    pub fn router_bias(&self) -> &[f32] {
        &self.router_bias
    }

    /// Compute the blocks on the GPU from now on. The processor takes over if it fails.
    #[cfg(feature = "gpu")]
    pub fn use_gpu(&self) {
        *self.gpu.lock().unwrap_or_else(|e| e.into_inner()) = Gpu::Wanted;
    }

    /// Video memory that the largest image takes on the GPU.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_bytes(&self) -> u64 {
        let pixels = self.cfg.image_max_pixels.min(self.cfg.pixel_limit);
        let patches = pixels as usize / (self.cfg.patch_size * self.cfg.patch_size);
        gpu::bytes(&self.gguf, &self.blocks, self.heads(), patches)
    }

    /// If the blocks compute on the GPU. Not known before the first image.
    #[cfg(feature = "gpu")]
    pub fn is_on_gpu(&self) -> bool {
        matches!(
            *self.gpu.lock().unwrap_or_else(|e| e.into_inner()),
            Gpu::Open(_)
        )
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
        let merge = self.cfg.patch_block();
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
        // Patches come in squares that are merged later, or row by row.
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
        if let Some(table) = &self.positions {
            let corners = self.cfg.projector_type != VisionProjector::MuseGlimmer;
            let grid = self.cfg.position_grid;
            add_positions(&mut x, table, grid, (gh, gw), &coords, corners);
        }
        if let Some(norm) = &self.pre_norm {
            norm.apply(&mut x);
        }
        let heads = self.heads();
        let rotary = Rotary::new(&self.cfg, &coords);
        let mut reaches: Vec<(VisionAttention, Option<Reach>)> = Vec::new();
        for &attention in &self.cfg.attention {
            if reaches.iter().all(|(known, _)| *known != attention) {
                reaches.push((attention, Reach::new(attention, &coords, merge)));
            }
        }
        #[cfg(feature = "gpu")]
        if self.run_on_gpu(&mut x, heads, &rotary, &reaches) {
            return self.project(pass, x, gw);
        }
        self.run_blocks(pass, &mut x, heads, &rotary, &reaches)?;
        self.project(pass, x, gw)
    }

    fn heads(&self) -> Heads {
        Heads {
            queries: self.cfg.num_attention_heads,
            kv: self.cfg.num_kv_heads,
            dim: self.cfg.head_dim,
        }
    }

    /// The blocks on the GPU, if it is wanted and works. Otherwise `x` stays as it was.
    #[cfg(feature = "gpu")]
    fn run_on_gpu(
        &self,
        x: &mut [f32],
        heads: Heads,
        rotary: &Rotary,
        reaches: &[(VisionAttention, Option<Reach>)],
    ) -> bool {
        let state = || self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        let mut run = || -> Result<bool, EngineError> {
            let encoder = {
                let mut state = state();
                if matches!(*state, Gpu::Wanted) {
                    *state = Gpu::Open(Arc::new(gpu::GpuEncoder::open()?));
                }
                match &*state {
                    Gpu::Open(encoder) => Arc::clone(encoder),
                    _ => return Ok(false),
                }
            };
            let pattern = |block: &Block| {
                let mut known = reaches.iter();
                known.position(|(attention, _)| *attention == block.attention)
            };
            let patterns: Vec<usize> = self.blocks.iter().filter_map(pattern).collect();
            let reaches: Vec<Option<&Reach>> = reaches.iter().map(|(_, r)| r.as_ref()).collect();
            let patterns = (&patterns[..], &reaches[..]);
            encoder.run(&self.gguf, &self.blocks, x, heads, rotary, patterns)?;
            Ok(true)
        };
        run().unwrap_or_else(|error| {
            eprintln!("loki: images are read on the processor, which is slower: {error}");
            *state() = Gpu::Unused;
            false
        })
    }

    fn run_blocks(
        &self,
        pass: &Pass,
        x: &mut [f32],
        heads: Heads,
        rotary: &Rotary,
        reaches: &[(VisionAttention, Option<Reach>)],
    ) -> Result<(), EngineError> {
        let (q_width, kv_width) = (heads.queries * heads.dim, heads.kv * heads.dim);
        for block in &self.blocks {
            let mut h = pass.take(x.len());
            h.copy_from_slice(x);
            block.ln1.apply(&mut h);
            let [mut q, mut k, v] = block.qkv.apply(pass, &h, kv_width)?;
            if let Some((q_norm, k_norm)) = &block.qk_norm {
                q_norm.apply(&mut q);
                k_norm.apply(&mut k);
            }
            rotary.apply(&mut q, q_width, heads.dim);
            rotary.apply(&mut k, kv_width, heads.dim);
            let reach = reaches
                .iter()
                .find(|(attention, _)| *attention == block.attention)
                .and_then(|(_, reach)| reach.as_ref());
            let mixed = attention(pass, [&q, &k, &v], heads, reach, block.sinks.as_deref());
            let attended = block.out.apply(pass, &mixed)?;
            add_in_place(x, &attended);
            h.copy_from_slice(x);
            block.ln2.apply(&mut h);
            let fed = block.ffn.apply(pass, &h)?;
            add_in_place(x, &fed);
            for buffer in [h, q, k, v, mixed, attended, fed] {
                pass.give(buffer);
            }
        }
        Ok(())
    }

    /// Convolution over patch and time. Both temporal slices of an image are the
    /// same, so the sum of the kernels takes the first one.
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
                .step_by(self.cfg.temporal_patch_size)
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

    /// Map the final patch states to one text-width row per prompt token. `gw`
    /// is the width of the image in patches.
    fn project(&self, pass: &Pass, mut x: Vec<f32>, gw: usize) -> Result<Vec<f32>, EngineError> {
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
                let channels = self.patches_by_channel(&x, merge.cols);
                let mut merged = fc.apply(pass, &merge.apply(pass, &channels)?)?;
                post_norm.apply(&mut merged);
                Activation::Gelu.apply(&mut merged);
                ffn.apply(pass, &merged)
            }
            Projector::Muse { norm, fuse, out } => {
                norm.apply(&mut x);
                let channels = self.patches_by_channel(&x, fuse.up.cols);
                let mut merged = fuse.apply(pass, &channels)?;
                Activation::Gelu.apply(&mut merged);
                out.apply(pass, &merged)
            }
            Projector::DeepSeek {
                norm,
                fuse,
                start,
                newline,
                end,
            } => {
                norm.apply(&mut x);
                let squares = self.patch_squares(&x, gw);
                let merged = fuse.apply(pass, &self.patches_by_channel(&squares, fuse.up.cols))?;
                let row = gw.div_ceil(self.cfg.spatial_merge_size) * start.len();
                let mut out = start.clone();
                for row in merged.chunks_exact(row) {
                    out.extend_from_slice(row);
                    out.extend_from_slice(newline);
                }
                out.extend_from_slice(end);
                Ok(out)
            }
        }
    }

    /// Patches given row by row in the order of the squares that become one
    /// token. Squares that reach over the edge of the image end in zeros.
    fn patch_squares(&self, x: &[f32], gw: usize) -> Vec<f32> {
        let (hidden, side) = (self.cfg.hidden_size, self.cfg.spatial_merge_size);
        let gh = x.len() / hidden / gw;
        let cols = gw.div_ceil(side);
        let mut out = vec![0f32; gh.div_ceil(side) * cols * side * side * hidden];
        for (p, patch) in x.chunks_exact(hidden).enumerate() {
            let (row, col) = (p / gw, p % gw);
            let square = row / side * cols + col / side;
            let at = square * side * side + row % side * side + col % side;
            out[at * hidden..][..hidden].copy_from_slice(patch);
        }
        out
    }

    /// Rows of `width` values, one per merged token, with the values of its
    /// patches side by side for every channel.
    fn patches_by_channel(&self, x: &[f32], width: usize) -> Vec<f32> {
        let hidden = self.cfg.hidden_size;
        let unit = width / hidden;
        let mut out = vec![0f32; x.len()];
        for (to, from) in out.chunks_exact_mut(width).zip(x.chunks_exact(width)) {
            for (i, value) in to.iter_mut().enumerate() {
                *value = from[i % unit * hidden + i / unit];
            }
        }
        out
    }
}

/// Add the learned position table, resized bilinearly. With `corners` the corners
/// of the image take the corners of the table, otherwise both have the same edges.
fn add_positions(
    x: &mut [f32],
    table: &[f32],
    grid: usize,
    (gh, gw): (usize, usize),
    coords: &[(usize, usize)],
    corners: bool,
) {
    let hidden = x.len() / coords.len();
    let sample = |at: usize, len: usize| {
        let at = if corners {
            at as f32 * (grid - 1) as f32 / (len.max(2) - 1) as f32
        } else {
            ((at as f32 + 0.5) * grid as f32 / len as f32 - 0.5).max(0.0)
        };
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
/// DeepSeek-V4.1 token at every position of an image.
pub const DEEPSEEK_IMAGE_TOKEN: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";
/// MiniMax-M3 image token id in the real vocabulary.
pub const MINIMAX_IMAGE_TOKEN_ID: u32 = 200_025;

/// Special tokens around and in place of an image.
#[derive(Debug, Clone, Copy)]
struct ImageTokens {
    image: &'static str,
    /// Tokens before and after the image, if it has any.
    around: Option<(&'static str, &'static str)>,
}

impl ImageTokens {
    fn of(projector: &VisionProjector) -> Self {
        let (image, start, end) = match projector {
            VisionProjector::Qwen3VlMerger | VisionProjector::MimoVl => {
                ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>")
            }
            VisionProjector::Glm5V => ("<|image|>", "<|begin_of_image|>", "<|end_of_image|>"),
            VisionProjector::MuseGlimmer => ("<|patch|>", "<|image_start|>", "<|image_end|>"),
            // The rows around the image come from the tower.
            VisionProjector::DeepSeekV41 => {
                return Self {
                    image: DEEPSEEK_IMAGE_TOKEN,
                    around: None,
                }
            }
            _ => (
                MINIMAX_IMAGE_TOKEN,
                MINIMAX_VISION_START_TOKEN,
                MINIMAX_VISION_END_TOKEN,
            ),
        };
        Self {
            image,
            around: Some((start, end)),
        }
    }
}

/// Prepared image embeddings ready to inject at prompt image-token positions.
#[derive(Debug, Clone)]
pub struct PreparedVisionBatch {
    pub image_token_id: u32,
    /// Tokens before and after every image, if the model has them.
    pub around_token_ids: Option<(u32, u32)>,
    pub text_hidden: usize,
    /// Number of image tokens (rows in `embeddings`).
    pub rows: usize,
    /// Row-major `[rows, text_hidden]` projected embeddings, in image order.
    pub embeddings: Vec<f32>,
    /// Merged-token count per input image, in image order.
    pub token_counts: Vec<usize>,
    /// Merged-token rows and columns per input image, in image order.
    pub grids: Vec<(usize, usize)>,
    /// See [`VisionTower::router_bias`].
    pub router_bias: Vec<f32>,
    /// For each input image a number that stands for what the model sees of it.
    pub names: Vec<u64>,
}

/// An image token that a cache knows by its image has this bit. No vocabulary is that large.
pub(crate) const IMAGE_NAME: u32 = 1 << 31;

/// A number for the rows of an image. Other rows have another one, by all odds.
fn name_of(rows: &[f32]) -> u64 {
    rows.iter().fold(rows.len() as u64, |name, value| {
        let mixed = (name ^ u64::from(value.to_bits())).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed ^ (mixed >> 29)
    })
}

impl PreparedVisionBatch {
    /// The prompt for a cache. All image tokens are the same to the tokenizer, but what the
    /// model makes of them depends on the image, so here each one is named after its image
    /// and its place in it. `images` are the positions of the image tokens.
    pub(crate) fn named(&self, prompt_ids: &[u32], images: &[usize]) -> Vec<u32> {
        let mut ids = prompt_ids.to_vec();
        let places = self.token_counts.iter().zip(&self.names);
        let places = places.flat_map(|(&count, &name)| (0..count as u64).map(move |at| (name, at)));
        for (&position, (name, at)) in images.iter().zip(places) {
            let mixed = (name ^ at).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            ids[position] = IMAGE_NAME | (mixed >> 33) as u32;
        }
        ids
    }

    /// Map prompt token ids to the sorted absolute positions of image tokens
    /// and validate the marker/feature counts.
    pub fn image_positions(&self, prompt_ids: &[u32]) -> Result<Vec<usize>, EngineError> {
        let mut positions = Vec::with_capacity(self.rows);
        let mut starts = 0usize;
        let mut ends = 0usize;
        for (idx, &id) in prompt_ids.iter().enumerate() {
            if id == self.image_token_id {
                positions.push(idx);
            } else if let Some((start, end)) = self.around_token_ids {
                starts += usize::from(id == start);
                ends += usize::from(id == end);
            }
        }
        if positions.len() != self.rows {
            return Err(inference(format!(
                "vision: prompt has {} image token(s) but images produced {} merged token(s); ensure one '{IMAGE_PLACEHOLDER}' placeholder per image",
                positions.len(),
                self.rows
            )));
        }
        let images = self.token_counts.len();
        if self.around_token_ids.is_some() && (starts != images || ends != images) {
            return Err(inference(format!(
                "vision: prompt has {starts} vision-start and {ends} vision-end tokens, expected {images} images"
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

fn blank_lines_around_images(content: &str) -> String {
    let mut parts = Vec::new();
    for (i, text) in content.split(IMAGE_PLACEHOLDER).enumerate() {
        if i > 0 {
            parts.push(IMAGE_PLACEHOLDER);
        }
        if !text.is_empty() {
            parts.push(text);
        }
    }
    parts.join("\n\n")
}

/// Engine-held vision runtime: the loaded tower plus the model's image-token
/// contract.
pub struct VisionRuntime {
    tower: Arc<VisionTower>,
    summary: VisionSummary,
    image_token_id: u32,
    around_token_ids: Option<(u32, u32)>,
    tokens: ImageTokens,
    recent: Mutex<RecentImages>,
}

/// An encoded image: merged-token rows and columns, and one embedding per token.
struct EncodedImage {
    grid: (usize, usize),
    tokens: usize,
    embeddings: Vec<f32>,
    /// See [`PreparedVisionBatch::names`].
    name: u64,
}

/// The images encoded last, newest at the end. A chat sends its images again
/// with every message, and encoding one takes seconds.
#[derive(Default)]
struct RecentImages(Vec<(Vec<u8>, Arc<EncodedImage>)>);

impl RecentImages {
    const MAX_BYTES: usize = 256 << 20;

    fn get(&mut self, bytes: &[u8]) -> Option<Arc<EncodedImage>> {
        let at = self.0.iter().position(|(known, _)| known == bytes)?;
        let entry = self.0.remove(at);
        let encoded = Arc::clone(&entry.1);
        self.0.push(entry);
        Some(encoded)
    }

    fn insert(&mut self, bytes: &[u8], encoded: Arc<EncodedImage>) {
        self.0.push((bytes.to_vec(), encoded));
        let size = |(bytes, encoded): &(Vec<u8>, Arc<EncodedImage>)| {
            bytes.len() + encoded.embeddings.len() * size_of::<f32>()
        };
        let mut total: usize = self.0.iter().map(size).sum();
        while total > Self::MAX_BYTES {
            total -= size(&self.0.remove(0));
        }
    }
}

impl VisionRuntime {
    /// Open and validate an `mmproj` for a text model of `text_hidden` width.
    pub fn open(
        path: &Path,
        text_hidden: usize,
        tokenizer: &Tokenizer,
        max_pixels: Option<u64>,
    ) -> Result<Self, EngineError> {
        let mut tower = VisionTower::open(path)?;
        if let Some(max_pixels) = max_pixels {
            tower.cfg.pixel_limit = max_pixels;
        }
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
        let around_token_ids = match tokens.around {
            Some((start, end)) => Some((token_id(start)?, token_id(end)?)),
            None => None,
        };
        let summary = tower.summary(path);
        Ok(Self {
            tower: Arc::new(tower),
            summary,
            image_token_id,
            around_token_ids,
            tokens,
            recent: Mutex::default(),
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

    /// Count placeholders in prompt text.
    pub fn placeholder_count(prompt: &str) -> usize {
        prompt.matches(IMAGE_PLACEHOLDER).count()
    }

    /// The messages in the layout that the model expects, if that is not theirs:
    /// DeepSeek separates images from the text around them with blank lines.
    pub fn separate_images(&self, messages: &[ChatMessage]) -> Option<Vec<ChatMessage>> {
        let deepseek = self.tower.config().projector_type == VisionProjector::DeepSeekV41;
        let has_image = |m: &ChatMessage| m.content.contains(IMAGE_PLACEHOLDER);
        if !deepseek || !messages.iter().any(has_image) {
            return None;
        }
        let mut messages = messages.to_vec();
        for message in messages.iter_mut().filter(|m| has_image(m)) {
            message.content = blank_lines_around_images(&message.content);
        }
        Some(messages)
    }

    /// Expand each `U+FFFC` placeholder in `prompt` into the required number of
    /// image tokens, between the start and end tokens of the model if it has
    /// them. `token_counts` has one count per image in order.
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
        let (start, end) = self.tokens.around.unwrap_or_default();
        for (i, count) in token_counts.iter().enumerate() {
            out.push_str(parts[i]);
            out.push_str(start);
            out.push_str(&self.tokens.image.repeat(*count));
            out.push_str(end);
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

    fn encode_or_recall(&self, bytes: &[u8]) -> Result<Arc<EncodedImage>, EngineError> {
        let recent = || self.recent.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(encoded) = recent().get(bytes) {
            return Ok(encoded);
        }
        let (prepared, embeddings) = self.encode_image(bytes)?;
        let text_hidden = self.tower.layout().text_hidden_size;
        if embeddings.len() != prepared.merged_tokens * text_hidden {
            return Err(inference(format!(
                "tower returned {} values, expected {} rows * {text_hidden}",
                embeddings.len(),
                prepared.merged_tokens
            )));
        }
        let merge = self.tower.config().spatial_merge_size;
        let encoded = Arc::new(EncodedImage {
            grid: (prepared.grid_thw.1 / merge, prepared.grid_thw.2 / merge),
            tokens: prepared.merged_tokens,
            name: name_of(&embeddings),
            embeddings,
        });
        recent().insert(bytes, Arc::clone(&encoded));
        Ok(encoded)
    }

    /// Decode, preprocess and encode all images, concatenating their rows.
    /// Returns `None` once `cancelled` does so between two images.
    pub fn prepare_images(
        &self,
        images: &[Vec<u8>],
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<PreparedVisionBatch>, EngineError> {
        let text_hidden = self.tower.layout().text_hidden_size;
        let mut token_counts = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len());
        let mut names = Vec::with_capacity(images.len());
        let mut rows = 0usize;
        let mut embeddings = Vec::new();
        for (idx, bytes) in images.iter().enumerate() {
            if cancelled() {
                return Ok(None);
            }
            let encoded = self
                .encode_or_recall(bytes)
                .map_err(|e| EngineError::Inference(format!("vision image {}: {e}", idx + 1)))?;
            token_counts.push(encoded.tokens);
            grids.push(encoded.grid);
            names.push(encoded.name);
            rows = rows
                .checked_add(encoded.tokens)
                .ok_or_else(|| inference("vision: merged token count overflow"))?;
            embeddings.extend_from_slice(&encoded.embeddings);
        }
        Ok(Some(PreparedVisionBatch {
            image_token_id: self.image_token_id,
            around_token_ids: self.around_token_ids,
            text_hidden,
            rows,
            embeddings,
            token_counts,
            grids,
            router_bias: self.tower.router_bias().to_vec(),
            names,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_images_forget_the_oldest_first() {
        let image = |mib: usize| {
            Arc::new(EncodedImage {
                grid: (1, 1),
                tokens: 1,
                embeddings: vec![0.0; (mib << 20) / 4],
                name: 0,
            })
        };
        let mut recent = RecentImages::default();
        recent.insert(b"a", image(100));
        recent.insert(b"b", image(100));
        assert!(recent.get(b"a").is_some(), "a is now the newest");
        recent.insert(b"c", image(100));
        assert!(recent.get(b"b").is_none());
        assert!(recent.get(b"a").is_some() && recent.get(b"c").is_some());
        recent.insert(b"d", image(300));
        assert!(recent.0.is_empty(), "too large to keep");
    }

    #[test]
    fn a_cache_tells_images_apart() {
        let batch = |values: &[f32]| PreparedVisionBatch {
            image_token_id: 7,
            around_token_ids: None,
            text_hidden: 1,
            rows: 3,
            embeddings: Vec::new(),
            token_counts: vec![1, 2],
            grids: vec![(1, 1), (1, 2)],
            router_bias: Vec::new(),
            names: values.iter().map(|value| name_of(&[*value, 1.0])).collect(),
        };
        let prompt = [1, 7, 2, 7, 7, 3];
        let named = |values: &[f32]| batch(values).named(&prompt, &[1, 3, 4]);
        let ids = named(&[0.5, 0.25]);
        assert_eq!([ids[0], ids[2], ids[5]], [1, 2, 3]);
        assert!([ids[1], ids[3], ids[4]]
            .iter()
            .all(|id| id & IMAGE_NAME != 0));
        assert_ne!(ids[3], ids[4]);
        assert_eq!(
            named(&[0.5, 0.25]),
            ids,
            "the same images have the same names"
        );
        let other = named(&[0.5, 0.75]);
        assert_eq!(other[..3], ids[..3]);
        assert!(other[3] != ids[3] && other[4] != ids[4]);
        assert_ne!(name_of(&[1.0, 2.0]), name_of(&[2.0, 1.0]));
        assert_ne!(name_of(&[0.0]), name_of(&[0.0, 0.0]));
    }

    #[test]
    fn blank_lines_separate_images_from_text() {
        let image = IMAGE_PLACEHOLDER;
        for (content, expected) in [
            (
                format!("{image}What is it?"),
                format!("{image}\n\nWhat is it?"),
            ),
            (
                format!("One:{image}{image}Two"),
                format!("One:\n\n{image}\n\n{image}\n\nTwo"),
            ),
            (image.to_string(), image.to_string()),
        ] {
            assert_eq!(blank_lines_around_images(&content), expected);
        }
    }

    #[test]
    fn images_without_start_and_end_tokens_have_positions() {
        let mut batch = PreparedVisionBatch {
            image_token_id: 7,
            around_token_ids: None,
            text_hidden: 1,
            rows: 3,
            embeddings: vec![0.0; 3],
            token_counts: vec![3],
            grids: vec![(1, 1)],
            router_bias: Vec::new(),
            names: vec![name_of(&[1.0, 2.0, 3.0])],
        };
        assert_eq!(batch.image_positions(&[1, 7, 7, 7, 2]).unwrap(), [1, 2, 3]);
        assert!(batch.image_positions(&[1, 7, 7, 2]).is_err());
        batch.around_token_ids = Some((1, 2));
        assert_eq!(batch.image_positions(&[1, 7, 7, 7, 2]).unwrap(), [1, 2, 3]);
        assert!(batch.image_positions(&[7, 7, 7, 2]).is_err());
    }
}
