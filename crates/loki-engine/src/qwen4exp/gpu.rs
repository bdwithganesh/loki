//! wgpu/WGSL GPU/hybrid execution for Qwen4-35B-A3B (`qwen4exp`).
//!
//! Coverage (honest hybrid, see `docs/QWEN4EXP_GPU.md`):
//! - On the GPU: token embedding lookup, all dense Q8_0/F32 projections
//!   (hyper-connection down/up/inject, GDN qkv/beta/alpha/out, QSA q/k/v/out,
//!   indexer q/k projections, PLE key/value projections, shared expert,
//!   router logits and the output head), RMS/L2 norms, partial RoPE,
//!   hyper-connection mixing/write, GDN depthwise convolution and gated
//!   delta-rule recurrence, QSA attention and indexer scoring/pooling/top-k
//!   block selection/attended-position construction, router softmax/top-k
//!   selection and weight renormalization, batched dense GEMMs and batched
//!   chunk kernels for prompt prefill, PLE gating/convolution/injection,
//!   SiLU/gating/epilogues, and routed MoE experts through VRAM-cached raw
//!   Q4_K/Q5_K/Q6_K/Q8_0/F32 weights.
//! - On the CPU (host orchestrated): the 14 GiB PLE n-gram table row gather
//!   (`lookup_rows` on the mmap), n-gram id hashing and the final logits
//!   readback.
//!
//! The routed experts do not fit into VRAM together. When the adapter can bind
//! host-visible memory and all experts fit into RAM, they are copied there and
//! the GPU manages its VRAM slots itself: compute shaders look the routes up,
//! fetch missing experts over PCIe and pick the victims, so a token needs a
//! single submission, and so does a pass that also verifies a guess of the draft
//! block and makes the next one (`speculate`). Otherwise the CPU reads the routes of every layer back and
//! stages missing experts from the mmap into LRU slots. The slots are sized by
//! `--moe-expert-cache-mib` / `--vram-budget-mib`.

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use loki_gguf::{GgmlType, GgufFile};
use wgpu::util::DeviceExt;

use crate::gpu::{create_gpu_device, QUANT_SEGMENTS_WGSL};
use crate::gpu_checkpoint::Checkpoints;
use crate::gpu_context::{Placement, Resize};
use crate::gpu_errors::ErrorScope;
use crate::keeps::{InVram, Marks, Rows};
use crate::lookahead::{Draft, Need, Speculation, SpeculativeRunner};
use crate::prompt_images::PromptImages;
use crate::qwen4exp::config::{Qwen4ExpConfig, Qwen4ExpGpuLayout, HC_STREAMS, PLE_LAYER};
use crate::qwen4exp::ngram::{lookup_rows, NgramError};
use crate::qwen4exp::ops::rope_inv_freq;
use crate::EngineError;

mod many;

/// Default routed-expert VRAM cache budget (MiB) when neither
/// `--moe-expert-cache-mib` nor `--vram-budget-mib` is given.
pub const DEFAULT_QWEN4_EXPERT_CACHE_MIB: u64 = 8192;
/// Default total VRAM budget (MiB) used when `--vram-budget-mib` is not given, less
/// [`DRIVER_MIB`]. It covers dense weights, per-slot state/scratch/readback/active-expert
/// buffers, the 32 MiB uniform arena and the routed-expert cache. Machines
/// with less VRAM pass a smaller `--vram-budget-mib`; allocation failures are
/// reported as clean `EngineError`s (never wgpu panics).
pub const DEFAULT_QWEN4_VRAM_BUDGET_MIB: u64 = 15_360;
/// What the driver takes for itself beside the plan. Measured on an RTX 4080: 160 MiB for
/// kernels and transfers, and 494 MiB more once it has compiled the kernels again in the
/// background, some 5 to 30 seconds into the work. Beyond the budget of the process, Windows
/// moves whole buffers to main memory. A layer whose experts are there takes over a second
/// for a long pass, and after two seconds the driver gives up the device.
const DRIVER_MIB: u64 = 700;
pub const MAX_QWEN4_EXPERT_CACHE_MIB: u64 = crate::qwen4exp::config::MAX_QWEN4_EXPERT_CACHE_MIB;
/// True when at least one non-CPU wgpu adapter matches the optional
/// `LOKI_GPU_ADAPTER` substring filter (same rule `pick_adapter` uses).
pub fn gpu_available() -> bool {
    let needle = std::env::var("LOKI_GPU_ADAPTER")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    crate::gpu::list_adapters()
        .iter()
        .any(|a| needle.is_empty() || a.name.to_ascii_lowercase().contains(&needle))
}

const CHUNK_TARGET_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ATTENDED: usize = 2056;
const GEMV_UNIFORM_WORDS: usize = 24;
const OPS_UNIFORM_WORDS: usize = 32;
/// Uniform slots reserved per `Batch`, each of `shared.uniform_stride` bytes. A batch
/// with more dispatches gets another region, and a submission can take a part of one.
const BATCH_UNIFORM_SLOTS: usize = 256;
/// Maximum prompt tokens processed per batched prefill chunk.
pub const PREFILL_CHUNK_TOKENS: usize = 8;
/// Total uniform arena size per model (32 MiB, wrapped after a device wait).
const UNIFORM_ARENA_BYTES: u64 = 32 * 1024 * 1024;
/// Largest number of layers per queue submission when the GPU manages the
/// expert cache. Submissions start with one layer and double, so the GPU starts
/// early and recording stays ahead of it.
const MAX_SUBMIT_LAYERS: usize = 10;
/// Prompt passes queued on the GPU at a time. Two already keep it busy; an
/// unbounded queue makes the driver lose the device after some ten thousand
/// dispatches, and delays the reaction to a cancelled request.
const MAX_QUEUED_PASSES: usize = 3;
/// Experts per token in the draft block, which was trained with eight. Drafts are
/// guesses, and the best four carry most of the weight.
const DRAFT_EXPERTS: usize = 4;

/// Threads that read the n-gram table for passes of up to `FEW_TOKENS` tokens.
const NGRAM_READERS: usize = 4;
const FEW_TOKENS: usize = 4;
/// Tokens of a pass up to which the expert kernels make all copies themselves.
const DIRECT_COPY_TOKENS: usize = 2;
/// Vec4s copied by one `expert_fetch` workgroup (`FETCH_VECS` in WGSL).
const FETCH_GROUP_VECS: usize = 4096;
/// Invocations beyond which wider dense workgroups do not help any more.
const DENSE_FILL_LANES: usize = 262_144;
/// Workgroup widths of the dense kernels, narrowest first.
const DENSE_LANES: [usize; 4] = [32, 64, 128, 256];
/// Bytes of a packed Q8_0 segment: 32 values and one scale for four rows.
const PACKED_SEGMENT_BYTES: usize = 4 * 34;
/// Reduction slots of one dense kernel, if it needs no more for one column.
/// Workgroup memory shares the L1 cache with the activations.
const DENSE_REDUCE_SLOTS: usize = 128;
/// Activations per pass, over all tokens, from which dense kernels take eight
/// rows per workgroup: they then overflow the L1 cache, and more rows per
/// workgroup read them less often. The dispatch must still have
/// `DENSE_LONG_LANES` invocations to occupy a large GPU.
const DENSE_LONG_VALUES: usize = 8192;
const DENSE_LONG_TOKENS: usize = 2;
const DENSE_LONG_LANES: usize = 16384;
/// Dense kernel names by `[rows / 4 - 1][DENSE_LANES index][tokens - 1]`.
macro_rules! dense_names {
    ($kind:literal) => {
        [
            dense_names!("dense4_", $kind),
            dense_names!("dense8_", $kind),
        ]
    };
    ($rows:literal, $kind:literal) => {
        [
            dense_names!($rows, $kind, "_32"),
            dense_names!($rows, $kind, "_64"),
            dense_names!($rows, $kind, "_128"),
            dense_names!($rows, $kind, "_256"),
        ]
    };
    ($rows:literal, $kind:literal, $lanes:literal) => {
        [
            concat!($rows, $kind, $lanes, "x1"),
            concat!($rows, $kind, $lanes, "x2"),
            concat!($rows, $kind, $lanes, "x3"),
            concat!($rows, $kind, $lanes, "x4"),
            concat!($rows, $kind, $lanes, "x5"),
            concat!($rows, $kind, $lanes, "x6"),
            concat!($rows, $kind, $lanes, "x7"),
            concat!($rows, $kind, $lanes, "x8"),
        ]
    };
}
type DenseNames = [[[&'static str; PREFILL_CHUNK_TOKENS]; DENSE_LANES.len()]; 2];
const DENSE_Q8_0: DenseNames = dense_names!("q8_0");
const DENSE_F32: DenseNames = dense_names!("f32");
const DENSE_BF16: DenseNames = dense_names!("bf16");
/// Kernel names by token count.
macro_rules! token_names {
    ($name:literal) => {
        [
            concat!($name, "_x1"),
            concat!($name, "_x2"),
            concat!($name, "_x3"),
            concat!($name, "_x4"),
            concat!($name, "_x5"),
            concat!($name, "_x6"),
            concat!($name, "_x7"),
            concat!($name, "_x8"),
        ]
    };
}
const HC_UP_MIX_Q8_0: [&str; PREFILL_CHUNK_TOKENS] = token_names!("hc_up_mix4_q8_0");
const HEAD_EXACT: [&str; PREFILL_CHUNK_TOKENS] = token_names!("head_exact");
const HEAD_UPPER: [&str; PREFILL_CHUNK_TOKENS] = token_names!("head_upper");
const HEAD_REFINE: [&str; PREFILL_CHUNK_TOKENS] = token_names!("head_refine");
/// Rows per workgroup of `head_limits`.
const HEAD_LIMIT_ROWS: usize = 4096;
/// Scratch counters written by `expert_resolve` since the last readback:
/// non-finite router flag, cache hits, cache misses and fetched vec4s (low and
/// high word).
const EXPERT_STAT_WORDS: usize = 5;
/// Logits per workgroup of the greedy choice (see `select_spans`), which
/// combines at most 256 of them.
const SELECT_SPAN: usize = 4096;
/// Kernels for the index scores in short and in long passes, and the tokens that their
/// workgroups take.
const INDEX_SCORES: [(&str, usize); 2] = [("indexer_scores", 4), ("indexer_scores_many", 16)];
/// Workgroups of a short pass that share the positions for a token and a head of keys: one
/// for each 256 of `MAX_ATTENDED` positions.
const ATTENTION_SPLITS: usize = MAX_ATTENDED.div_ceil(256);
/// Blocks that they score.
const SCORE_GROUP_BLOCKS: u32 = 256;
/// Workgroups per token for multi-workgroup 8-bit radix indexer selection in short passes,
/// and the block count above which it replaces the single-workgroup kernel.
const INDEXER_RADIX_GROUPS: u32 = 32;
const INDEXER_RADIX_MIN_BLOCKS: u32 = 4096;
/// Scratch words per token for multi-workgroup radix selection (256 histogram + state + 4*32 WG offsets).
const INDEXER_RADIX_SCRATCH_WORDS: usize = 400;
/// Token ids follow merge order, so low ones cover most text in Latin script and
/// code. Drafts consider only the ids below `DRAFT_COMMON_VOCAB` unless
/// `DRAFT_RARE_LIMIT` of the last `DRAFT_RARE_WINDOW` tokens lie above: a rare
/// token costs its round one token, a complete output projection 5 % of its time.
const DRAFT_COMMON_VOCAB: usize = 65536;
const DRAFT_RARE_WINDOW: usize = 64;
const DRAFT_RARE_LIMIT: usize = 8;

/// Readback buffer: expert counters, the draft rings, then rows of logits.
const RINGS_READBACK_OFF: usize = 8;
const LOGITS_READBACK_OFF: usize = RINGS_READBACK_OFF + DRAFT_RING_WORDS;
/// Free host memory that must remain after pinning every routed expert.
const HOST_MEMORY_RESERVE_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Process-unique runner ids so bind-group cache keys never collide between
/// runners (even if runner allocations reuse stack addresses).
/// Positions that `rewind` can drop without recomputing the sequence: rings of
/// recurrent inputs keep this many positions beyond the history their kernel
/// reads (`RECENT_POSITIONS` in `qwen4_ops.wgsl`).
const RECENT_POSITIONS: usize = 16;
/// Input ring of the delta-rule convolution: three previous inputs.
const GDN_RING_POSITIONS: usize = 3 + RECENT_POSITIONS;
/// Largest delta-rule head dimension whose state fits one lane's registers.
const MAX_GDN_HEAD_DIM: usize = 128;
/// Draft state: rings of positions with the token at a position, its probability
/// as the target's greedy choice, the draft for it and the draft's probability,
/// then the target's residual streams. Up to two chunks of tokens can wait for
/// the draft block.
const DRAFT_RING_POSITIONS: usize = 32;
const DRAFT_TOKENS_OFF: usize = 0;
const DRAFT_CANDIDATES_OFF: usize = 2 * DRAFT_RING_POSITIONS;
const DRAFT_RING_WORDS: usize = 4 * DRAFT_RING_POSITIONS;
const DRAFT_RESIDUAL_OFF: usize = DRAFT_RING_WORDS;

static NEXT_RUNNER_ID: AtomicU64 = AtomicU64::new(1);

fn mib(v: u64) -> u64 {
    v.saturating_mul(1024 * 1024)
}

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

fn storage_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    let size = size.max(16);
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn storage_init(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    })
}

/// Copy `bytes` to a storage buffer in host-visible memory, or `None` when the
/// adapter cannot bind such memory or refuses the allocation.
fn host_copy(device: &wgpu::Device, bytes: &[u8]) -> Option<wgpu::Buffer> {
    use rayon::prelude::*;
    const PART: usize = 16 * 1024 * 1024;
    let memory = crate::memory::HostMemory::query().available_bytes()?;
    if !device
        .features()
        .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
        || memory < (bytes.len() as u64).saturating_add(HOST_MEMORY_RESERVE_BYTES)
    {
        return None;
    }
    let scope = ErrorScope::new(device);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("loki-qwen4-host-copy"),
        size: bytes.len().next_multiple_of(16) as u64,
        usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::STORAGE,
        mapped_at_creation: true,
    });
    scope.finish().ok()?;
    buffer.slice(..).get_mapped_range_mut()[..bytes.len()]
        .par_chunks_mut(PART)
        .zip(bytes.par_chunks(PART))
        .for_each(|(to, from)| to.copy_from_slice(from));
    buffer.unmap();
    Some(buffer)
}

fn readback_buffer(device: &wgpu::Device, label: &str, words: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (words.max(4) * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Token embedding table. It stays in host memory: a token needs one row, and
/// the table would take 0.5 GiB of VRAM from the expert cache.
const EMBEDDING: &str = "token_embd.weight";
/// Hashed n-gram embedding table of the PLE layer, also kept in host memory.
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// Weight storage types of the GEMV kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GemvKind {
    Q8_0,
    /// The output head: Q8_0 with the upper halves of all weights first, see
    /// [`split_halves`].
    Q8Halves,
    F32,
    /// Dense only: the upper halves of f32 weights whose lower halves are zero.
    Bf16,
    Q4K,
    Q5K,
    Q6K,
}

impl GemvKind {
    /// Kernel for a dense projection and its output rows per workgroup. Only
    /// Q8_0, F32 and BF16 are dense weight kinds. `vec4_offsets` tells whether
    /// every F32 offset, stride and column count is a multiple of four.
    fn dense_kernel(
        self,
        rows: usize,
        cols: usize,
        vec4_offsets: bool,
        tokens: usize,
    ) -> Option<(&'static str, usize)> {
        // Row segments that lanes can process independently.
        let (names, segments) = match self {
            Self::Q8_0 => (&DENSE_Q8_0, cols / 32),
            Self::Q8Halves => return Some((HEAD_EXACT[tokens - 1], 4)),
            Self::F32 if vec4_offsets => (&DENSE_F32, cols / 4),
            Self::F32 => return Some(("gemm_f32", 1)),
            Self::Bf16 if vec4_offsets => (&DENSE_BF16, cols / 4),
            Self::Bf16 => return None,
            Self::Q4K | Self::Q5K | Self::Q6K => return None,
        };
        // Short projections leave most of the GPU idle, so spread each row over
        // more lanes until the dispatch fills it.
        let width = (1..DENSE_LANES.len())
            .rev()
            .find(|&i| {
                DENSE_LANES[i] <= segments && rows.div_ceil(4) * DENSE_LANES[i] <= DENSE_FILL_LANES
            })
            .unwrap_or(0);
        let long = tokens >= DENSE_LONG_TOKENS
            && cols * tokens >= DENSE_LONG_VALUES
            && rows.div_ceil(8) * DENSE_LANES[width] >= DENSE_LONG_LANES;
        Some((names[long as usize][width][tokens - 1], 4 << long as usize))
    }

    /// Expert gate+up kernel and its output rows per workgroup.
    fn expert_gate_up_kernel(self) -> (&'static str, usize) {
        match self {
            Self::Q8_0 | Self::Q8Halves => ("experts_gate_up4_q8_0", 4),
            Self::F32 | Self::Bf16 => ("experts_gate_up_f32", 1),
            Self::Q4K => ("experts_gate_up4_q4k", 4),
            Self::Q5K => ("experts_gate_up4_q5k", 4),
            Self::Q6K => ("experts_gate_up4_q6k", 4),
        }
    }

    /// Expert down kernel and its output rows per workgroup.
    fn expert_down_kernel(self) -> (&'static str, usize) {
        match self {
            Self::Q8_0 | Self::Q8Halves => ("experts_down8_q8_0", 8),
            Self::F32 | Self::Bf16 => ("experts_down_f32", 1),
            Self::Q4K => ("experts_down8_q4k", 8),
            Self::Q5K => ("experts_down8_q5k", 8),
            Self::Q6K => ("experts_down8_q6k", 8),
        }
    }

    fn row_bytes(self, cols: usize) -> Result<usize, String> {
        match self {
            GemvKind::Q8_0 | GemvKind::Q8Halves => {
                if cols == 0 || cols % 32 != 0 {
                    return Err(format!("Q8_0 row width {cols} is not a multiple of 32"));
                }
                Ok(cols / 32 * 34)
            }
            GemvKind::F32 => Ok(cols * 4),
            GemvKind::Bf16 => Ok(cols * 2),
            GemvKind::Q4K => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(format!("Q4_K row width {cols} is not a multiple of 256"));
                }
                Ok(cols / 256 * 144)
            }
            GemvKind::Q5K => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(format!("Q5_K row width {cols} is not a multiple of 256"));
                }
                Ok(cols / 256 * 176)
            }
            GemvKind::Q6K => {
                if cols == 0 || cols % 256 != 0 {
                    return Err(format!("Q6_K row width {cols} is not a multiple of 256"));
                }
                Ok(cols / 256 * 210)
            }
        }
    }

    fn row_words(self, cols: usize) -> Result<u32, String> {
        let rb = self.row_bytes(cols)?;
        if rb % 4 != 0 {
            return Err(format!(
                "row byte stride {rb} for {self:?} width {cols} is not 4-byte aligned"
            ));
        }
        Ok((rb / 4) as u32)
    }
}

fn row_grid(rows: usize) -> (u32, u32) {
    (rows.min(65535) as u32, rows.div_ceil(65535) as u32)
}

fn grid_1d(threads: usize, wg: usize) -> (u32, u32) {
    (threads.div_ceil(wg) as u32, 1)
}

/// Repack `rows` Q8_0 rows (34-byte blocks of an f16 scale and 32 values) for
/// the dense kernels: four rows interleaved value by value, the scales behind all
/// weights. Missing rows of the last group are zero, and the result is a whole
/// number of vec4s.
fn pack_q8_0(raw: &[u8], cols: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let segments = cols / 32;
    let rows = raw.len() / (segments * 34);
    let packed = rows.div_ceil(4) * segments;
    let mut out = vec![0u8; (packed * PACKED_SEGMENT_BYTES).next_multiple_of(16)];
    let (weights, scales) = out.split_at_mut(packed * 128);
    weights
        .par_chunks_exact_mut(segments * 128)
        .zip(scales.par_chunks_mut(segments * 8))
        .zip(raw.par_chunks(4 * segments * 34))
        .for_each(|((weights, scales), rows)| {
            for (r, row) in rows.chunks_exact(segments * 34).enumerate() {
                let blocks = row.chunks_exact(34);
                for ((block, weights), scales) in blocks
                    .zip(weights.chunks_exact_mut(128))
                    .zip(scales.chunks_exact_mut(8))
                {
                    scales[2 * r..2 * r + 2].copy_from_slice(&block[..2]);
                    for (value, four) in block[2..].iter().zip(weights.chunks_exact_mut(4)) {
                        four[r] = *value;
                    }
                }
            }
        });
    out
}

/// Rearrange `rows` rows packed by [`pack_q8_0`] for the output head: the upper
/// four bits of all weights, their lower ones, the scales, and an f32 per row that
/// bounds the error of a logit computed from the upper bits alone, relative to the
/// norm of the activations.
fn split_halves(packed: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let segments = cols / 32;
    let groups = rows.div_ceil(4);
    let total = groups * segments;
    let (weights, scales) = packed.split_at(total * 128);
    let scales = &scales[..(total * 8).next_multiple_of(16)];
    let mut out = vec![0u8; weights.len() + scales.len() + groups * 16];
    let (upper, rest) = out.split_at_mut(total * 64);
    let (lower, rest) = rest.split_at_mut(total * 64);
    let (scales_out, bounds) = rest.split_at_mut(scales.len());
    scales_out.copy_from_slice(scales);
    upper
        .par_chunks_exact_mut(segments * 64)
        .zip(lower.par_chunks_exact_mut(segments * 64))
        .zip(bounds.par_chunks_exact_mut(16))
        .zip(weights.par_chunks_exact(segments * 128))
        .zip(scales.par_chunks(segments * 8))
        .for_each(|((((upper, lower), bounds), weights), scales)| {
            for ((upper, lower), pair) in upper
                .chunks_exact_mut(4)
                .zip(lower.chunks_exact_mut(4))
                .zip(weights.chunks_exact(8))
            {
                for r in 0..4 {
                    upper[r] = (pair[r] & 0xf0) | (pair[r + 4] >> 4);
                    lower[r] = (pair[r] & 0x0f) | (pair[r + 4] << 4);
                }
            }
            for (r, bound) in bounds.chunks_exact_mut(4).enumerate() {
                let (mut neglected, mut all) = (0.0f64, 0.0f64);
                for (values, scales) in weights.chunks_exact(128).zip(scales.chunks_exact(8)) {
                    let bits = u16::from_le_bytes([scales[2 * r], scales[2 * r + 1]]);
                    let scale = f64::from(half::f16::from_bits(bits).to_f32());
                    let (mut low, mut full) = (0i64, 0i64);
                    for &value in values[r..].iter().step_by(4) {
                        low += (i64::from(value & 0x0f) - 8).pow(2);
                        full += i64::from(value as i8).pow(2);
                    }
                    neglected += scale * scale * low as f64;
                    all += scale * scale * full as f64;
                }
                // The margin exceeds the rounding errors of the kernels.
                let limit = 1.01 * neglected.sqrt() + 1e-4 * all.sqrt();
                bound.copy_from_slice(&(limit as f32).to_le_bytes());
            }
        });
    out
}

/// Dense (non-routed-expert) weight matrix. Q8_0 rows are packed by
/// [`pack_q8_0`].
struct Dense {
    chunk: usize,
    /// First vec4 in the chunk.
    base: u32,
    kind: GemvKind,
    rows: usize,
    cols: usize,
}

/// A dense matrix as the kernels bind it.
#[derive(Clone, Copy)]
struct Matrix<'a> {
    buf: &'a wgpu::Buffer,
    kind: GemvKind,
    rows: usize,
    cols: usize,
    /// First vec4 of the weights, and of their scales if packed.
    base: u32,
    scales: u32,
    /// First vec4 of the lower halves and of the row bounds of `Q8Halves`.
    lower: u32,
    bounds: u32,
}

impl Matrix<'_> {
    fn first_rows(self, rows: usize) -> Self {
        Self {
            rows: rows.min(self.rows),
            ..self
        }
    }

    /// Offset of the weights in the unit of the kernels for this kind.
    fn weight_off(&self) -> u32 {
        match self.kind {
            GemvKind::Q8_0 | GemvKind::Q8Halves | GemvKind::Bf16 => self.base,
            _ => 4 * self.base,
        }
    }
}

/// Dense matrices in a few large buffers. The Vulkan allocator rounds buffers
/// below 32 MiB up to a power of two, which would waste over 1 GiB of VRAM here.
#[derive(Default)]
struct DensePool {
    matrices: Vec<Dense>,
    chunks: Vec<wgpu::Buffer>,
    /// Contents of the next chunk; every part is a whole number of vec4s.
    pending: Vec<Vec<u8>>,
    pending_bytes: u64,
}

impl DensePool {
    fn add(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        matrix: (GemvKind, usize, usize),
        mut weights: Vec<u8>,
        max_chunk_bytes: u64,
    ) -> usize {
        weights.resize(weights.len().next_multiple_of(16), 0);
        if self.pending_bytes + weights.len() as u64 > max_chunk_bytes {
            self.flush(device, queue);
        }
        let (kind, rows, cols) = matrix;
        self.matrices.push(Dense {
            chunk: self.chunks.len(),
            base: (self.pending_bytes / 16) as u32,
            kind,
            rows,
            cols,
        });
        self.pending_bytes += weights.len() as u64;
        self.pending.push(weights);
        self.matrices.len() - 1
    }

    /// Upload the pending matrices as one buffer of their exact size.
    fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.pending_bytes == 0 {
            return;
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-qwen4-dense"),
            size: self.pending_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        let mut at = 0;
        for part in self.pending.drain(..) {
            let end = at + part.len() as u64;
            buffer
                .slice(at..end)
                .get_mapped_range_mut()
                .copy_from_slice(&part);
            at = end;
        }
        buffer.unmap();
        flush_writes(queue);
        self.chunks.push(buffer);
        self.pending_bytes = 0;
    }

    fn bytes(&self) -> u64 {
        self.chunks.iter().map(wgpu::Buffer::size).sum::<u64>() + self.pending_bytes
    }

    fn matrix(&self, index: usize) -> Matrix<'_> {
        let dense = &self.matrices[index];
        let segments = dense.rows.div_ceil(4) * (dense.cols / 32);
        let scales = dense.base + 8 * segments as u32;
        Matrix {
            buf: &self.chunks[dense.chunk],
            kind: dense.kind,
            rows: dense.rows,
            cols: dense.cols,
            base: dense.base,
            scales,
            lower: dense.base + 4 * segments as u32,
            bounds: scales + segments.div_ceil(2) as u32,
        }
    }
}

#[derive(Clone)]
struct GdnLayerW {
    /// Concatenated `attn_qkv_gate` + `ssm_beta_alpha` (rows sum, same cols).
    qkv_beta: usize,
    ssm_out: usize,
    ssma_off: u32,
    dt_bias_off: u32,
    ssm_norm_off: u32,
    conv_taps_off: u32,
}

#[derive(Clone)]
struct QsaLayerW {
    /// Concatenated `attn_q` + `attn_k` + `attn_v`.
    attn_qkv: usize,
    attn_out: usize,
    /// Concatenated `indexer.q_proj` + `indexer.k_proj` (F32 on GPU).
    indexer_qk: usize,
    q_norm_off: u32,
    k_norm_off: u32,
    iq_norm_off: u32,
    ik_norm_off: u32,
}

#[derive(Clone)]
enum MixerW {
    Gdn(GdnLayerW),
    Qsa(QsaLayerW),
}

/// Routed expert tensor metadata; weights stay in the host mmap and are
/// uploaded per-expert into the VRAM cache.
#[derive(Clone)]
struct ExpertTensor {
    name: String,
    kind: GemvKind,
    rows_per_expert: usize,
    cols: usize,
    sub_bytes: usize,
    total_bytes: u64,
}

/// Pure layout validation for a routed-expert tensor; `row_bytes` comes from
/// the quant type (bytes per 32/256-value block) and must satisfy the shader
/// row-stride contract: byte stride must be a multiple of 4 (`row_words`), not
/// only the per-expert slice. Otherwise a GEMV kernel truncating
/// `row * row_words` silently reads shifted rows.
fn validate_expert_layout(
    name: &str,
    kind: GemvKind,
    cols: usize,
    n_expert: usize,
    rows_per_expert: usize,
    total_rows: usize,
    total_bytes: u64,
) -> Result<(usize, usize), EngineError> {
    let expected_rows = n_expert
        .checked_mul(rows_per_expert)
        .ok_or_else(|| EngineError::Inference("expert row count overflow".into()))?;
    if total_rows != expected_rows {
        return Err(EngineError::Inference(format!(
            "qwen4exp gpu: tensor '{name}' has {total_rows} rows, expected {expected_rows}"
        )));
    }
    let row_bytes = kind.row_bytes(cols).map_err(|e| {
        EngineError::Inference(format!(
            "qwen4exp gpu: routed expert tensor '{name}' has invalid row geometry: {e}"
        ))
    })?;
    if row_bytes == 0 || row_bytes % 4 != 0 {
        return Err(EngineError::UnsupportedFeature(format!(
            "qwen4exp gpu: routed expert tensor '{name}' row stride {row_bytes} bytes ({cols} values) is not 4-byte word-aligned; the {kind:?} kernels require a word-aligned row stride (use block-aligned dimensions)"
        )));
    }
    // Keep row_words call in the contract: it rejects the same non-aligned
    // shapes and documents the exact stride the WGSL kernels index with.
    let row_words = kind.row_words(cols).map_err(EngineError::Inference)?;
    if row_words == 0 {
        return Err(EngineError::UnsupportedFeature(format!(
            "qwen4exp gpu: routed expert tensor '{name}' has an empty row stride"
        )));
    }
    let expected_bytes = (total_rows as u64).saturating_mul(row_bytes as u64);
    if total_bytes != expected_bytes {
        return Err(EngineError::Inference(format!(
            "qwen4exp gpu: tensor '{name}' byte size {total_bytes} does not match {total_rows} rows x {row_bytes} bytes"
        )));
    }
    let sub_bytes = rows_per_expert
        .checked_mul(row_bytes)
        .ok_or_else(|| EngineError::Inference("expert slice size overflow".into()))?;
    if sub_bytes == 0 || sub_bytes % 4 != 0 {
        return Err(EngineError::Inference(format!(
            "qwen4exp gpu: tensor '{name}' per-expert slice {sub_bytes} is not word-aligned"
        )));
    }
    Ok((row_words as usize, sub_bytes))
}

impl ExpertTensor {
    fn new(
        gguf: &GgufFile,
        name: &str,
        n_expert: usize,
        rows_per_expert: usize,
    ) -> Result<Self, EngineError> {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let cols = info.ne(0) as usize;
        let total_rows = info.rows() as usize;
        let kind = match info.ty {
            GgmlType::Q8_0 => GemvKind::Q8_0,
            GgmlType::F32 => GemvKind::F32,
            GgmlType::Q4_K => GemvKind::Q4K,
            GgmlType::Q5_K => GemvKind::Q5K,
            GgmlType::Q6_K => GemvKind::Q6K,
            other => {
                return Err(EngineError::UnsupportedFeature(format!(
                    "qwen4exp gpu: routed expert tensor '{name}' uses unsupported type {other:?}"
                )))
            }
        };
        let total_bytes = gguf.tensor_bytes(name)?.len() as u64;
        let (_row_words, sub_bytes) = validate_expert_layout(
            name,
            kind,
            cols,
            n_expert,
            rows_per_expert,
            total_rows,
            total_bytes,
        )?;
        Ok(Self {
            name: name.to_string(),
            kind,
            rows_per_expert,
            cols,
            sub_bytes,
            total_bytes,
        })
    }
}

struct MoeW {
    /// Router rows, followed by the shared-expert score row when both have the
    /// same storage type.
    gate_inp: usize,
    shexp_score_off: u32,
    /// Concatenated shared gate + up rows (gate rows first).
    sh_gateup: usize,
    sh_down: usize,
    gate_exps: ExpertTensor,
    up_exps: ExpertTensor,
    down_exps: ExpertTensor,
    /// Size in bytes of one expert slot for this layer.
    slot_need: usize,
    /// Experts per token.
    top_k: usize,
}

struct LayerW {
    attn_hc_norm: u32,
    ffn_hc_norm: u32,
    hc_attn_down: usize,
    hc_attn_up: usize,
    hc_ffn_down: usize,
    hc_ffn_up: usize,
    mixer: MixerW,
    /// Index among the layers with the same kind of mixer.
    mixer_index: usize,
    moe: MoeW,
    /// Norm applied to the streams that this layer leaves behind.
    next_norm: u32,
}

/// Next-token prediction block: one more decoder layer (`layers[n_layer]`) on
/// top of the token embedding and the final residual streams.
struct MtpW {
    /// Raw Q8_0 embedding table in host-visible memory; a draft reads one row.
    embedding: wgpu::Buffer,
    embedding_row_bytes: u32,
    embedding_norm: u32,
    residual_norm: u32,
    proj: usize,
    head_hc_down: usize,
    head_hc_up: usize,
}

struct PleW {
    /// Concatenated `ple_key` + `ple_value` (key rows first).
    keyvalue: usize,
    norm_key: u32,
    norm_query: u32,
    norm_conv: u32,
    conv_taps: u32,
}

struct AuxBuilder {
    words: Vec<u32>,
}

impl AuxBuilder {
    fn new() -> Self {
        Self { words: Vec::new() }
    }
    fn push_f32(&mut self, values: &[f32]) -> u32 {
        let off = self.words.len() as u32;
        self.words.extend(values.iter().map(|v| v.to_bits()));
        // Several kernels read aux tensors as vec4s.
        self.words.resize(align4(self.words.len()), 0);
        off
    }
}

fn read_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>, EngineError> {
    let values = gguf.tensor_f32(name)?;
    if values.len() != expected {
        return Err(EngineError::Inference(format!(
            "tensor '{name}' has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// The upper halves of f32 values, or `None` if a lower half is not zero.
fn pack_bf16(raw: &[u8]) -> Option<Vec<u8>> {
    raw.chunks_exact(4)
        .all(|value| value[..2] == [0, 0])
        .then(|| raw.chunks_exact(4).flat_map(|v| [v[2], v[3]]).collect())
}

/// Expert cache entry key: (layer, expert).
type ExpertKey = (usize, usize);

/// Exact chunk sizes (in slots) for a routed-expert cache of `total_slots`
/// slots packed into chunks of at most `chunk_target_bytes`: every chunk is
/// full except the last, which holds exactly the remaining slots, so the
/// allocated bytes equal `total_slots * slot_bytes` with no over-allocation.
fn expert_cache_chunk_slots(
    total_slots: usize,
    slot_bytes: usize,
    chunk_target_bytes: u64,
) -> Vec<usize> {
    if total_slots == 0 || slot_bytes == 0 {
        return Vec::new();
    }
    let slots_per_chunk = ((chunk_target_bytes / slot_bytes as u64) as usize).max(1);
    let chunk_count = total_slots.div_ceil(slots_per_chunk);
    let mut out = Vec::with_capacity(chunk_count);
    let mut remaining = total_slots;
    while remaining > 0 {
        let here = remaining.min(slots_per_chunk);
        out.push(here);
        remaining -= here;
    }
    out
}

struct ExpertCache {
    chunks: Vec<wgpu::Buffer>,
    slots_per_chunk: usize,
    slot_bytes: usize,
    keys: Vec<Option<ExpertKey>>,
    stamps: Vec<u64>,
    map: HashMap<ExpertKey, usize>,
    tick: u64,
    hits: u64,
    misses: u64,
    uploaded_bytes: u64,
}

impl ExpertCache {
    fn new(
        device: &wgpu::Device,
        total_slots: usize,
        slot_bytes: usize,
        max_buffer_bytes: u64,
    ) -> Result<Self, EngineError> {
        if total_slots == 0 || slot_bytes == 0 {
            return Err(EngineError::Inference(
                "qwen4exp gpu: empty expert cache request".into(),
            ));
        }
        let slots_per_chunk = ((CHUNK_TARGET_BYTES / slot_bytes as u64) as usize).max(1);
        let chunk_slots = expert_cache_chunk_slots(total_slots, slot_bytes, CHUNK_TARGET_BYTES);
        let mut chunks = Vec::with_capacity(chunk_slots.len());
        for (i, slots_here) in chunk_slots.into_iter().enumerate() {
            let chunk_bytes = (slots_here as u64)
                .checked_mul(slot_bytes as u64)
                .ok_or_else(|| EngineError::Inference("expert cache chunk size overflow".into()))?;
            if chunk_bytes == 0 || chunk_bytes > max_buffer_bytes {
                return Err(EngineError::UnsupportedFeature(format!(
                    "qwen4exp gpu: expert cache chunk {i} needs {chunk_bytes} bytes, exceeding the adapter buffer limit {max_buffer_bytes}; lower --moe-expert-cache-mib or --vram-budget-mib"
                )));
            }
            chunks.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("loki-qwen4-expert-cache-{i}")),
                size: chunk_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        Ok(Self {
            chunks,
            slots_per_chunk,
            slot_bytes,
            keys: vec![None; total_slots],
            stamps: vec![0; total_slots],
            map: HashMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            uploaded_bytes: 0,
        })
    }

    fn slot_location(&self, slot: usize) -> (usize, u64) {
        let chunk = slot / self.slots_per_chunk;
        let local = slot % self.slots_per_chunk;
        (chunk, (local * self.slot_bytes) as u64)
    }

    fn allocated_bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.size()).sum()
    }

    fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.misses, self.uploaded_bytes)
    }

    /// Claim a cache slot for `(layer, expert)`: returns `(slot, hit)`.
    /// On a miss the caller uploads the expert into the active buffer and
    /// mirrors it into the returned cache slot.
    fn acquire(&mut self, layer: usize, expert: usize) -> (usize, bool) {
        let key = (layer, expert);
        self.tick += 1;
        let tick = self.tick;
        if let Some(&slot) = self.map.get(&key) {
            self.stamps[slot] = tick;
            self.hits += 1;
            return (slot, true);
        }
        self.misses += 1;
        let slot = if let Some(free) = self.keys.iter().position(|k| k.is_none()) {
            free
        } else {
            let mut victim = 0usize;
            let mut oldest = u64::MAX;
            for (i, &stamp) in self.stamps.iter().enumerate() {
                if stamp < oldest {
                    oldest = stamp;
                    victim = i;
                }
            }
            victim
        };
        if let Some(old) = self.keys[slot] {
            self.map.remove(&old);
        }
        self.keys[slot] = Some(key);
        self.map.insert(key, slot);
        self.stamps[slot] = tick;
        (slot, false)
    }

    /// Drop all residency metadata after a failed staging/submit so a retry
    /// cannot treat a partially populated slot as a cache hit. Allocation and
    /// cumulative counters are kept.
    fn invalidate(&mut self) {
        for key in self.keys.iter_mut() {
            *key = None;
        }
        for stamp in self.stamps.iter_mut() {
            *stamp = 0;
        }
        self.map.clear();
        self.tick = 0;
    }
}

/// Routed experts whose VRAM cache is managed by the GPU itself: compute
/// shaders look up slots, evict and copy missing experts from host-visible
/// memory over PCIe, so a token needs no CPU round trip before its logits.
struct GpuExperts {
    /// Per layer: all experts in host-visible memory, `slot_stride` bytes each.
    host: Vec<wgpu::Buffer>,
    /// Per layer: `slots` VRAM slots of the same stride.
    cache: Vec<wgpu::Buffer>,
    /// Per-layer slot tables and use counters (see `qwen4_expert_cache.wgsl`).
    meta: wgpu::Buffer,
    slots: usize,
    /// Hits, misses and fetched bytes since load.
    stats: Mutex<(u64, u64, u64)>,
}

enum ExpertStore {
    /// The CPU reads the routed experts back and stages misses from the mmap.
    Staged(Mutex<ExpertCache>),
    Managed(GpuExperts),
}

impl GpuExperts {
    fn meta_words(n_expert: usize, slots: usize) -> usize {
        1 + n_expert + 2 * slots
    }

    /// VRAM slots per layer for `cache_bytes`, or `None` when the adapter, the
    /// host memory or the budget cannot support GPU-managed experts.
    fn plan_slots(
        device: &wgpu::Device,
        cfg: &Qwen4ExpConfig,
        layers: &[LayerW],
        cache_bytes: u64,
        max_binding_bytes: u64,
    ) -> Option<usize> {
        if !device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
        {
            return None;
        }
        let strides: u64 = layers.iter().map(|l| l.moe.slot_stride() as u64).sum();
        let largest = layers.iter().map(|l| l.moe.slot_stride() as u64).max()?;
        let host_bytes = strides.checked_mul(cfg.n_expert as u64)?;
        let slots = usize::try_from(cache_bytes / strides.max(1))
            .ok()?
            .min(cfg.n_expert);
        // One prefill chunk may route to this many distinct experts, all of
        // which must be resident at the same time.
        let ranks = PREFILL_CHUNK_TOKENS * cfg.n_expert_used;
        let needed = cfg.n_expert.min(ranks);
        // `expert_resolve` has a lane per rank and packs slot and expert.
        let supported = ranks <= 256 && cfg.n_expert < 0xffff;
        let fits = supported
            && slots >= needed
            && largest.checked_mul(cfg.n_expert as u64)? <= max_binding_bytes;
        let memory = crate::memory::HostMemory::query().available_bytes()?;
        (fits && memory >= host_bytes.saturating_add(HOST_MEMORY_RESERVE_BYTES)).then_some(slots)
    }

    /// Experts to load into the slots of a layer up front, the first to be evicted
    /// first: those with the longest router rows, which are chosen most often.
    fn first_residents(
        gguf: &GgufFile,
        cfg: &Qwen4ExpConfig,
        layer: usize,
        slots: usize,
    ) -> Result<Vec<usize>, EngineError> {
        let router = read_vec(
            gguf,
            &format!("blk.{layer}.ffn_gate_inp.weight"),
            cfg.n_expert * cfg.n_embd,
        )?;
        let mut experts: Vec<(f32, usize)> = router
            .chunks_exact(cfg.n_embd)
            .map(|row| row.iter().map(|v| v * v).sum())
            .zip(0..)
            .collect();
        experts.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(experts[cfg.n_expert - slots..]
            .iter()
            .map(|e| e.1)
            .collect())
    }

    /// Allocate and fill the host buffers and the VRAM cache. `Ok(None)` means
    /// the driver refused an allocation and the caller should stage instead.
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gguf: &GgufFile,
        cfg: &Qwen4ExpConfig,
        layers: &[LayerW],
        slots: usize,
    ) -> Result<Option<Self>, EngineError> {
        use rayon::prelude::*;
        let mut meta = Vec::new();
        let mut host = Vec::with_capacity(layers.len());
        let mut cache = Vec::with_capacity(layers.len());
        for (index, layer) in layers.iter().enumerate() {
            let moe = &layer.moe;
            let stride = moe.slot_stride();
            let scope = ErrorScope::new(device);
            let vram = storage_buffer(device, "loki-qwen4-expert-slots", (slots * stride) as u64);
            let experts = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-qwen4-host-experts"),
                size: (cfg.n_expert * stride) as u64,
                usage: wgpu::BufferUsages::MAP_WRITE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::STORAGE,
                mapped_at_creation: true,
            });
            if scope.finish().is_err() {
                return Ok(None);
            }
            let parts = [
                (&moe.gate_exps, moe.gate_off()),
                (&moe.up_exps, moe.up_off()),
                (&moe.down_exps, moe.down_off()),
            ]
            .into_iter()
            .map(|(tensor, off)| {
                let bytes = gguf.tensor_bytes(&tensor.name)?;
                if bytes.len() != cfg.n_expert * tensor.sub_bytes {
                    return Err(EngineError::Inference(format!(
                        "qwen4exp gpu: tensor '{}' has {} bytes, expected {}",
                        tensor.name,
                        bytes.len(),
                        cfg.n_expert * tensor.sub_bytes
                    )));
                }
                Ok((bytes, tensor.sub_bytes, off))
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
            {
                let mut view = experts.slice(..).get_mapped_range_mut();
                view.par_chunks_exact_mut(stride)
                    .enumerate()
                    .for_each(|(expert, slot)| {
                        for (bytes, len, off) in &parts {
                            slot[*off..*off + *len]
                                .copy_from_slice(&bytes[expert * len..(expert + 1) * len]);
                        }
                    });
            }
            experts.unmap();
            // Start with a full cache, while the CPU loads the next layer.
            let residents = Self::first_residents(gguf, cfg, index, slots)?;
            let mut copies =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let mut layer_meta = vec![0u32; Self::meta_words(cfg.n_expert, slots)];
            for (slot, &expert) in residents.iter().enumerate() {
                let (from, to) = (expert * stride, slot * stride);
                copies.copy_buffer_to_buffer(
                    &experts,
                    from as u64,
                    &vram,
                    to as u64,
                    stride as u64,
                );
                layer_meta[1 + expert] = slot as u32 + 1;
                layer_meta[1 + cfg.n_expert + slot] = expert as u32 + 1;
            }
            queue.submit(Some(copies.finish()));
            meta.extend(layer_meta);
            host.push(experts);
            cache.push(vram);
        }
        let table = storage_buffer(device, "loki-qwen4-expert-meta", meta.len() as u64 * 4);
        queue.write_buffer(&table, 0, bytemuck::cast_slice(&meta));
        Ok(Some(Self {
            host,
            cache,
            meta: table,
            slots,
            stats: Mutex::new((0, 0, 0)),
        }))
    }

    fn cache_bytes(&self) -> u64 {
        self.cache.iter().map(wgpu::Buffer::size).sum()
    }

    fn host_bytes(&self) -> u64 {
        self.host.iter().map(wgpu::Buffer::size).sum()
    }

    /// Record the slot lookup for one layer's routed experts and the copies to
    /// VRAM that the expert kernels do not make themselves. Must share a
    /// submission with these kernels, because another sequence may evict the slots
    /// afterwards.
    fn record_fetch(
        &self,
        batch: &mut Batch<'_>,
        moe: &MoeW,
        layer: usize,
        scratch: &wgpu::Buffer,
        so: &ScratchOffsets,
        stats_off: u32,
        ranks: usize,
    ) {
        let cfg = &batch.shared.cfg;
        let slot_vecs = moe.slot_stride() / 16;
        let tokens = ranks / moe.top_k;
        // Copying an expert once per token that wants it is quicker than waiting
        // for a copy of it only if there are few tokens.
        let direct = match (moe.copies_by_row(), tokens) {
            (false, _) => 0,
            (true, ..=DIRECT_COPY_TOKENS) => tokens,
            (true, _) => 1,
        };
        let params = [
            cfg.n_expert as u32,
            self.slots as u32,
            ranks as u32,
            moe.top_k as u32,
            (layer * Self::meta_words(cfg.n_expert, self.slots)) as u32,
            so.routes,
            so.expert_slots,
            so.expert_fetch,
            stats_off,
            slot_vecs as u32,
            direct as u32,
            0,
        ];
        let d = &batch.shared.dummy;
        batch.dispatch(
            "expert_resolve",
            &params,
            [scratch, &self.meta, d, d, d, d, d, d],
            (1, 1),
        );
        if direct == tokens {
            return;
        }
        batch.dispatch(
            "expert_fetch",
            &params,
            [
                scratch,
                &self.meta,
                &self.host[layer],
                &self.cache[layer],
                d,
                d,
                d,
                d,
            ],
            (slot_vecs.div_ceil(FETCH_GROUP_VECS) as u32, ranks as u32),
        );
    }
}

impl MoeW {
    /// Bytes per expert in GPU-managed buffers, copied as whole vec4s.
    fn slot_stride(&self) -> usize {
        self.slot_need.next_multiple_of(16)
    }
    /// Whether the expert kernels can copy the rows they use: those for quantized
    /// weights do, if every group of four rows consists of whole vec4s.
    fn copies_by_row(&self) -> bool {
        [
            (&self.gate_exps, self.gate_off()),
            (&self.up_exps, self.up_off()),
            (&self.down_exps, self.down_off()),
        ]
        .into_iter()
        .all(|(tensor, off)| {
            let row_bytes = tensor.kind.row_bytes(tensor.cols).unwrap_or(1);
            tensor.kind != GemvKind::F32
                && tensor.rows_per_expert % 4 == 0
                && row_bytes % 4 == 0
                && off % 16 == 0
        })
    }
    fn gate_off(&self) -> usize {
        0
    }
    fn up_off(&self) -> usize {
        align4(self.gate_exps.sub_bytes)
    }
    fn down_off(&self) -> usize {
        self.up_off() + align4(self.up_exps.sub_bytes)
    }
}

/// Shared immutable GPU resources and the expert cache for one loaded model.
pub struct Qwen4ExpGpuShared {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    cfg: Qwen4ExpConfig,
    kv_type: crate::config::KvCacheType,
    gguf: Arc<GgufFile>,
    bgl: wgpu::BindGroupLayout,
    _layout: wgpu::PipelineLayout,
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
    dummy: wgpu::Buffer,
    aux: wgpu::Buffer,
    perm: wgpu::Buffer,
    weights: DensePool,
    layers: Vec<LayerW>,
    output: usize,
    out_hc_down: usize,
    out_hc_up: usize,
    ple: Option<PleW>,
    mtp: Option<MtpW>,
    experts: ExpertStore,
    long: Option<many::LongPasses>,
    layout_info: Qwen4ExpGpuLayout,
    dense_bytes: u64,
    uniform_arena: wgpu::Buffer,
    uniform_stride: u64,
    uniform_cursor: Mutex<u64>,
    bg_cache: Mutex<HashMap<[usize; 9], Arc<wgpu::BindGroup>>>,
    /// Reads the n-gram table for passes of few tokens: waking all threads of the
    /// global pool in every pass slows the thread that feeds the GPU.
    readers: rayon::ThreadPool,
}

/// Op uniform parameter words (matches `OpsParams` in `qwen4_ops.wgsl`).
#[derive(Clone, Copy)]
struct OpParams([u32; OPS_UNIFORM_WORDS]);

impl OpParams {
    fn new() -> Self {
        Self([0; OPS_UNIFORM_WORDS])
    }
    fn set(mut self, index: usize, v: u32) -> Self {
        self.0[index] = v;
        self
    }
    fn n(self, v: usize) -> Self {
        self.set(0, v as u32)
    }
    fn k(self, v: usize) -> Self {
        self.set(1, v as u32)
    }
    fn groups(self, v: usize) -> Self {
        self.set(2, v as u32)
    }
    fn gs(self, v: usize) -> Self {
        self.set(3, v as u32)
    }
    fn off(self, idx: usize, v: u32) -> Self {
        self.set(4 + idx, v)
    }
    fn a(self, v: u32) -> Self {
        self.set(12, v)
    }
    fn b(self, v: u32) -> Self {
        self.set(13, v)
    }
    fn c(self, v: u32) -> Self {
        self.set(14, v)
    }
    fn d(self, v: u32) -> Self {
        self.set(15, v)
    }
    fn e(self, v: u32) -> Self {
        self.set(16, v)
    }
    fn f(self, v: u32) -> Self {
        self.set(17, v)
    }
    fn g(self, v: u32) -> Self {
        self.set(18, v)
    }
    fn h(self, v: u32) -> Self {
        self.set(19, v)
    }
    fn f0(self, v: f32) -> Self {
        self.set(20, v.to_bits())
    }
    fn f1(self, v: f32) -> Self {
        self.set(21, v.to_bits())
    }
    fn f2(self, v: f32) -> Self {
        self.set(22, v.to_bits())
    }
}

/// One compute dispatch queued in a batch: pipeline entry, cached bind group
/// (dynamic uniform offset already resolved) and workgroup grid.
struct DispatchRec {
    entry: &'static str,
    bg: Arc<wgpu::BindGroup>,
    offset: u32,
    grid: (u32, u32),
}

/// Where a rank's expert starts in the weight buffer: `rank * words`, or
/// `table[rank] * words` with `table` at a word offset of the output buffer.
/// Experts that the table marks as absent are copied from `host` first.
#[derive(Clone, Copy)]
struct ExpertSlots<'a> {
    words: u32,
    table: Option<u32>,
    host: &'a wgpu::Buffer,
}

/// One command encoder accumulating compute dispatches. Uniform parameters
/// are packed stride-aligned and uploaded once at submit into the shared
/// uniform arena; a single compute pass encodes every dispatch in order.
struct Batch<'a> {
    shared: &'a Qwen4ExpGpuShared,
    gpu_id: u64,
    /// Where the uniforms of the next submission go, and how many fit there.
    base: u64,
    room: usize,
    uniform: Vec<u8>,
    records: Vec<DispatchRec>,
    encoder: wgpu::CommandEncoder,
    error: Option<String>,
    /// The last submission.
    submitted: Option<wgpu::SubmissionIndex>,
}

impl<'a> Batch<'a> {
    fn new(shared: &'a Qwen4ExpGpuShared, gpu_id: u64) -> Self {
        let base = shared.reserve_uniform_region();
        Self {
            shared,
            gpu_id,
            base,
            room: BATCH_UNIFORM_SLOTS,
            uniform: Vec::new(),
            records: Vec::new(),
            encoder: shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-qwen4-gpu"),
                }),
            error: None,
            submitted: None,
        }
    }

    fn dispatch(
        &mut self,
        entry: &'static str,
        uniform: &[u32],
        buffers: [&wgpu::Buffer; 8],
        grid: (u32, u32),
    ) {
        if grid.0 == 0 || grid.1 == 0 {
            return;
        }
        if self.error.is_some() {
            return;
        }
        let stride = self.shared.uniform_stride as usize;
        // How much the draft block has to do depends on how far it is behind.
        if self.records.len() == self.room {
            self.send();
        }
        let slot = self.uniform.len();
        self.uniform
            .extend_from_slice(bytemuck::cast_slice(uniform));
        self.uniform.resize(slot + stride, 0);
        let bg = self.shared.bind_group_for(self.gpu_id, buffers);
        let offset = self.base + slot as u64;
        self.records.push(DispatchRec {
            entry,
            bg,
            offset: offset as u32,
            grid,
        });
    }

    /// Dense projection of `p[12]` tokens. The kernels for different token
    /// counts add up each row in the same order, so results are identical.
    fn dense(
        &mut self,
        weight: Matrix<'_>,
        x_buf: &wgpu::Buffer,
        y_buf: &wgpu::Buffer,
        mut p: [u32; GEMV_UNIFORM_WORDS],
    ) {
        let (rows, cols) = (weight.rows, weight.cols);
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = weight.weight_off();
        p[18] = weight.scales;
        if weight.kind == GemvKind::Q8Halves {
            p[7] = weight.lower;
        }
        let vec4_offsets = [p[1], p[3], p[9]].iter().all(|v| v % 4 == 0);
        let kind = weight.kind;
        let Some((entry, group_rows)) = kind.dense_kernel(rows, cols, vec4_offsets, p[12] as usize)
        else {
            self.error.get_or_insert_with(|| {
                format!("qwen4exp gpu: {kind:?} is not a dense weight kind")
            });
            return;
        };
        let d = &self.shared.dummy;
        self.dispatch(
            entry,
            &p,
            [weight.buf, x_buf, y_buf, d, d, d, d, d],
            row_grid(rows.div_ceil(group_rows)),
        );
    }

    /// Dense projection over `tokens` (<= 8) consecutive scratch slots.
    fn gemm(
        &mut self,
        weight: Matrix<'_>,
        buf: &wgpu::Buffer,
        x_off: u32,
        y_off: u32,
        token_stride: u32,
        tokens: usize,
    ) {
        self.gemm_epi(weight, buf, x_off, y_off, token_stride, tokens, (0, 0.0, 0));
    }

    /// `gemm` with an epilogue.
    #[allow(clippy::too_many_arguments)]
    fn gemm_epi(
        &mut self,
        weight: Matrix<'_>,
        buf: &wgpu::Buffer,
        x_off: u32,
        y_off: u32,
        token_stride: u32,
        tokens: usize,
        (epilogue, scale, epilogue_rows): Epilogue,
    ) {
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[3] = x_off;
        p[4] = y_off;
        p[5] = epilogue;
        p[6] = scale.to_bits();
        p[9] = token_stride;
        p[10] = token_stride;
        p[11] = epilogue_rows;
        p[12] = tokens as u32;
        self.dense(weight, buf, buf, p);
    }

    /// Output head of `tokens` slots for greedy choices from `so.mixed` to
    /// `logits`. The best logits are exact if `exact`, all others may be estimates
    /// from the upper halves of the weights.
    fn head(
        &mut self,
        weight: Matrix<'_>,
        buf: &wgpu::Buffer,
        so: &ScratchOffsets,
        logits: u32,
        tokens: usize,
        exact: bool,
    ) {
        if weight.kind != GemvKind::Q8Halves {
            self.gemm(weight, buf, so.mixed, logits, so.total_words, tokens);
            return;
        }
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = weight.rows as u32;
        p[1] = weight.cols as u32;
        p[2] = weight.base;
        p[3] = so.mixed;
        p[4] = logits;
        p[7] = weight.lower;
        p[9] = so.total_words;
        p[10] = so.total_words;
        p[12] = tokens as u32;
        p[18] = weight.scales;
        p[20] = weight.bounds;
        p[21] = so.head_limits;
        let rows = row_grid(weight.rows.div_ceil(4));
        let spans = (weight.rows.div_ceil(HEAD_LIMIT_ROWS) as u32, tokens as u32);
        let kernels = [
            (HEAD_UPPER[tokens - 1], rows),
            ("head_limits", spans),
            (HEAD_REFINE[tokens - 1], rows),
        ];
        let d = &self.shared.dummy;
        for (entry, grid) in &kernels[..if exact { 3 } else { 1 }] {
            self.dispatch(entry, &p, [weight.buf, buf, buf, d, d, d, d, d], *grid);
        }
    }

    /// Fused hyper-connection up projection + sigmoid + stream mixing.
    #[allow(clippy::too_many_arguments)]
    fn hc_up_mix(
        &mut self,
        weight: Matrix<'_>,
        rows: usize,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        xn_buf: &wgpu::Buffer,
        xn_off: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        streams: usize,
        token_stride: u32,
        tokens: usize,
    ) {
        let kind = weight.kind;
        let (entry, grid) = match kind {
            // One dispatch covers all tokens.
            GemvKind::Q8_0 => (HC_UP_MIX_Q8_0[tokens - 1], (rows.div_ceil(4), 1)),
            GemvKind::F32 => ("hc_up_mix_f32", (rows, tokens)),
            _ => {
                self.error.get_or_insert_with(|| {
                    format!("qwen4exp gpu: {kind:?} is not a hyper-connection up kind")
                });
                return;
            }
        };
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = weight.cols as u32;
        p[2] = weight.weight_off();
        p[3] = x_off;
        p[4] = y_off;
        p[7] = xn_off;
        p[8] = streams as u32;
        p[9] = token_stride;
        p[12] = tokens as u32;
        p[18] = weight.scales;
        let d = &self.shared.dummy;
        self.dispatch(
            entry,
            &p,
            [weight.buf, x_buf, xn_buf, y_buf, d, d, d, d],
            (grid.0 as u32, grid.1 as u32),
        );
    }

    /// Batched routed-experts gate+up across `token_ranks * tokens` rank slots
    /// (rank = token * token_ranks + rank_in_token), with per-token input/output
    /// slices and fused SiLU(gate)*up. With `shared_expert` (packed Q8_0
    /// gate rows, then as many up rows) the last rank of each token is the shared
    /// expert.
    #[allow(clippy::too_many_arguments)]
    fn experts_gate_up_batched(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        shared_expert: Option<Matrix<'_>>,
        ranks: u32,
        token_ranks: u32,
        rows: usize,
        cols: usize,
        gate_word_off: u32,
        up_word_off: u32,
        slots: ExpertSlots<'_>,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        x_token_stride: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        y_token_stride: u32,
        y_inner_stride: u32,
    ) {
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = gate_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[7] = up_word_off;
        p[8] = slots.words;
        p[15] = slots.table.map_or(0, |off| off + 1);
        p[9] = x_token_stride;
        p[10] = y_token_stride;
        p[12] = token_ranks;
        p[16] = shared_expert.is_some() as u32;
        if let Some(shared) = shared_expert {
            p[17] = (shared.rows / 8) as u32;
            p[18] = shared.scales;
            p[19] = shared.base;
        }
        p[13] = 0;
        p[14] = y_inner_stride;
        let d = &self.shared.dummy;
        let shared_weights = shared_expert.map_or(d, |shared| shared.buf);
        let (entry, group_rows) = kind.expert_gate_up_kernel();
        self.dispatch(
            entry,
            &p,
            [weight, x_buf, y_buf, d, shared_weights, slots.host, d, d],
            (rows.div_ceil(group_rows) as u32, ranks),
        );
    }

    /// Batched routed-experts down across `token_ranks * tokens` rank slots.
    #[allow(clippy::too_many_arguments)]
    fn experts_down_batched(
        &mut self,
        kind: GemvKind,
        weight: &wgpu::Buffer,
        shared_expert: Option<Matrix<'_>>,
        ranks: u32,
        token_ranks: u32,
        rows: usize,
        cols: usize,
        down_word_off: u32,
        slots: ExpertSlots<'_>,
        x_buf: &wgpu::Buffer,
        x_off: u32,
        x_token_stride: u32,
        x_inner_stride: u32,
        y_buf: &wgpu::Buffer,
        y_off: u32,
        y_token_stride: u32,
        y_inner_stride: u32,
    ) {
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = rows as u32;
        p[1] = cols as u32;
        p[2] = down_word_off;
        p[3] = x_off;
        p[4] = y_off;
        p[8] = slots.words;
        p[15] = slots.table.map_or(0, |off| off + 1);
        p[9] = x_token_stride;
        p[10] = y_token_stride;
        p[12] = token_ranks;
        p[16] = shared_expert.is_some() as u32;
        if let Some(shared) = shared_expert {
            p[17] = (shared.rows / 8) as u32;
            p[18] = shared.scales;
            p[19] = shared.base;
        }
        p[13] = x_inner_stride;
        p[14] = y_inner_stride;
        let d = &self.shared.dummy;
        let shared_weights = shared_expert.map_or(d, |shared| shared.buf);
        let (entry, group_rows) = kind.expert_down_kernel();
        self.dispatch(
            entry,
            &p,
            [weight, x_buf, y_buf, d, shared_weights, slots.host, d, d],
            (rows.div_ceil(group_rows) as u32, ranks),
        );
    }

    fn copy_buffer(
        &mut self,
        src: &wgpu::Buffer,
        src_off: u64,
        dst: &wgpu::Buffer,
        dst_off: u64,
        size: u64,
    ) {
        if size > 0 {
            self.encoder
                .copy_buffer_to_buffer(src, src_off, dst, dst_off, size);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ops(
        &mut self,
        entry: &'static str,
        params: OpParams,
        buffers: [&wgpu::Buffer; 8],
        grid: (u32, u32),
    ) {
        self.dispatch(entry, &params.0, buffers, grid);
    }

    fn submit(&mut self) -> Result<(), EngineError> {
        self.submit_then_copy(&[])
    }

    /// Submit, copying `(source, byte offset, destination, byte offset, bytes)`
    /// ranges after the recorded dispatches.
    fn submit_then_copy(
        &mut self,
        copies: &[(&wgpu::Buffer, u64, &wgpu::Buffer, u64, u64)],
    ) -> Result<(), EngineError> {
        if let Some(error) = self.error.take() {
            // Leave the batch clean and reusable after a failed submit: stale
            // records/uniform words must not be encoded with a later submit.
            self.records.clear();
            self.uniform.clear();
            return Err(EngineError::Inference(error));
        }
        self.encode();
        for &(src, src_off, dst, dst_off, size) in copies {
            self.copy_buffer(src, src_off, dst, dst_off, size);
        }
        self.send();
        Ok(())
    }

    /// Write the recorded dispatches into the command encoder, after its copies.
    fn encode(&mut self) {
        if !self.records.is_empty() {
            self.shared
                .queue
                .write_buffer(&self.shared.uniform_arena, self.base, &self.uniform);
            {
                let mut pass = self
                    .encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-qwen4-gpu"),
                        timestamp_writes: None,
                    });
                for rec in &self.records {
                    let pipeline = self.shared.pipes.get(rec.entry).unwrap_or_else(|| {
                        panic!("qwen4exp gpu: missing pipeline '{}'", rec.entry)
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, rec.bg.as_ref(), &[rec.offset]);
                    pass.dispatch_workgroups(rec.grid.0, rec.grid.1, 1);
                }
            }
            self.room -= self.records.len();
            self.base += self.uniform.len() as u64;
            self.records.clear();
            self.uniform.clear();
        }
    }

    /// Submit what there is so far.
    fn send(&mut self) {
        self.encode();
        let next = self
            .shared
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("loki-qwen4-gpu"),
            });
        let finished = std::mem::replace(&mut self.encoder, next).finish();
        self.submitted = Some(self.shared.queue.submit(Some(finished)));
        if self.room == 0 {
            self.base = self.shared.reserve_uniform_region();
            self.room = BATCH_UNIFORM_SLOTS;
        }
    }
}

/// `qwen4_quant.wgsl` with its template sections instantiated: dense kernels per
/// workgroup width, the other kernels per quantized storage type.
fn quant_shader_source() -> String {
    const SOURCE: &str = include_str!("../shaders/qwen4_quant.wgsl");
    let mut sections = SOURCE.split("// ==== ").map(|part| {
        // Every section after the common part starts with the rest of its title.
        part.split_once(" ====").map_or(part, |(_, body)| body)
    });
    let mut section = || {
        sections
            .next()
            .expect("qwen4_quant.wgsl has eight sections")
    };
    let (common, load, step, finish) = (section(), section(), section(), section());
    let (dense, head, tokens_kernels, kernels) = (section(), section(), section(), section());
    // `Q8_SEGMENT`: the load, step and finish sections for each group of rows.
    let q8_segment = |rows: usize| {
        let each = |text: &str| -> String {
            (0..rows / 4)
                .map(|quad| text.replace('@', &quad.to_string()))
                .collect()
        };
        format!(
            "{}for (var k: u32 = 0u; k < 8u; k = k + 1u) {{\n\
             var x = array<vec4<f32>, TOKENS>();\n\
             for (var t: u32 = 0u; t < TOKENSu; t = t + 1u) {{\n\
             x[t] = X[xb + t * xt + s * 8u + k];\n}}\n{}}}\n{}",
            each(load),
            each(step),
            each(finish)
        )
    };
    let mut out = format!("{QUANT_SEGMENTS_WGSL}{common}");
    let instance = |text: &str, rows: usize, lanes: usize, tokens: usize| {
        let columns = tokens * rows / 4;
        let wave = columns.min((DENSE_REDUCE_SLOTS / lanes).max(1));
        let groups = [4, 8, 8, 16][DENSE_LANES.iter().position(|&l| l == lanes).unwrap_or(0)];
        [
            ("Q8_SEGMENT", q8_segment(rows)),
            ("NAME", format!("{rows}_{lanes}x{tokens}")),
            ("SLOTS", (lanes * wave).to_string()),
            ("SPAN", (lanes / groups).to_string()),
            ("GROUPS", groups.to_string()),
            ("WAVE", wave.to_string()),
            ("COLUMNS", columns.to_string()),
            ("QUADS", (rows / 4).to_string()),
            ("ROWS", rows.to_string()),
            ("LANES", lanes.to_string()),
            ("TOKENS", tokens.to_string()),
        ]
        .iter()
        .fold(text.to_string(), |text, (from, to)| text.replace(from, to))
    };
    for tokens in 1..=PREFILL_CHUNK_TOKENS {
        for lanes in DENSE_LANES {
            for rows in [4, 8] {
                out += &instance(&dense, rows, lanes, tokens);
            }
        }
        out.push_str(&instance(&tokens_kernels, 4, 32, tokens));
        const LOWER: &str = "Q8[P.w2_off + at * 4u + k]";
        for (mode, prelude, lower) in [
            ("exact", "", LOWER),
            (
                "upper",
                "if (row0 == 0u && lane < TOKENSu) {\n\
                 Y[P.limits + lane * P.y_rank_stride] = 0u;\n}",
                "vec4<u32>(0x88888888u)",
            ),
            (
                "refine",
                "if (!may_be_best(row0, TOKENSu)) {\nreturn;\n}",
                LOWER,
            ),
        ] {
            let text = head
                .replace("MODE", mode)
                .replace("PRELUDE", prelude)
                .replace("LOWER", lower);
            out.push_str(&instance(&text, 4, 32, tokens));
        }
    }
    for kind in ["q8_0", "q4k", "q5k", "q6k"] {
        out.push_str(&kernels.replace("KIND", kind));
    }
    out
}

fn non_finite_router() -> EngineError {
    EngineError::Inference("qwen4exp gpu: non-finite router logits".into())
}

/// The kernels of `qwen4_attention.wgsl`, with `score_tokens` per workgroup of
/// `indexer_scores`.
fn attention_source(cfg: &Qwen4ExpConfig, score_tokens: usize) -> String {
    let declarations = include_str!("../shaders/qwen4_ops.wgsl")
        .split_once("// ==== kernels ====")
        .expect("qwen4_ops.wgsl has a kernels section")
        .0;
    let head = cfg.head_dim / 4;
    let wave = 1 << head.trailing_zeros().min(4);
    let queries = cfg.n_head / cfg.n_head_kv;
    let (index_heads, index) = (cfg.indexer_heads, cfg.indexer_head_dim / 4);
    format!(
        "const HD4: u32 = {head}u;\nconst QUERIES: u32 = {queries}u;\n\
         const KEY_WAVE: u32 = {wave}u;\nconst INDEX_HEADS: u32 = {index_heads}u;\n\
         const INDEX_VEC4S: u32 = {index}u;\nconst SCORE_TOKENS: u32 = {score_tokens}u;\n\
         {declarations}{}",
        include_str!("../shaders/qwen4_attention.wgsl"),
    )
}

fn make_pipe(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &'static str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module,
        entry_point: entry,
        compilation_options: wgpu::PipelineCompilationOptions {
            // Clearing workgroup memory costs time in each of the hundreds of
            // dispatches per pass. Every kernel writes it before reading.
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        },
    })
}

/// Flush helper: submit an empty queue batch to release growable staging
/// memory accumulated by `queue.write_buffer` during weight upload.
fn flush_writes(queue: &wgpu::Queue) {
    queue.submit(None::<wgpu::CommandBuffer>);
}

fn validate_gpu_geometry(cfg: &Qwen4ExpConfig) -> Result<(), EngineError> {
    let unsupported = |msg: String| EngineError::UnsupportedFeature(format!("qwen4exp gpu: {msg}"));
    if cfg.n_embd == 0 || cfg.n_layer == 0 || cfg.n_vocab == 0 {
        return Err(unsupported("zero hidden/layer/vocab dimension".into()));
    }
    if cfg.n_expert == 0 || cfg.n_expert > 256 {
        return Err(unsupported(format!(
            "expert count {} is outside the 1..=256 routing kernel range",
            cfg.n_expert
        )));
    }
    if cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_expert.min(8) {
        return Err(unsupported(format!(
            "expert_used_count {} is outside 1..={}",
            cfg.n_expert_used,
            cfg.n_expert.min(8)
        )));
    }
    for (label, dim) in [
        ("hidden size", cfg.n_embd),
        ("shared expert size", cfg.n_ff_shared),
        ("gated-delta head_dim", cfg.gdn_head_dim),
        ("gated-delta convolution channels", cfg.gdn_conv_channels()),
    ] {
        if dim % 4 != 0 {
            return Err(unsupported(format!(
                "{label} {dim} is not a multiple of four, as the vec4 kernels require"
            )));
        }
    }
    if cfg.gdn_head_dim > MAX_GDN_HEAD_DIM {
        return Err(unsupported(format!(
            "gated-delta head_dim {} exceeds the {MAX_GDN_HEAD_DIM} rows of the kernel",
            cfg.gdn_head_dim
        )));
    }
    if cfg.hc_count != HC_STREAMS {
        return Err(unsupported(format!(
            "hyper-connection stream count {} is not supported (expected {HC_STREAMS})",
            cfg.hc_count
        )));
    }
    if cfg.head_dim == 0 || cfg.head_dim > 256 || cfg.head_dim % 4 != 0 {
        return Err(unsupported(format!(
            "attention head_dim {} is not a multiple of four in the kernel range 4..=256",
            cfg.head_dim
        )));
    }
    if cfg.indexer_head_dim == 0 || cfg.indexer_head_dim > 256 || cfg.indexer_head_dim % 2 != 0 {
        return Err(unsupported(format!(
            "indexer head_dim {} is not an even value in the kernel range 2..=256",
            cfg.indexer_head_dim
        )));
    }
    if cfg.rope_dim == 0 || cfg.rope_dim % 2 != 0 || cfg.rope_dim > cfg.head_dim {
        return Err(unsupported(format!(
            "partial RoPE dim {} is not a positive even value <= head_dim {}",
            cfg.rope_dim, cfg.head_dim
        )));
    }
    if cfg.qsa_layers() > 0 {
        if cfg.rope_dim > cfg.indexer_head_dim {
            return Err(unsupported(format!(
                "partial RoPE dim {} exceeds indexer head dim {}",
                cfg.rope_dim, cfg.indexer_head_dim
            )));
        }
        if cfg.n_head_kv == 0 || cfg.n_head % cfg.n_head_kv != 0 {
            return Err(unsupported(format!(
                "query/kv head counts {} / {} are not divisible",
                cfg.n_head, cfg.n_head_kv
            )));
        }
        if cfg.indexer_compress_ratio == 0 || cfg.indexer_heads == 0 || cfg.indexer_budget == 0 {
            return Err(unsupported(
                "indexer heads/budget/compression ratio must be positive".into(),
            ));
        }
        let ratio = cfg.indexer_compress_ratio;
        let budget_blocks = cfg.indexer_budget / ratio;
        let max_attended = budget_blocks
            .saturating_mul(ratio)
            .saturating_add(ratio.saturating_sub(1));
        if max_attended > MAX_ATTENDED {
            return Err(unsupported(format!(
                "indexer budget {} with compression ratio {ratio} needs up to {max_attended} attended positions; the GPU attention kernel supports at most {MAX_ATTENDED}",
                cfg.indexer_budget
            )));
        }
    }
    if cfg.gdn_layers() > 0 {
        if cfg.gdn_head_dim == 0
            || cfg.gdn_k_heads == 0
            || cfg.gdn_v_heads == 0
            || cfg.gdn_v_heads % cfg.gdn_k_heads != 0
        {
            return Err(unsupported(format!(
                "gated-delta head geometry k_heads={} v_heads={} head_dim={} is invalid",
                cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_head_dim
            )));
        }
        if cfg.gdn_conv_kernel != 4 {
            return Err(unsupported(format!(
                "gated-delta convolution kernel {} is not supported (expected 4)",
                cfg.gdn_conv_kernel
            )));
        }
    }
    if cfg.n_expert == 0
        || cfg.n_expert_used == 0
        || cfg.n_expert_used > cfg.n_expert
        || cfg.n_ff_expert == 0
        || cfg.n_ff_shared == 0
    {
        return Err(unsupported(format!(
            "MoE geometry experts={} top_k={} ff={} shared_ff={} is invalid",
            cfg.n_expert, cfg.n_expert_used, cfg.n_ff_expert, cfg.n_ff_shared
        )));
    }
    if cfg.ple_layers.contains(&PLE_LAYER) && (cfg.ple_conv_kernel != 4 || cfg.ple_ngram_size == 0)
    {
        return Err(unsupported(format!(
            "PLE convolution kernel {} / n-gram stride {} is not supported",
            cfg.ple_conv_kernel, cfg.ple_ngram_size
        )));
    }
    Ok(())
}

/// Device-limit and byte-size accounting for one runner's GPU buffers.
#[derive(Debug)]
struct CapacitySizes {
    scratch_bytes: u64,
    state_bytes: u64,
    readback_bytes: u64,
    state: StateWords,
}

/// Size of the readback buffer with one row of logits per token of a chunk.
fn readback_words(cfg: &Qwen4ExpConfig) -> usize {
    LOGITS_READBACK_OFF + PREFILL_CHUNK_TOKENS * cfg.n_vocab.max(4)
}

fn check_gpu_buffer_limit(
    label: &str,
    bytes: u64,
    max_buffer_bytes: u64,
    max_binding_bytes: u64,
) -> Result<(), EngineError> {
    let limit = max_buffer_bytes.min(max_binding_bytes);
    if bytes == 0 || bytes > limit {
        return Err(EngineError::UnsupportedFeature(format!(
            "qwen4exp gpu: {label} needs {bytes} bytes, exceeding the adapter buffer/storage-binding limit {limit} bytes (max_buffer_size={max_buffer_bytes}, max_storage_buffer_binding_size={max_binding_bytes}); reduce --ctx-size / context capacity or the number of slots"
        )));
    }
    Ok(())
}

/// Positions in the input ring of the n-gram convolution.
fn ple_ring_positions(cfg: &Qwen4ExpConfig) -> usize {
    (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size + RECENT_POSITIONS
}

/// Positions in the ring of raw index keys, which fill one block.
fn index_ring_positions(cfg: &Qwen4ExpConfig) -> usize {
    cfg.indexer_compress_ratio.max(1) + RECENT_POSITIONS
}

/// Word layout of one recurrent layer in the delta-rule state buffer: the input
/// ring of the convolution, the state matrix per value head, and the journal of
/// `(key, value, gates)` per position and value head.
struct GdnStateLayout {
    matrix: usize,
    journal: usize,
    layer_words: usize,
}

impl GdnStateLayout {
    fn new(cfg: &Qwen4ExpConfig) -> Self {
        let hd = cfg.gdn_head_dim;
        let matrix = GDN_RING_POSITIONS * cfg.gdn_conv_channels();
        let journal = matrix + cfg.gdn_v_heads * hd * hd;
        Self {
            matrix,
            journal,
            layer_words: journal + RECENT_POSITIONS * cfg.gdn_v_heads * (2 * hd + 4),
        }
    }
}

/// Word counts of one sequence's state buffers. `draft` adds the attention cache
/// and the rings of the next-token prediction block.
#[derive(Clone, Copy, Debug)]
struct StateWords {
    /// Layers with an attention cache.
    layers: u64,
    /// Keys of one layer; values take as much again.
    kv: u64,
    /// Per-(position, kv_head) K and V f32 scales for `Int8` KV caches (0 for `F16`).
    kv_scales: u64,
    /// Pooled index keys of one layer.
    pooled: u64,
    /// Index scores of the blocks for every token of a pass.
    scores: u64,
    index_ring: u64,
    gdn: u64,
    ple_ring: u64,
    draft: u64,
    /// Rotary frequencies, then three axes per position.
    rope: u64,
}

impl StateWords {
    fn new(
        cfg: &Qwen4ExpConfig,
        capacity: usize,
        draft: bool,
        kv_type: crate::config::KvCacheType,
    ) -> Result<Self, EngineError> {
        let product = |label: &str, factors: &[usize]| {
            factors
                .iter()
                .try_fold(1u64, |words, &factor| words.checked_mul(factor as u64))
                .ok_or_else(|| EngineError::Inference(format!("{label} word count overflow")))
        };
        let attention_layers = cfg.qsa_layers() + draft as usize;
        let blocks = index_blocks(cfg, capacity);
        let idim = cfg.indexer_head_dim;
        let (kv, kv_scales) = match kv_type {
            crate::config::KvCacheType::F16 => (
                // Two half floats per word.
                product("KV cache", &[capacity, cfg.kv_dim()])?.div_ceil(2),
                0,
            ),
            crate::config::KvCacheType::Int8 => {
                if cfg.head_dim % 4 != 0 {
                    return Err(EngineError::UnsupportedFeature(format!(
                        "qwen4exp gpu: --kv-type int8 requires head_dim to be a multiple of 4 (got {})",
                        cfg.head_dim
                    )));
                }
                (
                    // Four signed bytes per word.
                    product("KV cache", &[capacity, cfg.kv_dim()])?.div_ceil(4),
                    // One f32 scale per (K, V) x kv_head per position.
                    product("KV scales", &[capacity, 2 * cfg.n_head_kv])?,
                )
            }
            other => {
                return Err(EngineError::UnsupportedFeature(format!(
                    "qwen4exp gpu: unsupported KV cache type {other}; use f16 or int8"
                )));
            }
        };
        Ok(Self {
            layers: attention_layers as u64,
            kv,
            kv_scales,
            pooled: product("indexer pool", &[blocks, idim])?.div_ceil(2),
            scores: product("index scores", &[blocks, PREFILL_CHUNK_TOKENS])?,
            index_ring: product(
                "indexer ring",
                &[attention_layers, index_ring_positions(cfg), idim],
            )?,
            gdn: product(
                "GDN state",
                &[cfg.gdn_layers(), GdnStateLayout::new(cfg).layer_words],
            )?,
            ple_ring: if cfg.ple_layers.contains(&PLE_LAYER) {
                product("PLE ring", &[cfg.hc_width(), ple_ring_positions(cfg)])?
            } else {
                0
            },
            draft: DRAFT_RING_WORDS as u64
                + if draft {
                    product("draft residuals", &[cfg.hc_width(), DRAFT_RING_POSITIONS])?
                } else {
                    0
                },
            rope: product("rotary table", &[3, capacity])? + cfg.rope_dim as u64 / 2,
        })
    }

    /// Every kind of buffer with its label, words and number of buffers.
    fn buffers(&self) -> [(&'static str, u64, u64); 9] {
        [
            ("sparse K or V cache", self.kv, 2 * self.layers),
            ("sparse KV scales", self.kv_scales, self.layers),
            ("indexer block pool", self.pooled, self.layers),
            ("index scores", self.scores, 1),
            ("indexer ring", self.index_ring, 1),
            ("GDN state", self.gdn, 1),
            ("PLE ring", self.ple_ring, 1),
            ("draft state", self.draft, 1),
            ("rotary table", self.rope, 1),
        ]
    }

    fn bytes(&self) -> u64 {
        self.buffers().iter().fold(0u64, |sum, (_, words, count)| {
            sum.saturating_add(words.saturating_mul(4 * count))
        })
    }
}

/// Attention cache of one layer: half-float or int8 keys and values per position,
/// optional per-head f32 absmax scales for int8, and a pooled index key per block.
struct AttentionCache {
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    scales: Option<wgpu::Buffer>,
    pooled: wgpu::Buffer,
}

/// The buffers whose size depends on the context capacity.
struct PositionBuffers {
    /// Attention layers in order, then the draft block.
    layers: Vec<AttentionCache>,
    /// Index scores per token of a pass and block.
    scores: wgpu::Buffer,
    /// Rotary frequencies, then the three axes of every position.
    rope: wgpu::Buffer,
}

impl PositionBuffers {
    fn in_vram(device: &wgpu::Device, state: &StateWords) -> Self {
        let buffer = |label: &str, words: u64| storage_buffer(device, label, words * 4);
        Self {
            layers: (0..state.layers)
                .map(|_| AttentionCache {
                    k: buffer("loki-qwen4-kv-k", state.kv),
                    v: buffer("loki-qwen4-kv-v", state.kv),
                    scales: (state.kv_scales > 0)
                        .then(|| buffer("loki-qwen4-kv-scales", state.kv_scales)),
                    pooled: buffer("loki-qwen4-pooled", state.pooled),
                })
                .collect(),
            scores: buffer("loki-qwen4-index-scores", state.scores),
            rope: buffer("loki-qwen4-rope", state.rope),
        }
    }

    /// Resize to `state`, keeping the first `rows` positions. No offset depends
    /// on the capacity, so a failure half way leaves a valid cache of the old
    /// capacity when growing.
    fn resize(
        &mut self,
        resize: &Resize<'_>,
        cfg: &Qwen4ExpConfig,
        state: &StateWords,
        kv_type: crate::config::KvCacheType,
        rows: usize,
        placement: Placement,
    ) -> Result<(), EngineError> {
        let scores =
            resize.allocate("loki-qwen4-index-scores", state.scores * 4, Placement::Vram)?;
        let rope = resize.allocate("loki-qwen4-rope", state.rope * 4, Placement::Vram)?;
        let kv_row_bytes = if kv_type == crate::config::KvCacheType::Int8 {
            cfg.kv_dim()
        } else {
            cfg.kv_dim() * 2
        };
        let kept = (rows * kv_row_bytes) as u64;
        let kept_scales = (rows * 2 * cfg.n_head_kv * 4) as u64;
        let kept_blocks = (index_blocks(cfg, rows) * cfg.indexer_head_dim * 2) as u64;
        for layer in &mut self.layers {
            let kv = state.kv * 4;
            resize.replace(&mut layer.k, "loki-qwen4-kv-k", kv, kept, placement)?;
            resize.replace(&mut layer.v, "loki-qwen4-kv-v", kv, kept, placement)?;
            // Per-head int8 scales are tiny and read on every attended token: keep in VRAM when possible.
            if let Some(scales) = &mut layer.scales {
                let bytes = state.kv_scales * 4;
                if resize
                    .replace(
                        scales,
                        "loki-qwen4-kv-scales",
                        bytes,
                        kept_scales,
                        Placement::Vram,
                    )
                    .is_err()
                {
                    resize.replace(
                        scales,
                        "loki-qwen4-kv-scales",
                        bytes,
                        kept_scales,
                        placement,
                    )?;
                }
            }
            // Every token reads the pooled keys of all blocks: worth some VRAM.
            let pooled = state.pooled * 4;
            let label = "loki-qwen4-pooled";
            let near = Placement::Vram;
            if resize
                .replace(&mut layer.pooled, label, pooled, kept_blocks, near)
                .is_err()
            {
                resize.replace(&mut layer.pooled, label, pooled, kept_blocks, placement)?;
            }
            resize.release_replaced();
        }
        self.scores = scores;
        self.rope = rope;
        Ok(())
    }
}

/// Validate that a context capacity fits the adapter's buffer/binding limits
/// and the u32 word offsets used by the kernels, returning the exact per-slot
/// byte sizes for budget accounting.
fn validate_gpu_capacity(
    cfg: &Qwen4ExpConfig,
    capacity: usize,
    draft: bool,
    kv_type: crate::config::KvCacheType,
    max_buffer_bytes: u64,
    max_binding_bytes: u64,
) -> Result<CapacitySizes, EngineError> {
    if capacity == 0 {
        return Err(EngineError::Inference(
            "qwen4exp context capacity must be positive".into(),
        ));
    }
    let state = StateWords::new(cfg, capacity, draft, kv_type)?;
    for (label, words, _) in state.buffers() {
        if words > u32::MAX as u64 {
            return Err(EngineError::UnsupportedFeature(format!(
                "qwen4exp gpu: {label} for context capacity {capacity} needs {words} words, exceeding u32 word offsets; reduce --ctx-size"
            )));
        }
    }
    // build_scratch validates u32 word offsets and all activation/logits sizes.
    let so = build_scratch(cfg, draft)?;
    let scratch_bytes = so.total_words as u64 * 4 * PREFILL_CHUNK_TOKENS as u64;
    check_gpu_buffer_limit(
        "activation scratch/logits arena",
        scratch_bytes,
        max_buffer_bytes,
        max_binding_bytes,
    )?;
    for (label, words, _) in state.buffers() {
        if words > 0 {
            check_gpu_buffer_limit(label, words * 4, max_buffer_bytes, max_binding_bytes)?;
        }
    }
    let router_rb_bytes = ((cfg.n_expert_used.max(1) + 1) * PREFILL_CHUNK_TOKENS).max(4) as u64 * 4;
    let results_rb_bytes = readback_words(cfg) as u64 * 4;
    for (label, bytes) in [
        ("router readback buffer", router_rb_bytes),
        ("results readback buffer", results_rb_bytes),
    ] {
        check_gpu_buffer_limit(label, bytes, max_buffer_bytes, max_binding_bytes)?;
    }
    let readback_bytes = router_rb_bytes + results_rb_bytes;
    Ok(CapacitySizes {
        scratch_bytes,
        state_bytes: state.bytes(),
        readback_bytes,
        state,
    })
}

impl Qwen4ExpGpuShared {
    /// Load the architecture's dense weights into VRAM, build the wgpu
    /// pipelines and allocate the routed-expert cache.
    ///
    /// `capacity` is the KV/state context capacity per slot and `slots` the
    /// number of engine slots (used only for VRAM budget accounting). `draft`
    /// also loads the next-token prediction block for speculative decoding; see
    /// [`Self::can_draft`].
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: Qwen4ExpConfig,
        capacity: usize,
        slots: usize,
        vram_budget_mib: Option<u64>,
        moe_cache_mib: Option<u64>,
        draft: bool,
    ) -> Result<Arc<Self>, EngineError> {
        Self::new_with_kv_type(
            gguf,
            cfg,
            capacity,
            slots,
            vram_budget_mib,
            moe_cache_mib,
            draft,
            crate::config::KvCacheType::F16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_kv_type(
        gguf: Arc<GgufFile>,
        cfg: Qwen4ExpConfig,
        capacity: usize,
        slots: usize,
        vram_budget_mib: Option<u64>,
        moe_cache_mib: Option<u64>,
        draft: bool,
        kv_type: crate::config::KvCacheType,
    ) -> Result<Arc<Self>, EngineError> {
        validate_gpu_geometry(&cfg)?;
        if capacity == 0 {
            return Err(EngineError::Inference(
                "qwen4exp context capacity must be positive".into(),
            ));
        }
        if slots == 0 {
            return Err(EngineError::Inference(
                "qwen4exp GPU runner needs at least one slot".into(),
            ));
        }
        let (adapter, device, queue) = create_gpu_device()
            .map_err(|e| EngineError::Inference(format!("qwen4exp gpu: {e}")))?;
        let limits = device.limits();
        let max_buffer_bytes = limits.max_buffer_size;
        let max_storage_bind = limits.max_storage_buffer_binding_size as u64;
        let max_binding_bytes = max_buffer_bytes.min(max_storage_bind);
        let cap_sizes = validate_gpu_capacity(
            &cfg,
            capacity,
            draft,
            kv_type,
            max_buffer_bytes,
            max_binding_bytes,
        )?;
        // Catch wgpu validation/OOM errors as clean EngineErrors instead of
        // letting the uncaptured-error handler panic (e.g. VRAM exhaustion on
        // a card smaller than the requested expert cache).
        let scope = ErrorScope::new(&device);
        let hidden = cfg.n_embd;
        let width = cfg.hc_width();
        let hd = cfg.gdn_head_dim;
        let k_heads = cfg.gdn_k_heads;
        let v_heads = cfg.gdn_v_heads;
        let per_key = v_heads / k_heads.max(1);
        let perm: Vec<usize> = (0..v_heads)
            .map(|h| (h % per_key) * k_heads + h / per_key)
            .collect();

        let mut pool = DensePool::default();
        #[derive(PartialEq)]
        enum Use {
            Any,
            /// All inputs start at multiples of four, as the BF16 kernels need.
            Aligned,
            /// The output head.
            Head,
        }
        // Tensors with the same type and columns become one matrix.
        let mut add_matrix = |names: &[&str], used: Use| -> Result<usize, EngineError> {
            let mut kind: Option<GemvKind> = None;
            let mut cols_total: usize = 0;
            let mut rows_total: usize = 0;
            let mut payload: Vec<u8> = Vec::new();
            for name in names {
                let info = gguf
                    .tensor(name)
                    .ok_or_else(|| EngineError::MissingTensor((*name).to_string()))?;
                let cols = info.ne(0) as usize;
                let rows = info.rows() as usize;
                let bytes = gguf.tensor_bytes(name)?;
                let this_kind = match info.ty {
                    GgmlType::Q8_0 => GemvKind::Q8_0,
                    GgmlType::F32 => GemvKind::F32,
                    GgmlType::BF16 => GemvKind::F32,
                    other => {
                        return Err(EngineError::UnsupportedFeature(format!(
                            "qwen4exp gpu: dense tensor '{name}' uses unsupported type {other:?}"
                        )))
                    }
                };
                match kind {
                    None => {
                        kind = Some(this_kind);
                        cols_total = cols;
                    }
                    Some(k) => {
                        if k != this_kind || cols != cols_total {
                            return Err(EngineError::Inference(format!(
                                "qwen4exp gpu: cannot concatenate dense tensor '{name}' (kind {this_kind:?}, cols {cols}) with kind {k:?}, cols {cols_total}"
                            )));
                        }
                    }
                }
                let row_bytes = this_kind.row_bytes(cols).map_err(EngineError::Inference)?;
                if row_bytes % 4 != 0 {
                    return Err(EngineError::Inference(format!(
                        "qwen4exp gpu: tensor '{name}' row stride {row_bytes} is not word-aligned"
                    )));
                }
                match info.ty {
                    GgmlType::Q8_0 | GgmlType::F32 => {
                        let expected = rows.checked_mul(row_bytes).ok_or_else(|| {
                            EngineError::Inference("tensor byte size overflow".into())
                        })?;
                        if bytes.len() != expected {
                            return Err(EngineError::Inference(format!(
                                "qwen4exp gpu: tensor '{name}' has {} bytes, expected {expected}",
                                bytes.len()
                            )));
                        }
                        payload.extend_from_slice(bytes);
                    }
                    GgmlType::BF16 => {
                        let expected = rows
                            .checked_mul(cols)
                            .and_then(|n| n.checked_mul(2))
                            .ok_or_else(|| {
                                EngineError::Inference("tensor byte size overflow".into())
                            })?;
                        if bytes.len() != expected {
                            return Err(EngineError::Inference(format!(
                                "qwen4exp gpu: BF16 tensor '{name}' has {} bytes, expected {expected}",
                                bytes.len()
                            )));
                        }
                        for pair in bytes.chunks_exact(2) {
                            let bits = u16::from_le_bytes([pair[0], pair[1]]);
                            payload.extend_from_slice(&bf16_to_f32(bits).to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
                rows_total = rows_total.saturating_add(rows);
            }
            let mut kind =
                kind.ok_or_else(|| EngineError::Inference("empty dense tensor list".into()))?;
            if kind == GemvKind::F32 && used == Use::Aligned && cols_total % 8 == 0 {
                if let Some(packed) = pack_bf16(&payload) {
                    (kind, payload) = (GemvKind::Bf16, packed);
                }
            }
            if payload.len() as u64 > max_binding_bytes {
                return Err(EngineError::UnsupportedFeature(format!(
                    "qwen4exp gpu: dense tensor group '{}' ({} bytes) exceeds the adapter buffer/storage-binding limit {max_binding_bytes} (max_buffer_size={max_buffer_bytes}, max_storage_buffer_binding_size={max_storage_bind})",
                    names.join("+"),
                    payload.len()
                )));
            }
            if kind == GemvKind::Q8_0 {
                payload = pack_q8_0(&payload, cols_total);
                if used == Use::Head {
                    payload = split_halves(&payload, rows_total, cols_total);
                    kind = GemvKind::Q8Halves;
                }
            }
            Ok(pool.add(
                &device,
                &queue,
                (kind, rows_total, cols_total),
                payload,
                CHUNK_TARGET_BYTES.min(max_binding_bytes),
            ))
        };

        let mut aux = AuxBuilder::new();
        let mut layers: Vec<LayerW> = Vec::with_capacity(cfg.n_layer + 1);
        let (mut gdn_layers, mut qsa_layers) = (0usize, 0usize);
        for layer in 0..cfg.n_layer + draft as usize {
            let p = format!("blk.{layer}.");
            let attn_hc_norm =
                aux.push_f32(&read_vec(&gguf, &format!("{p}hc_attn_norm.weight"), width)?);
            let ffn_hc_norm =
                aux.push_f32(&read_vec(&gguf, &format!("{p}hc_ffn_norm.weight"), width)?);
            let shexp_score_off = aux.push_f32(&read_vec(
                &gguf,
                &format!("{p}ffn_gate_inp_shexp.weight"),
                hidden,
            )?);

            let p0 = format!("{p}hc_attn_down_inject.weight");
            let hc_attn_down = add_matrix(&[&p0], Use::Any)?;
            let p0 = format!("{p}hc_attn_up.weight");
            let hc_attn_up = add_matrix(&[&p0], Use::Any)?;
            let p0 = format!("{p}hc_ffn_down_inject.weight");
            let hc_ffn_down = add_matrix(&[&p0], Use::Any)?;
            let p0 = format!("{p}hc_ffn_up.weight");
            let hc_ffn_up = add_matrix(&[&p0], Use::Any)?;

            let mixer = if layer == cfg.n_layer || cfg.is_qsa(layer) {
                let q_norm_off = aux.push_f32(&read_vec(
                    &gguf,
                    &format!("{p}attn_q_norm.weight"),
                    cfg.head_dim,
                )?);
                let k_norm_off = aux.push_f32(&read_vec(
                    &gguf,
                    &format!("{p}attn_k_norm.weight"),
                    cfg.head_dim,
                )?);
                let iq_norm_off = aux.push_f32(&read_vec(
                    &gguf,
                    &format!("{p}indexer.q_norm.weight"),
                    cfg.indexer_head_dim,
                )?);
                let ik_norm_off = aux.push_f32(&read_vec(
                    &gguf,
                    &format!("{p}indexer.k_norm.weight"),
                    cfg.indexer_head_dim,
                )?);
                let n0 = format!("{p}attn_q.weight");
                let n1 = format!("{p}attn_k.weight");
                let n2 = format!("{p}attn_v.weight");
                let attn_qkv = add_matrix(&[n0.as_str(), n1.as_str(), n2.as_str()], Use::Any)?;
                let n0 = format!("{p}attn_output.weight");
                let attn_out = add_matrix(&[n0.as_str()], Use::Any)?;
                let n0 = format!("{p}indexer.q_proj.weight");
                let n1 = format!("{p}indexer.k_proj.weight");
                let indexer_qk = add_matrix(&[n0.as_str(), n1.as_str()], Use::Aligned)?;
                MixerW::Qsa(QsaLayerW {
                    attn_qkv,
                    attn_out,
                    indexer_qk,
                    q_norm_off,
                    k_norm_off,
                    iq_norm_off,
                    ik_norm_off,
                })
            } else {
                let raw_a = read_vec(&gguf, &format!("{p}ssm_a"), v_heads)?;
                let mut ssm_a = vec![0.0f32; v_heads];
                for (h, dst) in ssm_a.iter_mut().enumerate() {
                    let value = raw_a[perm[h]];
                    if !value.is_finite() || value >= 0.0 {
                        return Err(EngineError::UnsupportedFeature(format!(
                            "{p}ssm_a[{h}] = {value}; expected a strictly negative decay rate"
                        )));
                    }
                    *dst = value;
                }
                let raw_dt = read_vec(&gguf, &format!("{p}ssm_dt.bias"), v_heads)?;
                let dt_bias: Vec<f32> = perm.iter().map(|&row| raw_dt[row]).collect();
                let norm = read_vec(&gguf, &format!("{p}ssm_norm.weight"), hd)?;
                let channels = cfg.gdn_conv_channels();
                let raw_conv = read_vec(&gguf, &format!("{p}ssm_conv1d.weight"), channels * 4)?;
                let key_dim = cfg.gdn_key_dim();
                let mut conv_taps = vec![0.0f32; channels * 4];
                for c in 0..channels {
                    let stored = if c < 2 * key_dim {
                        c
                    } else {
                        let r = c - 2 * key_dim;
                        2 * key_dim + perm[r / hd] * hd + r % hd
                    };
                    conv_taps[c * 4..c * 4 + 4]
                        .copy_from_slice(&raw_conv[stored * 4..stored * 4 + 4]);
                }
                let ssma_off = aux.push_f32(&ssm_a);
                let dt_bias_off = aux.push_f32(&dt_bias);
                let ssm_norm_off = aux.push_f32(&norm);
                let conv_taps_off = aux.push_f32(&conv_taps);
                let n0 = format!("{p}attn_qkv_gate.weight");
                let n1 = format!("{p}ssm_beta_alpha.weight");
                let qkv_beta = add_matrix(&[n0.as_str(), n1.as_str()], Use::Any)?;
                let n0 = format!("{p}ssm_out.weight");
                let ssm_out = add_matrix(&[n0.as_str()], Use::Any)?;
                MixerW::Gdn(GdnLayerW {
                    qkv_beta,
                    ssm_out,
                    ssma_off,
                    dt_bias_off,
                    ssm_norm_off,
                    conv_taps_off,
                })
            };

            let n0 = format!("{p}ffn_gate_inp.weight");
            let n1 = format!("{p}ffn_gate_inp_shexp.weight");
            let same_layout = match (gguf.tensor(&n0), gguf.tensor(&n1)) {
                (Some(router), Some(score)) => {
                    router.ty == score.ty && router.ne(0) == score.ne(0) && score.rows() == 1
                }
                _ => false,
            };
            let gate_inp = if same_layout {
                add_matrix(&[n0.as_str(), n1.as_str()], Use::Aligned)?
            } else {
                add_matrix(&[n0.as_str()], Use::Aligned)?
            };
            let n0 = format!("{p}ffn_gate_shexp.weight");
            let n1 = format!("{p}ffn_up_shexp.weight");
            let sh_gateup = add_matrix(&[n0.as_str(), n1.as_str()], Use::Any)?;
            let n0 = format!("{p}ffn_down_shexp.weight");
            let sh_down = add_matrix(&[n0.as_str()], Use::Any)?;
            let gate_exps = ExpertTensor::new(
                &gguf,
                &format!("{p}ffn_gate_exps.weight"),
                cfg.n_expert,
                cfg.n_ff_expert,
            )?;
            let up_exps = ExpertTensor::new(
                &gguf,
                &format!("{p}ffn_up_exps.weight"),
                cfg.n_expert,
                cfg.n_ff_expert,
            )?;
            let down_exps = ExpertTensor::new(
                &gguf,
                &format!("{p}ffn_down_exps.weight"),
                cfg.n_expert,
                hidden,
            )?;
            if gate_exps.kind != up_exps.kind || gate_exps.cols != up_exps.cols {
                return Err(EngineError::Inference(format!(
                    "qwen4exp gpu: layer {layer} gate/up expert tensors differ in layout"
                )));
            }
            let slot_need = align4(gate_exps.sub_bytes)
                + align4(up_exps.sub_bytes)
                + align4(down_exps.sub_bytes);
            let same_kind = match mixer {
                MixerW::Gdn(_) => &mut gdn_layers,
                MixerW::Qsa(_) => &mut qsa_layers,
            };
            let mixer_index = *same_kind;
            *same_kind += 1;
            if let Some(previous) = layers.last_mut() {
                previous.next_norm = attn_hc_norm;
            }
            layers.push(LayerW {
                attn_hc_norm,
                ffn_hc_norm,
                hc_attn_down,
                hc_attn_up,
                hc_ffn_down,
                hc_ffn_up,
                mixer,
                mixer_index,
                next_norm: 0,
                moe: MoeW {
                    gate_inp,
                    shexp_score_off,
                    sh_gateup,
                    sh_down,
                    gate_exps,
                    up_exps,
                    down_exps,
                    slot_need,
                    top_k: if layer < cfg.n_layer {
                        cfg.n_expert_used
                    } else {
                        cfg.n_expert_used.min(DRAFT_EXPERTS)
                    },
                },
            });
        }

        let info = gguf
            .tensor(EMBEDDING)
            .ok_or_else(|| EngineError::MissingTensor(EMBEDDING.to_string()))?;
        if info.ne(0) as usize != hidden || info.rows() as usize != cfg.n_vocab {
            return Err(EngineError::Inference(format!(
                "tensor '{EMBEDDING}' has shape {}x{}, expected {hidden}x{}",
                info.ne(0),
                info.rows(),
                cfg.n_vocab
            )));
        }
        let n0 = "output.weight";
        let output = add_matrix(&[n0], Use::Head)?;
        let n0 = "output_hc_down.weight";
        let out_hc_down = add_matrix(&[n0], Use::Any)?;
        let n0 = "output_hc_up.weight";
        let out_hc_up = add_matrix(&[n0], Use::Any)?;
        layers[cfg.n_layer - 1].next_norm =
            aux.push_f32(&read_vec(&gguf, "output_hc_norm.weight", width)?);

        let ple = if cfg.ple_layers.contains(&PLE_LAYER) {
            let p = format!("blk.{PLE_LAYER}.");
            let norm_key =
                aux.push_f32(&read_vec(&gguf, &format!("{p}ple_norm_key.weight"), width)?);
            let norm_query = aux.push_f32(&read_vec(
                &gguf,
                &format!("{p}ple_norm_query.weight"),
                width,
            )?);
            let norm_conv = aux.push_f32(&read_vec(
                &gguf,
                &format!("{p}ple_norm_conv.weight"),
                width,
            )?);
            let bytes = gguf.tensor_bytes(&format!("{p}ple_conv1d.weight"))?;
            let expected = width * 4 * 2;
            if bytes.len() != expected {
                return Err(EngineError::Inference(format!(
                    "tensor '{p}ple_conv1d.weight' has {} bytes, expected {expected}",
                    bytes.len()
                )));
            }
            let mut conv = vec![0.0f32; width * 4];
            for c in 0..width {
                for j in 0..4 {
                    let off = (c * 4 + j) * 2;
                    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    conv[c * 4 + j] = bf16_to_f32(bits);
                }
            }
            let conv_taps = aux.push_f32(&conv);
            let n0 = format!("{p}ple_key.weight");
            let n1 = format!("{p}ple_value.weight");
            let keyvalue = add_matrix(&[n0.as_str(), n1.as_str()], Use::Any)?;
            Some(PleW {
                keyvalue,
                norm_key,
                norm_query,
                norm_conv,
                conv_taps,
            })
        } else {
            None
        };
        let mut mtp = None;
        if draft {
            let p = format!("blk.{}.nextn.", cfg.n_layer);
            let mut norm = |name: &str, len: usize| {
                Ok::<_, EngineError>(aux.push_f32(&read_vec(
                    &gguf,
                    &format!("{p}{name}.weight"),
                    len,
                )?))
            };
            let embedding_norm = norm("enorm", hidden)?;
            let residual_norm = norm("hnorm", width)?;
            layers[cfg.n_layer].next_norm = norm("hc_head_norm", width)?;
            let row_bytes = GemvKind::Q8_0.row_bytes(hidden);
            if let (GgmlType::Q8_0, Ok(row_bytes)) = (info.ty, row_bytes) {
                if let Some(embedding) = host_copy(&device, gguf.tensor_bytes(EMBEDDING)?) {
                    mtp = Some(MtpW {
                        embedding,
                        embedding_row_bytes: row_bytes as u32,
                        embedding_norm,
                        residual_norm,
                        proj: add_matrix(&[&format!("{p}eh_proj.weight")], Use::Any)?,
                        head_hc_down: add_matrix(&[&format!("{p}hc_head_down.weight")], Use::Any)?,
                        head_hc_up: add_matrix(&[&format!("{p}hc_head_up.weight")], Use::Any)?,
                    });
                }
            }
        }
        drop(add_matrix);

        // ---- expert cache sizing ----
        let slot_bytes = layers
            .iter()
            .map(|l| l.moe.slot_need)
            .max()
            .unwrap_or(0)
            .max(4);
        check_gpu_buffer_limit(
            "routed expert slot",
            slot_bytes as u64,
            max_buffer_bytes,
            max_storage_bind,
        )?;
        let routed_total: u64 = layers
            .iter()
            .map(|l| {
                l.moe
                    .gate_exps
                    .total_bytes
                    .saturating_add(l.moe.up_exps.total_bytes)
                    .saturating_add(l.moe.down_exps.total_bytes)
            })
            .sum();
        let top_k = cfg.n_expert_used.max(1) as u64;
        let active_bytes = top_k
            .checked_mul(slot_bytes as u64)
            .ok_or_else(|| EngineError::Inference("active expert buffer size overflow".into()))?;
        let batch_active_bytes = active_bytes
            .checked_mul(PREFILL_CHUNK_TOKENS as u64)
            .ok_or_else(|| {
                EngineError::Inference("batched active expert buffer size overflow".into())
            })?;
        for (label, bytes) in [
            ("active expert buffer", active_bytes),
            ("batched active expert buffer", batch_active_bytes),
        ] {
            check_gpu_buffer_limit(label, bytes, max_buffer_bytes, max_storage_bind)?;
        }
        let min_align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let uniform_stride = (min_align.max(256) + 255) / 256 * 256;
        let arena_slots = (UNIFORM_ARENA_BYTES / uniform_stride).max(BATCH_UNIFORM_SLOTS as u64);
        let arena_bytes = arena_slots * uniform_stride;
        if uniform_stride * BATCH_UNIFORM_SLOTS as u64 > arena_bytes {
            return Err(EngineError::UnsupportedFeature(
                "qwen4exp gpu: uniform alignment exceeds the uniform arena".into(),
            ));
        }
        let state_slot_bytes = cap_sizes.state_bytes;
        let scratch_bytes = cap_sizes.scratch_bytes;
        let readback_bytes = cap_sizes.readback_bytes;
        let per_slot = state_slot_bytes
            .checked_add(scratch_bytes)
            .and_then(|v| v.checked_add(active_bytes))
            .and_then(|v| v.checked_add(batch_active_bytes))
            .and_then(|v| v.checked_add(readback_bytes))
            .ok_or_else(|| EngineError::Inference("per-slot GPU memory size overflow".into()))?;
        let slots_u64 = slots as u64;
        let slots_total = per_slot
            .checked_mul(slots_u64)
            .ok_or_else(|| EngineError::Inference("slot GPU memory size overflow".into()))?;
        let aux_bytes = (aux.words.len() as u64).saturating_mul(4);
        let perm_bytes = (perm.len() as u64).saturating_mul(4);
        pool.flush(&device, &queue);
        let dense_bytes = pool.bytes();
        let shared_fixed = dense_bytes
            .checked_add(aux_bytes)
            .and_then(|v| v.checked_add(perm_bytes))
            .and_then(|v| v.checked_add(16)) // dummy buffer
            .and_then(|v| v.checked_add(arena_bytes))
            .ok_or_else(|| EngineError::Inference("shared GPU memory size overflow".into()))?;
        let min_cache = top_k
            .checked_mul(slot_bytes as u64)
            .ok_or_else(|| EngineError::Inference("minimum expert cache size overflow".into()))?;
        let effective_budget_mib = vram_budget_mib.unwrap_or_else(|| {
            let budget =
                crate::gpu_memory::default_vram_budget_mib(DEFAULT_QWEN4_VRAM_BUDGET_MIB, false);
            budget - DRIVER_MIB.min(budget / 16)
        });
        if effective_budget_mib == 0 {
            return Err(EngineError::UnsupportedFeature(
                "qwen4exp gpu: --vram-budget-mib must be positive".into(),
            ));
        }
        let budget = effective_budget_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| {
                EngineError::UnsupportedFeature(
                    "qwen4exp gpu: --vram-budget-mib overflows bytes".into(),
                )
            })?;
        let floor = shared_fixed
            .checked_add(slots_total)
            .and_then(|v| v.checked_add(min_cache))
            .ok_or_else(|| EngineError::Inference("GPU VRAM budget arithmetic overflow".into()))?;
        if budget < floor {
            let source = if vram_budget_mib.is_some() {
                format!("--vram-budget-mib {effective_budget_mib}")
            } else {
                format!("the default VRAM budget {effective_budget_mib} MiB (--vram-budget-mib not set)")
            };
            return Err(EngineError::UnsupportedFeature(format!(
                "qwen4exp gpu: {source} is too small: dense weights {:.1} MiB + uniform arena {:.1} MiB + {} slot(s) x (state {:.1} + scratch/logits {:.1} + active experts {:.1} + prefill experts {:.1} + readback {:.1}) MiB + minimum {top_k}-slot expert cache {:.1} MiB = {:.1} MiB; raise --vram-budget-mib or lower --ctx-size / slots",
                dense_bytes as f64 / 1048576.0,
                arena_bytes as f64 / 1048576.0,
                slots,
                state_slot_bytes as f64 / 1048576.0,
                scratch_bytes as f64 / 1048576.0,
                active_bytes as f64 / 1048576.0,
                batch_active_bytes as f64 / 1048576.0,
                readback_bytes as f64 / 1048576.0,
                min_cache as f64 / 1048576.0,
                floor as f64 / 1048576.0,
            )));
        }
        let avail = budget - shared_fixed - slots_total;
        let cache_bytes = match moe_cache_mib {
            Some(0) => {
                return Err(EngineError::UnsupportedFeature(
                    "qwen4exp gpu: --moe-expert-cache-mib 0 disables the routed expert cache; use --device cpu or a positive cache budget".into(),
                ))
            }
            Some(c) => {
                if c > MAX_QWEN4_EXPERT_CACHE_MIB {
                    return Err(EngineError::UnsupportedFeature(format!(
                        "qwen4exp gpu: --moe-expert-cache-mib {c} exceeds the supported maximum {MAX_QWEN4_EXPERT_CACHE_MIB} MiB"
                    )));
                }
                let requested = mib(c);
                if requested > avail {
                    let source = if vram_budget_mib.is_some() {
                        format!("--vram-budget-mib {effective_budget_mib}")
                    } else {
                        format!("the default VRAM budget {effective_budget_mib} MiB")
                    };
                    return Err(EngineError::UnsupportedFeature(format!(
                        "qwen4exp gpu: --moe-expert-cache-mib {c} exceeds the VRAM left by {source} after dense weights, arena, scratch and per-slot state ({:.1} MiB available for the expert cache)",
                        avail as f64 / 1048576.0
                    )));
                }
                requested
            }
            None => avail.min(mib(DEFAULT_QWEN4_EXPERT_CACHE_MIB)),
        };
        if cache_bytes < min_cache {
            return Err(EngineError::UnsupportedFeature(format!(
                "qwen4exp gpu: expert cache budget {:.1} MiB is too small for the {} slots required by top-{} routing ({:.1} MiB); lower --ctx-size / dense footprint or raise --vram-budget-mib",
                cache_bytes as f64 / 1048576.0,
                top_k,
                top_k,
                min_cache as f64 / 1048576.0
            )));
        }
        // Without staging buffers the managed cache can also use their share.
        let managed_bytes = match moe_cache_mib {
            Some(_) => cache_bytes,
            None => {
                budget - shared_fixed - slots_u64 * (per_slot - active_bytes - batch_active_bytes)
            }
        };
        let room =
            budget - shared_fixed - slots_u64 * (per_slot - active_bytes - batch_active_bytes);
        let plan_slots =
            |bytes| GpuExperts::plan_slots(&device, &cfg, &layers, bytes, max_binding_bytes);
        // Long passes take the place of a few experts, if there is any to spare.
        let with_long = many::Plan::new(&limits, &cfg, &layers, &pool, output, mtp.is_some())
            .and_then(|plan| {
                let bytes = managed_bytes.min(room.checked_sub(plan.bytes())?);
                Some((plan_slots(bytes)?, Some(plan)))
            });
        let planned = with_long.or_else(|| Some((plan_slots(managed_bytes)?, None)));
        let mut long_plan = None;
        let managed = match planned {
            Some((slots, long)) => {
                long_plan = long;
                GpuExperts::new(&device, &queue, &gguf, &cfg, &layers, slots)?
            }
            None => None,
        };
        let (experts, total_slots, cache_alloc, host_expert_bytes) = match managed {
            Some(experts) => {
                let (slots, bytes, host) = (
                    experts.slots * layers.len(),
                    experts.cache_bytes(),
                    experts.host_bytes(),
                );
                (ExpertStore::Managed(experts), slots, bytes, host)
            }
            None => {
                let total_slots = (cache_bytes / slot_bytes as u64) as usize;
                let cache = ExpertCache::new(
                    &device,
                    total_slots,
                    slot_bytes,
                    max_buffer_bytes.min(max_storage_bind),
                )?;
                let cache_alloc = cache.allocated_bytes();
                if cache_alloc != (total_slots as u64).saturating_mul(slot_bytes as u64) {
                    return Err(EngineError::Inference(
                        "qwen4exp gpu: expert cache allocated size mismatch".into(),
                    ));
                }
                (
                    ExpertStore::Staged(Mutex::new(cache)),
                    total_slots,
                    cache_alloc,
                    0,
                )
            }
        };
        let is_managed = matches!(experts, ExpertStore::Managed(_));
        if !is_managed {
            // Drafting chains passes on the GPU, which has to find its experts.
            mtp = None;
            long_plan = None;
        }
        // Per-slot staging buffers exist only when the CPU stages experts.
        let (active_bytes, batch_active_bytes) = if is_managed {
            (0, 0)
        } else {
            (active_bytes, batch_active_bytes)
        };

        let aux_buf = storage_init(&device, "loki-qwen4-aux", bytemuck::cast_slice(&aux.words));
        let perm_u32: Vec<u32> = perm.iter().map(|&v| v as u32).collect();
        let perm_buf = storage_init(&device, "loki-qwen4-perm", bytemuck::cast_slice(&perm_u32));
        let dummy = storage_init(&device, "loki-qwen4-dummy", &[0u8; 16]);
        let uniform_arena = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-qwen4-uniform-arena"),
            size: arena_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ---- bind group layout + pipelines (shared universal layout) ----
        let mut bgl_entries: Vec<wgpu::BindGroupLayoutEntry> = Vec::with_capacity(9);
        bgl_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: None,
            },
            count: None,
        });
        for binding in 1..=8u32 {
            bgl_entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-qwen4-bgl"),
            entries: &bgl_entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-qwen4-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let gemv_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-qwen4-gemv"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/qwen4_gemv.wgsl").into()),
        });
        let quant_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-qwen4-quant"),
            source: wgpu::ShaderSource::Wgsl(quant_shader_source().into()),
        });
        let cache_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-qwen4-expert-cache"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/qwen4_expert_cache.wgsl").into(),
            ),
        });
        let ops_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-qwen4-ops"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/qwen4_ops.wgsl").into()),
        });
        let mut pipes: HashMap<&'static str, wgpu::ComputePipeline> = HashMap::new();
        for entry in [
            "gemm_f32",
            "experts_gate_up_f32",
            "experts_down_f32",
            "hc_up_mix_f32",
        ] {
            pipes.insert(entry, make_pipe(&device, &layout, &gemv_module, entry));
        }
        let dense_entries = [DENSE_Q8_0, DENSE_F32, DENSE_BF16];
        let dense_entries = dense_entries.iter().flatten().flatten().flatten();
        let head_entries = HEAD_EXACT.iter().chain(&HEAD_UPPER).chain(&HEAD_REFINE);
        let token_entries = HC_UP_MIX_Q8_0.iter().chain(head_entries);
        for &entry in dense_entries.chain(token_entries).chain(&["head_limits"]) {
            pipes.insert(entry, make_pipe(&device, &layout, &quant_module, entry));
        }
        for entry in [
            "experts_gate_up4_q8_0",
            "experts_gate_up4_q4k",
            "experts_gate_up4_q5k",
            "experts_gate_up4_q6k",
            "experts_down8_q8_0",
            "experts_down8_q4k",
            "experts_down8_q5k",
            "experts_down8_q6k",
        ] {
            pipes.insert(entry, make_pipe(&device, &layout, &quant_module, entry));
        }
        for entry in ["expert_resolve", "expert_fetch"] {
            pipes.insert(entry, make_pipe(&device, &layout, &cache_module, entry));
        }
        for entry in [
            "rms_norm_groups",
            "gdn_step",
            "hc_write_norm",
            "ple_norm_gate",
            "ple_gate_rmsnorm",
            "ple_conv_write",
            "qsa_q_norm_rope_gate",
            "qsa_k_norm_rope_store",
            "qsa_k_norm_rope_store_i8",
            "indexer_q_norm_rope",
            "indexer_pool",
            "indexer_select_attended",
            "indexer_radix_init",
            "indexer_radix_hist",
            "indexer_radix_step",
            "indexer_radix_count",
            "indexer_radix_prefix",
            "indexer_radix_emit",
            "moe_route_select",
            "moe_combine_hc_norm",
            "mtp_input",
            "mtp_save_residual",
            "hc_mix",
            "gated_product",
            "embed_streams",
            "select_spans",
            "select_greedy",
        ] {
            pipes.insert(entry, make_pipe(&device, &layout, &ops_module, entry));
        }
        for (scores, tokens) in INDEX_SCORES {
            let source = attention_source(&cfg, tokens)
                .replace("fn indexer_scores(", &format!("fn {scores}("));
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("loki-qwen4-attention"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            for entry in [
                "qsa_attention",
                "qsa_attention_i8",
                "qsa_attention_join",
                scores,
            ] {
                pipes
                    .entry(entry)
                    .or_insert_with(|| make_pipe(&device, &layout, &module, entry));
            }
        }
        let long = long_plan.map(|plan| {
            plan.add_pipelines(&device, &layout, &mut pipes);
            plan.allocate(&device)
        });

        // Resolve the allocation/validation error scopes: wgpu errors during
        // buffer creation/shader compilation become clean EngineErrors here
        // instead of hitting the uncaptured-error panic handler.
        let _ = device.poll(wgpu::Maintain::Wait);
        scope.finish().map_err(|error| match error.validation {
            Some(error) => EngineError::Inference(format!(
                "qwen4exp gpu: wgpu validation error while preparing the model: {error}"
            )),
            None => EngineError::UnsupportedFeature(format!(
                "qwen4exp gpu: GPU VRAM allocation failed while uploading weights/expert cache ({error}); lower --moe-expert-cache-mib/--vram-budget-mib, lower --ctx-size, or use --device cpu"
            )),
        })?;

        let layout_info = Qwen4ExpGpuLayout {
                backend: "wgpu hybrid".to_string(),
                adapter: adapter.name.clone(),
                device_type: adapter.device_type.clone(),
                api: adapter.backend.clone(),
                full_gpu: false,
                hybrid: true,
                dense_vram_bytes: dense_bytes,
                expert_cache_bytes: cache_alloc,
                expert_cache_slots: total_slots,
                expert_slot_bytes: slot_bytes as u64,
                gpu_managed_experts: is_managed,
                host_expert_bytes,
                routed_expert_bytes_total: routed_total,
                configured_capacity: capacity,
                state_vram_bytes_per_slot: state_slot_bytes,
                scratch_vram_bytes_per_slot: scratch_bytes,
                active_expert_bytes: active_bytes,
                batch_active_expert_bytes: batch_active_bytes,
                prompt_vram_bytes: long.as_ref().map_or(0, many::LongPasses::bytes),
                gpu_ops: vec![
                    "dense Q8_0/F32/BF16 GEMV with fused epilogues plus batched dense GEMM (embedding, hyper-connection, GDN/QSA/PLE projections, shared expert, router logits, output head)".into(),
                    "GPU router softmax, top-k selection and weight renormalization".into(),
                    "RMSNorm/L2Norm, partial RoPE, SiLU/sigmoid/gating (batched across prefill chunk tokens)".into(),
                    "hyper-connection mixing/injection/write (fused down|inject GEMV, up+mix kernel, write+norm)".into(),
                    "GDN depthwise convolution, gated delta-rule recurrence, gated output norm".into(),
                    "QSA attention, indexer q/k RoPE, block pooling, block scoring, GPU top-k block selection and attended-position construction (batched attention across prefill chunk tokens)".into(),
                    "PLE key/value projections, stream gate, dilated convolution and injection".into(),
                    "routed and shared MoE experts via fused weight-concatenated/rank-batched raw Q4_K/Q5_K/Q6_K/Q8_0/F32 GEMV kernels".into(),
                    if is_managed {
                        "expert cache lookup, replacement and fetches from host-visible memory".into()
                    } else {
                        "copies of cached experts into the active buffers".into()
                    },
                ],
                cpu_ops: [
                    Some("PLE n-gram id hashing and 14 GiB table row gather (lookup_rows on host mmap/RAM)"),
                    (!is_managed).then_some("expert cache LRU decisions from a per-layer readback of the top-k router indices, and staging of missing experts from the host mmap"),
                    Some("sampling and the final logits readback"),
                ]
                .into_iter()
                .flatten()
                .map(String::from)
                .collect(),
            };

        let readers = rayon::ThreadPoolBuilder::new()
            .num_threads(NGRAM_READERS)
            .thread_name(|n| format!("loki-ngram-{n}"))
            .build()
            .map_err(|e| EngineError::Inference(format!("qwen4exp gpu: n-gram readers: {e}")))?;
        let shared = Arc::new(Self {
            readers,
            device: Arc::clone(&device),
            queue: Arc::clone(&queue),
            cfg,
            kv_type,
            gguf,
            bgl,
            _layout: layout,
            pipes,
            dummy,
            aux: aux_buf,
            perm: perm_buf,
            weights: pool,
            layers,
            output,
            out_hc_down,
            out_hc_up,
            ple,
            mtp,
            experts,
            long,
            layout_info,
            dense_bytes,
            uniform_arena,
            uniform_stride,
            uniform_cursor: Mutex::new(0),
            bg_cache: Mutex::new(HashMap::new()),
        });
        Ok(shared)
    }

    /// Report the GPU/hybrid memory layout.
    pub fn layout(&self) -> &Qwen4ExpGpuLayout {
        &self.layout_info
    }

    /// Whether [`Qwen4ExpGpuRunner::draft`] is available: the prediction block was
    /// requested, its embedding type is supported and the GPU manages experts.
    pub fn can_draft(&self) -> bool {
        self.mtp.is_some()
    }

    /// Dense weight bytes resident in VRAM.
    pub fn dense_bytes(&self) -> u64 {
        self.dense_bytes
    }

    /// Routed-expert cache counters `(hits, misses, uploaded_bytes)` since load.
    pub fn cache_stats(&self) -> (u64, u64, u64) {
        match &self.experts {
            ExpertStore::Staged(cache) => cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stats(),
            ExpertStore::Managed(experts) => *experts
                .stats
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        }
    }

    /// Number of cached bind groups currently held (diagnostics/tests).
    #[doc(hidden)]
    pub fn cached_bind_group_count(&self) -> usize {
        self.bg_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    fn reserve_uniform_region(&self) -> u64 {
        let reserve = self.uniform_stride * BATCH_UNIFORM_SLOTS as u64;
        let arena_size = self.uniform_arena.size();
        // Fast path: never hold the cursor mutex across a device wait.
        {
            let mut cur = self
                .uniform_cursor
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if *cur + reserve <= arena_size {
                let base = *cur;
                *cur += reserve;
                return base;
            }
        }
        let _ = self.device.poll(wgpu::Maintain::Wait);
        let mut cur = self
            .uniform_cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if *cur + reserve > arena_size {
            *cur = 0;
        }
        let base = *cur;
        *cur += reserve;
        base
    }

    fn forget_bind_groups(&self, gpu_id: u64) {
        self.bg_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .retain(|key, _| key[0] != gpu_id as usize);
    }

    fn bind_group_for(&self, gpu_id: u64, buffers: [&wgpu::Buffer; 8]) -> Arc<wgpu::BindGroup> {
        let key: [usize; 9] = [
            gpu_id as usize,
            buffers[0] as *const wgpu::Buffer as usize,
            buffers[1] as *const wgpu::Buffer as usize,
            buffers[2] as *const wgpu::Buffer as usize,
            buffers[3] as *const wgpu::Buffer as usize,
            buffers[4] as *const wgpu::Buffer as usize,
            buffers[5] as *const wgpu::Buffer as usize,
            buffers[6] as *const wgpu::Buffer as usize,
            buffers[7] as *const wgpu::Buffer as usize,
        ];
        let mut cache = self
            .bg_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(bg) = cache.get(&key) {
            return Arc::clone(bg);
        }
        let mut entries: Vec<wgpu::BindGroupEntry> = Vec::with_capacity(9);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.uniform_arena,
                offset: 0,
                size: std::num::NonZeroU64::new(self.uniform_stride),
            }),
        });
        for (i, buf) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: buf.as_entire_binding(),
            });
        }
        let bg = Arc::new(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-qwen4-bg"),
            layout: &self.bgl,
            entries: &entries,
        }));
        cache.insert(key, Arc::clone(&bg));
        bg
    }

    /// Architecture configuration.
    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }
}

/// Scratch arena offsets (f32/u32 word units) inside one runner's buffer.
#[derive(Clone, Copy)]
struct ScratchOffsets {
    stack: u32,
    mixed: u32,
    mixed2: u32,
    y: u32,
    xnorm: u32,
    hc_low: u32,
    hc_raw: u32,
    qkv: u32,
    beta_alpha: u32,
    x_tiled: u32,
    q_gate_raw: u32,
    q_normed: u32,
    gate_sig: u32,
    k_raw: u32,
    v_raw: u32,
    iq_raw: u32,
    iq: u32,
    ik_raw: u32,
    positions: u32,
    select_scratch: u32,
    attn_out: u32,
    /// What the `ATTENTION_SPLITS` workgroups for a head of keys have found.
    attn_partial: u32,
    router_logits: u32,
    sh_h: u32,
    sh_down: u32,
    dot: u32,
    exp_h_all: u32,
    exp_down_tmp: u32,
    top_w: u32,
    ple_emb: u32,
    ple_key: u32,
    ple_value: u32,
    ple_gate: u32,
    ple_gated: u32,
    ple_gated_normed: u32,
    logits: u32,
    /// Draft block input per stream: normalized embedding, normalized residual.
    draft_in: u32,
    draft_logits: u32,
    spans: u32,
    /// Limit and activation norm of the output head, see `head_limits`.
    head_limits: u32,
    routes: u32,
    /// GPU-managed experts: cache slot per rank of a chunk, fetch list (count and
    /// `(expert, slot)` pairs) and `EXPERT_STAT_WORDS` counters (base token slot
    /// only).
    expert_slots: u32,
    expert_fetch: u32,
    expert_stats: u32,
    total_words: u32,
}

impl ScratchOffsets {
    /// The same layout in the scratch slot of another token of a pass.
    fn token(&self, slot: usize) -> Self {
        let delta = slot as u32 * self.total_words;
        Self {
            stack: self.stack + delta,
            mixed: self.mixed + delta,
            mixed2: self.mixed2 + delta,
            y: self.y + delta,
            xnorm: self.xnorm + delta,
            hc_low: self.hc_low + delta,
            hc_raw: self.hc_raw + delta,
            qkv: self.qkv + delta,
            beta_alpha: self.beta_alpha + delta,
            x_tiled: self.x_tiled + delta,
            q_gate_raw: self.q_gate_raw + delta,
            q_normed: self.q_normed + delta,
            gate_sig: self.gate_sig + delta,
            k_raw: self.k_raw + delta,
            v_raw: self.v_raw + delta,
            iq_raw: self.iq_raw + delta,
            iq: self.iq + delta,
            ik_raw: self.ik_raw + delta,
            positions: self.positions + delta,
            select_scratch: self.select_scratch + delta,
            attn_out: self.attn_out + delta,
            attn_partial: self.attn_partial + delta,
            router_logits: self.router_logits + delta,
            sh_h: self.sh_h + delta,
            sh_down: self.sh_down + delta,
            dot: self.dot + delta,
            exp_h_all: self.exp_h_all + delta,
            exp_down_tmp: self.exp_down_tmp + delta,
            top_w: self.top_w + delta,
            ple_emb: self.ple_emb + delta,
            ple_key: self.ple_key + delta,
            ple_value: self.ple_value + delta,
            ple_gate: self.ple_gate + delta,
            ple_gated: self.ple_gated + delta,
            ple_gated_normed: self.ple_gated_normed + delta,
            logits: self.logits + delta,
            draft_in: self.draft_in + delta,
            draft_logits: self.draft_logits + delta,
            spans: self.spans + delta,
            head_limits: self.head_limits + delta,
            routes: self.routes + delta,
            expert_slots: self.expert_slots + delta,
            expert_fetch: self.expert_fetch + delta,
            expert_stats: self.expert_stats + delta,
            total_words: self.total_words,
        }
    }
}

/// The activations of a pass: a slot of `so.total_words` words for every token.
#[derive(Clone, Copy)]
struct Work<'a> {
    scratch: &'a wgpu::Buffer,
    so: ScratchOffsets,
    /// Set for a pass that takes the kernels for many tokens.
    long: Option<&'a many::LongPasses>,
}

/// What a product does with its results: nothing (0), SiLU after a multiplication (1),
/// a sigmoid (2) or 1 for only the first rows (3); the factor and these rows.
type Epilogue = (u32, f32, u32);

impl Work<'_> {
    /// The slots from the one of another token on.
    fn token(&self, slot: usize) -> Self {
        Self {
            so: self.so.token(slot),
            ..*self
        }
    }
}

/// Index blocks of `capacity` positions.
fn index_blocks(cfg: &Qwen4ExpConfig, capacity: usize) -> usize {
    capacity / cfg.indexer_compress_ratio.max(1) + 1
}

fn build_scratch(cfg: &Qwen4ExpConfig, draft: bool) -> Result<ScratchOffsets, EngineError> {
    let hidden = cfg.n_embd;
    let width = cfg.hc_width();
    let vdim = cfg.gdn_value_dim();
    let channels = cfg.gdn_conv_channels();
    let qdim = cfg.q_dim();
    let kvdim = cfg.kv_dim();
    let iqdim = cfg.indexer_q_dim();
    let idim = cfg.indexer_head_dim;
    let mut cur: u64 = 0;
    macro_rules! alloc {
        ($n:expr) => {{
            let off = cur;
            cur = cur
                .checked_add($n as u64)
                .ok_or_else(|| EngineError::Inference("scratch arena size overflow".into()))?;
            if cur > u32::MAX as u64 {
                return Err(EngineError::UnsupportedFeature(
                    "qwen4exp gpu: activation scratch arena exceeds u32 word offsets".into(),
                ));
            }
            off as u32
        }};
    }
    // Kernels read activations as vec4s: regions start on multiples of four.
    macro_rules! alloc4 {
        ($n:expr) => {{
            cur = cur.next_multiple_of(4);
            alloc!($n)
        }};
    }
    let streams = cfg.hc_count;
    let stack = alloc4!(width);
    let mixed = alloc4!(hidden);
    let mixed2 = alloc4!(hidden);
    let y = alloc4!(hidden);
    let xnorm = alloc4!(width);
    let lowrank = cfg.hc_lowrank;
    // The concatenated down|inject projection writes low-rank outputs followed
    // by the `streams` injection rows in one GEMV.
    let hc_low = alloc4!(lowrank + streams);
    let hc_raw = hc_low + lowrank as u32;
    let qkv = alloc4!(channels + vdim);
    let beta_alpha = alloc!(2 * cfg.gdn_v_heads);
    let x_tiled = alloc4!(vdim);
    // QSA fused-projection output rows must stay contiguous: q_gate|k|v and
    // iq|ik.
    let q_gate_raw = alloc4!(2 * qdim);
    let k_raw = alloc!(kvdim);
    let v_raw = alloc!(kvdim);
    let q_normed = alloc4!(qdim);
    let gate_sig = alloc4!(qdim);
    let iq_raw = alloc4!(iqdim);
    let ik_raw = alloc!(idim);
    let iq = alloc4!(iqdim);
    let positions = alloc!(MAX_ATTENDED);
    let select_scratch = alloc4!(INDEXER_RADIX_SCRATCH_WORDS);
    let attn_out = alloc4!(qdim);
    // Results for up to three more queries than there are, then two values for each.
    let partial = (cfg.n_head / cfg.n_head_kv).next_multiple_of(4) * (cfg.head_dim + 2);
    let attn_partial = alloc4!(cfg.n_head_kv * ATTENTION_SPLITS * partial);
    // The router matrix may carry the shared-expert score as its last row.
    let router_logits = alloc!(cfg.n_expert);
    let dot = alloc!(1);
    let top_k = cfg.n_expert_used.max(1);
    // The shared expert follows the routed ranks.
    let exp_h_all = alloc4!(top_k * cfg.n_ff_expert);
    let sh_h = alloc!(cfg.n_ff_shared);
    let exp_down_tmp = alloc4!(top_k * hidden);
    let sh_down = alloc!(hidden);
    let top_w = alloc!(top_k);
    let ple_emb = alloc4!(hidden);
    let ple_key = alloc4!(width);
    let ple_value = alloc!(hidden);
    let ple_gate = alloc!(HC_STREAMS);
    let ple_gated = alloc!(width);
    let ple_gated_normed = alloc!(width);
    let logits = alloc!(cfg.n_vocab);
    let draft_in = alloc4!(if draft { 2 * width } else { 0 });
    let draft_logits = alloc!(if draft { cfg.n_vocab } else { 0 });
    let spans = alloc!(3 * cfg.n_vocab.div_ceil(SELECT_SPAN));
    let head_limits = alloc!(2);
    // Contiguous top-k index slots for one pass (one row per token), in the slot
    // of its first token.
    let routes = alloc!(PREFILL_CHUNK_TOKENS * (top_k + 1));
    let expert_slots = alloc!(PREFILL_CHUNK_TOKENS * top_k);
    let expert_fetch = alloc!(1 + 2 * PREFILL_CHUNK_TOKENS * top_k);
    let expert_stats = alloc!(EXPERT_STAT_WORDS);
    // Token slots of a prefill chunk are `total_words` apart.
    let _ = alloc4!(0);
    Ok(ScratchOffsets {
        stack,
        mixed,
        mixed2,
        y,
        xnorm,
        hc_low,
        hc_raw,
        qkv,
        beta_alpha,
        x_tiled,
        q_gate_raw,
        q_normed,
        gate_sig,
        k_raw,
        v_raw,
        iq_raw,
        iq,
        ik_raw,
        positions,
        select_scratch,
        attn_out,
        attn_partial,
        router_logits,
        sh_h,
        sh_down,
        dot,
        exp_h_all,
        exp_down_tmp,
        top_w,
        ple_emb,
        ple_key,
        ple_value,
        ple_gate,
        ple_gated,
        ple_gated_normed,
        logits,
        draft_in,
        draft_logits,
        spans,
        head_limits,
        routes,
        expert_slots,
        expert_fetch,
        expert_stats,
        total_words: cur as u32,
    })
}

/// GPU/hybrid runner for one sequence slot of Qwen4-35B-A3B.
pub struct Qwen4ExpGpuRunner {
    shared: Arc<Qwen4ExpGpuShared>,
    gpu_id: u64,
    capacity: usize,
    pos: usize,
    tokens: Vec<u32>,
    /// Logits of the last pass that produced any, one row per position.
    logits: Vec<f32>,
    /// Tokens folded into the stored delta-rule state, and one past the last
    /// position ever written; see `rewind`.
    committed: usize,
    written: usize,
    /// The draft block has seen the positions before `draft_pos`. From position
    /// `ahead_from` on it saw `ahead`, which the target may not confirm.
    draft_pos: usize,
    ahead_from: usize,
    ahead: Vec<u32>,
    /// Last submission of each prompt pass that may still run, oldest first.
    queued: VecDeque<wgpu::SubmissionIndex>,
    scratch: wgpu::Buffer,
    gdn_state: wgpu::Buffer,
    cache: PositionBuffers,
    index_ring: wgpu::Buffer,
    ple_ring: wgpu::Buffer,
    draft_state: wgpu::Buffer,
    checkpoints: Checkpoints,
    images: PromptImages,
    active_experts: wgpu::Buffer,
    batch_experts: wgpu::Buffer,
    router_rb: wgpu::Buffer,
    results_rb: wgpu::Buffer,
    so: ScratchOffsets,
    fail_next_readback: Cell<bool>,
    fail_next_staging: Cell<bool>,
}

impl InVram for Qwen4ExpGpuRunner {
    fn gpu(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.shared.device, &self.shared.queue)
    }

    fn rows(&self) -> Vec<Rows<'_>> {
        let cfg = &self.shared.cfg;
        let kv_row = if self.shared.kv_type == crate::config::KvCacheType::Int8 {
            cfg.kv_dim() as u64
        } else {
            cfg.kv_dim() as u64 * 2
        };
        let scale_row = (2 * cfg.n_head_kv * 4) as u64;
        let keys = cfg.indexer_head_dim as u64 * 2;
        let mut out = Vec::with_capacity(self.cache.layers.len() * 4);
        for cache in &self.cache.layers {
            out.push(Rows::new(&cache.k, kv_row));
            out.push(Rows::new(&cache.v, kv_row));
            if let Some(scales) = &cache.scales {
                out.push(Rows::new(scales, scale_row));
            }
            out.push(Rows::of_groups(
                &cache.pooled,
                keys,
                cfg.indexer_compress_ratio,
            ));
        }
        out
    }

    fn state(&self, _pos: usize, _marks: Marks) -> Vec<(&wgpu::Buffer, u64)> {
        let state = [
            &self.gdn_state,
            &self.index_ring,
            &self.ple_ring,
            &self.draft_state,
        ];
        state.map(|buffer| (buffer, buffer.size())).to_vec()
    }

    /// Tokens folded into the recurrent state, one past the last position ever written, and
    /// what the draft block has seen for certain.
    fn marks(&self) -> Marks {
        let seen = if self.ahead.is_empty() {
            self.draft_pos
        } else {
            self.draft_pos.min(self.ahead_from)
        };
        [self.committed, self.written, seen].map(|mark| mark as u32)
    }

    fn checkpoints(&self) -> Option<&Checkpoints> {
        Some(&self.checkpoints)
    }

    fn at(&self) -> usize {
        self.pos
    }

    fn go_on(&mut self, tokens: &[u32], known: usize, marks: Marks) {
        self.checkpoints.forget_after(known);
        if !self.images.is_empty() {
            self.set_images(PromptImages::default());
        }
        self.queued.clear();
        self.pos = tokens.len();
        self.tokens = tokens.to_vec();
        self.set_marks(marks);
    }

    fn winds_back(&self, pos: usize) -> bool {
        pos >= self.committed && self.written - pos <= RECENT_POSITIONS
    }
}

impl Drop for Qwen4ExpGpuRunner {
    fn drop(&mut self) {
        // Bind groups cached for this runner pin its private buffers (scratch,
        // state, KV, active experts, readbacks). Drop them so a finished slot
        // releases its VRAM even while other slots share the same GpuShared.
        self.shared.forget_bind_groups(self.gpu_id);
    }
}

impl Qwen4ExpGpuRunner {
    pub fn from_shared(
        shared: Arc<Qwen4ExpGpuShared>,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        if capacity == 0 {
            return Err(EngineError::Inference(
                "qwen4exp context capacity must be positive".into(),
            ));
        }
        if capacity > shared.layout_info.configured_capacity {
            return Err(EngineError::Inference(format!(
                "qwen4exp gpu: runner capacity {capacity} exceeds the shared model capacity {} accounted for by the VRAM budget; start with that capacity and call `resize`",
                shared.layout_info.configured_capacity
            )));
        }
        let cfg = shared.cfg.clone();
        let device = &shared.device;
        let limits = device.limits();
        let max_buffer_bytes = limits.max_buffer_size;
        let max_storage_bind = limits.max_storage_buffer_binding_size as u64;
        let max_binding_bytes = max_buffer_bytes.min(max_storage_bind);
        let draft = shared.mtp.is_some();
        let state = validate_gpu_capacity(
            &cfg,
            capacity,
            draft,
            shared.kv_type,
            max_buffer_bytes,
            max_binding_bytes,
        )?
        .state;
        let so = build_scratch(&cfg, draft)?;
        let scope = ErrorScope::new(device);
        let scratch = storage_buffer(
            device,
            "loki-qwen4-scratch",
            so.total_words as u64 * 4 * PREFILL_CHUNK_TOKENS as u64,
        );
        let state_buffer = |label: &str, words: u64| storage_buffer(device, label, words * 4);
        let gdn_state = state_buffer("loki-qwen4-gdn-state", state.gdn);
        let cache = PositionBuffers::in_vram(device, &state);
        let index_ring = state_buffer("loki-qwen4-index-ring", state.index_ring);
        let ple_ring = state_buffer("loki-qwen4-ple-ring", state.ple_ring);
        let draft_state = state_buffer("loki-qwen4-draft-state", state.draft);
        let active_bytes = shared.layout_info.active_expert_bytes;
        let active_experts = storage_buffer(device, "loki-qwen4-active-experts", active_bytes);
        let batch_experts = storage_buffer(
            device,
            "loki-qwen4-batch-experts",
            active_bytes * PREFILL_CHUNK_TOKENS as u64,
        );
        let router_rb = readback_buffer(
            device,
            "loki-qwen4-router-rb",
            ((cfg.n_expert_used.max(1) + 1) * PREFILL_CHUNK_TOKENS).max(4),
        );
        let results_rb = readback_buffer(device, "loki-qwen4-results-rb", readback_words(&cfg));
        let _ = device.poll(wgpu::Maintain::Wait);
        scope.finish().map_err(|error| match error.validation {
            Some(error) => EngineError::Inference(format!(
                "qwen4exp gpu: wgpu validation error while allocating runner state: {error}"
            )),
            None => EngineError::UnsupportedFeature(format!(
                "qwen4exp gpu: GPU VRAM allocation failed while creating runner state ({error}); lower --ctx-size / slots or use --device cpu"
            )),
        })?;
        let logits = vec![0.0f32; cfg.n_vocab];
        let mut runner = Self {
            gpu_id: NEXT_RUNNER_ID.fetch_add(1, Ordering::Relaxed),
            shared,
            capacity,
            pos: 0,
            tokens: Vec::new(),
            logits,
            committed: 0,
            written: 0,
            draft_pos: 0,
            ahead_from: 0,
            ahead: Vec::new(),
            queued: VecDeque::new(),
            scratch,
            gdn_state,
            cache,
            index_ring,
            ple_ring,
            draft_state,
            checkpoints: Checkpoints::default(),
            images: PromptImages::default(),
            active_experts,
            batch_experts,
            router_rb,
            results_rb,
            so,
            fail_next_readback: Cell::new(false),
            fail_next_staging: Cell::new(false),
        };
        runner.write_rope_table();
        runner.reset_state_gpu()?;
        Ok(runner)
    }

    /// The activations of passes of a few tokens.
    fn work(&self) -> Work<'_> {
        Work {
            scratch: &self.scratch,
            so: self.so,
            long: None,
        }
    }

    pub fn reset(&mut self) {
        let _ = self.reset_state_gpu();
        if !self.images.is_empty() {
            self.set_images(PromptImages::default());
        }
    }

    fn set_images(&mut self, images: PromptImages) {
        self.images = images;
        self.write_rope_positions(0);
    }

    /// Make room for `capacity` positions, keeping the current sequence. More
    /// positions than reserved at load time live in host memory.
    pub fn resize(&mut self, capacity: usize) -> Result<(), EngineError> {
        if capacity == self.capacity || capacity < self.pos {
            return Ok(());
        }
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let state = StateWords::new(cfg, capacity, self.can_draft(), shared.kv_type)?;
        let placement = if capacity <= shared.layout_info.configured_capacity {
            Placement::Vram
        } else {
            Placement::Host
        };
        let old = self.capacity;
        let rows = self.written.min(old).min(capacity);
        // While shrinking, some buffers may already be small.
        self.capacity = old.min(capacity);
        self.queued.clear();
        // Bind groups are found by the address of their buffers and keep the
        // replaced ones alive.
        shared.forget_bind_groups(self.gpu_id);
        let resize = Resize::begin(&shared.device, &shared.queue);
        self.cache
            .resize(&resize, cfg, &state, shared.kv_type, rows, placement)?;
        resize.release_replaced();
        self.capacity = capacity;
        self.write_rope_table();
        Ok(())
    }

    fn write_rope_table(&self) {
        let cfg = &self.shared.cfg;
        let inv_freq = rope_inv_freq(cfg.rope_theta, cfg.rope_dim);
        self.shared
            .queue
            .write_buffer(&self.cache.rope, 0, bytemuck::cast_slice(&inv_freq));
        self.write_rope_positions(0);
    }

    /// Update the rotary table for the tokens from position `from` on.
    fn write_rope_positions(&self, from: usize) {
        let table: Vec<[u32; 3]> = (from..self.capacity)
            .map(|pos| self.images.rope_position(pos))
            .collect();
        let at = (self.shared.cfg.rope_dim / 2 + from * 3) * 4;
        self.shared
            .queue
            .write_buffer(&self.cache.rope, at as u64, bytemuck::cast_slice(&table));
    }

    fn reset_state_gpu(&mut self) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let mut batch = Batch::new(&shared, self.gpu_id);
        // Everything else is indexed by position and written before it is read.
        batch.encoder.clear_buffer(&self.gdn_state, 0, None);
        shared.queue.write_buffer(
            &self.scratch,
            self.so.expert_stats as u64 * 4,
            &[0u8; EXPERT_STAT_WORDS * 4],
        );
        batch.submit()?;
        self.checkpoints.forget_after(0);
        self.pos = 0;
        self.committed = 0;
        self.written = 0;
        self.draft_pos = 0;
        self.ahead.clear();
        self.tokens.clear();
        Ok(())
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.shared.cfg
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn kv_type(&self) -> crate::config::KvCacheType {
        self.shared.kv_type
    }

    pub fn kv_type_label(&self) -> &'static str {
        self.shared.kv_type.as_str()
    }

    pub fn kv_bytes(&self) -> usize {
        self.state_bytes_at(self.capacity)
    }

    pub fn state_bytes_at(&self, capacity: usize) -> usize {
        StateWords::new(
            &self.shared.cfg,
            capacity,
            self.can_draft(),
            self.shared.kv_type,
        )
        .map_or(usize::MAX, |state| state.bytes() as usize)
    }

    /// Logits after the last forwarded token.
    pub fn logits(&self) -> &[f32] {
        &self.logits[self.logits.len() - self.shared.cfg.n_vocab..]
    }

    /// Whether [`Self::draft`] is available.
    pub fn can_draft(&self) -> bool {
        self.shared.can_draft()
    }

    pub fn gpu_layout(&self) -> &Qwen4ExpGpuLayout {
        self.shared.layout()
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        self.forward_tokens(&[token], pos, pos + 1, LogitRows::Last)?;
        Ok(self.logits())
    }

    /// Start a prompt whose image tokens take `embeds` for their embeddings and
    /// `positions` for the rotary embedding of all its tokens.
    pub fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
        embeds: &[(usize, &[f32])],
        positions: &[[u32; 3]],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        self.set_images(PromptImages::new(
            embeds,
            positions,
            self.shared.cfg.n_embd,
        )?);
        self.prefill_batch(tokens, start_pos, need_last_logits)
    }

    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if tokens.is_empty() && need_last_logits {
            return Err(EngineError::Inference(
                "qwen4exp prefill of zero tokens cannot produce logits".into(),
            ));
        }
        let want = if need_last_logits {
            LogitRows::Last
        } else {
            LogitRows::None
        };
        self.forward_tokens(tokens, start_pos, start_pos + tokens.len(), want)?;
        Ok(need_last_logits.then(|| self.logits().to_vec()))
    }

    /// Forward up to [`PREFILL_CHUNK_TOKENS`] tokens, of which only the first is
    /// final (`rewind` drops the others at no cost), and predict what follows
    /// each of them: see [`Speculation`]. Drafts need [`Self::can_draft`]; up to
    /// `chain` more follow the draft after the last token. With `need_logits`,
    /// [`Self::logit_rows`] holds a row per token.
    pub fn speculate(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        chain: usize,
        need_logits: bool,
    ) -> Result<Speculation, EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::Inference(
                "qwen4exp speculation needs a token to continue from".into(),
            ));
        }
        self.check_position(start_pos, tokens.len())?;
        let tokens = &tokens[..self.pass_len(start_pos, tokens.len())];
        let want = LogitRows::Speculate { chain, need_logits };
        if need_logits {
            self.logits.clear();
        }
        let rings = match self.forward_pass(tokens, start_pos + 1, want) {
            Ok(rings) => rings,
            Err(error) => {
                self.reset();
                return Err(error);
            }
        };
        let after = |t: usize| start_pos + t + 1;
        let greedy: Vec<u32> = (0..tokens.len()).map(|t| rings.token(after(t)).0).collect();
        if (0..tokens.len()).any(|t| !rings.token(after(t)).1.is_finite()) {
            self.reset();
            return Err(EngineError::Inference(
                "qwen4exp gpu: the logits have no greatest value".into(),
            ));
        }
        let drafted = self.draft_pos.saturating_sub(start_pos + 1);
        Ok(Speculation {
            drafts: (0..drafted)
                .map(|t| rings.candidate(after(t) + 1))
                .collect(),
            chain: (0..self.chain_len(start_pos + tokens.len(), chain))
                .take(if drafted == tokens.len() { chain } else { 0 })
                .map(|i| rings.candidate(after(tokens.len()) + 1 + i))
                .collect(),
            greedy,
            lists: Vec::new(),
        })
    }

    /// Rows of logits of the last pass that read any, `n_vocab` per token.
    pub fn logit_rows(&self) -> &[f32] {
        &self.logits
    }

    fn check_position(&mut self, start_pos: usize, tokens: usize) -> Result<(), EngineError> {
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "qwen4exp position mismatch: expected {start_pos}, runner is at {}",
                self.pos
            )));
        }
        let end = start_pos
            .checked_add(tokens)
            .ok_or_else(|| EngineError::Inference("qwen4exp position overflow".into()))?;
        if end > self.capacity {
            self.reset();
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }
        Ok(())
    }

    /// Forward `tokens` in as few passes as possible. Tokens before position
    /// `keep` are final. An error resets the sequence.
    fn forward_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        keep: usize,
        want: LogitRows,
    ) -> Result<(), EngineError> {
        self.check_position(start_pos, tokens.len())?;
        let mut rest = tokens;
        while !rest.is_empty() {
            let final_tokens = keep.saturating_sub(self.pos).min(rest.len());
            if let (Some(len), true) = (
                self.long_pass_len(final_tokens),
                matches!(want, LogitRows::None | LogitRows::Last),
            ) {
                let (pass, after) = rest.split_at(len);
                let last = want == LogitRows::Last && after.is_empty();
                if let Err(error) = self.forward_long(pass, last) {
                    self.reset();
                    return Err(error);
                }
                rest = after;
                continue;
            }
            let (pass, after) = rest.split_at(self.pass_len(self.pos, rest.len()));
            let rows = match want {
                LogitRows::Last if !after.is_empty() => LogitRows::None,
                rows => rows,
            };
            let keep = keep.min(self.pos + pass.len());
            if let Err(error) = self.forward_pass(pass, keep, rows) {
                self.reset();
                return Err(error);
            }
            rest = after;
        }
        Ok(())
    }

    /// Drop the tokens from position `pos` on. This only moves the position back
    /// when the dropped tokens followed the first token of the last `speculate`;
    /// otherwise the recurrent state is rebuilt from the retained tokens.
    pub fn rewind(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Inference(format!(
                "qwen4exp rewind position {pos} exceeds current position {}",
                self.pos
            )));
        }
        if pos == self.pos {
            return Ok(());
        }
        let tokens = self.tokens[..pos].to_vec();
        let mut images = self.images.clone();
        let start = self.wind_back(pos)?;
        if start == 0 && !images.is_empty() {
            images.truncate(pos);
            self.set_images(images);
        }
        self.forward_tokens(&tokens[start..], start, pos, LogitRows::None)
    }

    /// Keep a copy of the state at this position, so that [`Self::wind_back`] can
    /// return to it.
    pub fn checkpoint(&mut self) {
        let shared = &self.shared;
        let state = [
            &self.gdn_state,
            &self.index_ring,
            &self.ple_ring,
            &self.draft_state,
        ];
        let marks = self.marks();
        self.checkpoints
            .save(&shared.device, &shared.queue, self.pos, &state, marks);
    }

    /// Go back to `pos` or, if its state is gone, to the last checkpoint before
    /// it, or to the start. Returns the position reached.
    pub fn wind_back(&mut self, pos: usize) -> Result<usize, EngineError> {
        if pos >= self.pos {
            return Ok(self.pos);
        }
        let mut reached = pos;
        if self.winds_back(pos) {
            self.checkpoints.forget_after(pos);
            self.draft_pos = self.draft_pos.min(pos);
        } else {
            let shared = &self.shared;
            let state = [
                &self.gdn_state,
                &self.index_ring,
                &self.ple_ring,
                &self.draft_state,
            ];
            let restored = self
                .checkpoints
                .restore(&shared.device, &shared.queue, pos, &state);
            let Some((saved, marks)) = restored else {
                self.reset_state_gpu()?;
                if !self.images.is_empty() {
                    self.set_images(PromptImages::default());
                }
                return Ok(0);
            };
            reached = saved;
            self.set_marks(marks);
        }
        self.pos = reached;
        self.tokens.truncate(reached);
        if self.images.truncate(pos) {
            self.write_rope_positions(pos);
        }
        Ok(reached)
    }

    /// The state is that of `marks` again.
    fn set_marks(&mut self, marks: Marks) {
        [self.committed, self.written, self.draft_pos] = marks.map(|mark| mark as usize);
        self.ahead.clear();
    }

    /// Diagnostics hook: force the next logits/router readback to fail so
    /// callers can verify that a mid-forward error rolls the slot back.
    #[doc(hidden)]
    pub fn debug_arm_readback_failure(&mut self) {
        self.fail_next_readback.set(true);
    }

    /// Diagnostics hook: force the next expert staging pass to fail after it
    /// has acquired cache slots so callers can verify cache invalidation.
    #[doc(hidden)]
    pub fn debug_arm_staging_failure(&mut self) {
        self.fail_next_staging.set(true);
    }

    /// Diagnostics hook: verify a failed `Batch::submit` clears pending records
    /// and uniform bytes and leaves the batch reusable.
    #[doc(hidden)]
    pub fn debug_batch_error_clears_pending(&self) -> Result<bool, EngineError> {
        let shared = Arc::clone(&self.shared);
        let mut batch = Batch::new(&shared, self.gpu_id);
        let d = &shared.dummy;
        // A dispatch without heads to normalize.
        let buffers = [&self.scratch, &self.scratch, d, d, d, d, d, d];
        batch.ops("gdn_step", OpParams::new(), buffers, (1, 1));
        // Q4K is not a dense GEMV kind; this records a batch error.
        let weight = Matrix {
            buf: d,
            kind: GemvKind::Q4K,
            rows: 1,
            cols: 1,
            base: 0,
            scales: 0,
            lower: 0,
            bounds: 0,
        };
        batch.gemm(weight, &self.scratch, 0, 0, 0, 1);
        let failed = batch.submit().is_err();
        let clean = batch.records.is_empty() && batch.uniform.is_empty() && batch.error.is_none();
        // A second submit must succeed with no stale records.
        let reusable = batch.submit().is_ok();
        Ok(failed && clean && reusable)
    }

    /// Map an already-queued copy into a readback buffer, wait for the GPU
    /// submission, and return the raw u32 words. The first call after
    /// `debug_arm_readback_failure` fails to exercise rollback paths.
    /// Wait for the GPU and pass the first `bytes` of the readback buffer to
    /// `read`.
    fn map_read(
        &self,
        rb: &wgpu::Buffer,
        bytes: u64,
        read: impl FnOnce(&[u32]),
    ) -> Result<(), EngineError> {
        if self.fail_next_readback.replace(false) {
            return Err(EngineError::Inference(
                "qwen4exp gpu: injected readback failure".into(),
            ));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        rb.slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = self.shared.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| EngineError::Inference("qwen4exp gpu: readback callback dropped".into()))?
            .map_err(|e| {
                EngineError::Inference(format!("qwen4exp gpu: readback map failed: {e}"))
            })?;
        read(bytemuck::cast_slice(&rb.slice(..bytes).get_mapped_range()));
        rb.unmap();
        Ok(())
    }

    fn read_u32(
        &self,
        src: &wgpu::Buffer,
        src_word: u32,
        count: usize,
        rb: &wgpu::Buffer,
    ) -> Result<Vec<u32>, EngineError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = (count * 4) as u64;
        if bytes > rb.size() {
            return Err(EngineError::Inference(format!(
                "qwen4exp gpu: readback of {bytes} bytes exceeds buffer {} bytes",
                rb.size()
            )));
        }
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-qwen4-readback"),
                });
        encoder.copy_buffer_to_buffer(src, src_word as u64 * 4, rb, 0, bytes);
        self.shared.queue.submit(Some(encoder.finish()));
        let mut out = Vec::with_capacity(count);
        self.map_read(rb, rb.size(), |words| {
            out.extend_from_slice(&words[..count])
        })?;
        Ok(out)
    }

    /// Submit `batch` and wait for its results: the expert cache counters, the
    /// draft rings and the logits of `rows` scratch slots from `first_row`, which
    /// replace the previous ones unless there are none.
    fn read_results(
        &mut self,
        batch: &mut Batch<'_>,
        first_row: usize,
        rows: usize,
    ) -> Result<DraftRings, EngineError> {
        let row_bytes = self.shared.cfg.n_vocab as u64 * 4;
        let rows_off = LOGITS_READBACK_OFF as u64 * 4;
        let mut copies = vec![
            (
                &self.scratch,
                self.so.expert_stats as u64 * 4,
                &self.results_rb,
                0,
                EXPERT_STAT_WORDS as u64 * 4,
            ),
            (
                &self.draft_state,
                0,
                &self.results_rb,
                RINGS_READBACK_OFF as u64 * 4,
                DRAFT_RING_WORDS as u64 * 4,
            ),
        ];
        copies.extend((0..rows).map(|row| {
            (
                &self.scratch,
                self.so.token(first_row + row).logits as u64 * 4,
                &self.results_rb,
                rows_off + row as u64 * row_bytes,
                row_bytes,
            )
        }));
        batch.submit_then_copy(&copies)?;
        let mut stats = [0u32; EXPERT_STAT_WORDS];
        let mut rings = DraftRings([0u32; DRAFT_RING_WORDS]);
        let mut logits = std::mem::take(&mut self.logits);
        let bytes = rows_off + rows as u64 * row_bytes;
        let read = self.map_read(&self.results_rb, bytes, |words| {
            stats.copy_from_slice(&words[..EXPERT_STAT_WORDS]);
            rings
                .0
                .copy_from_slice(&words[RINGS_READBACK_OFF..LOGITS_READBACK_OFF]);
            if rows > 0 {
                logits.clear();
                logits.extend_from_slice(bytemuck::cast_slice(&words[LOGITS_READBACK_OFF..]));
            }
        });
        self.logits = logits;
        read?;
        if let ExpertStore::Managed(experts) = &self.shared.experts {
            let mut total = experts
                .stats
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            total.0 += stats[1] as u64;
            total.1 += stats[2] as u64;
            total.2 += ((stats[4] as u64) << 32 | stats[3] as u64) * 16;
            self.shared.queue.write_buffer(
                &self.scratch,
                self.so.expert_stats as u64 * 4,
                &[0u8; EXPERT_STAT_WORDS * 4],
            );
        }
        if stats[0] != 0 {
            return Err(non_finite_router());
        }
        Ok(rings)
    }

    /// The embedding of `token` at position `pos`, or the image row there.
    fn embedding(&self, pos: usize, token: u32, out: &mut [f32]) -> Result<(), EngineError> {
        if let Some(row) = self.images.row(pos) {
            out.copy_from_slice(row);
            return Ok(());
        }
        lookup_rows(&self.shared.gguf, EMBEDDING, &[token as u64], out)
            .map_err(|e| EngineError::Inference(format!("qwen4exp embedding: {e}")))
    }

    /// Dequantize the embedding row of each token on the host and write it to
    /// every hyper-connection stream of the token's scratch slot.
    fn write_embeddings(
        &self,
        work: &Work<'_>,
        start: usize,
        tokens: &[u32],
    ) -> Result<(), EngineError> {
        let cfg = &self.shared.cfg;
        let hidden = cfg.n_embd;
        let mut stack = vec![0.0f32; cfg.hc_width()];
        for (t, &token) in tokens.iter().enumerate() {
            let (first, rest) = stack.split_at_mut(hidden);
            self.embedding(start + t, token, first)?;
            for stream in rest.chunks_exact_mut(hidden) {
                stream.copy_from_slice(first);
            }
            let offset = t as u64 * work.so.total_words as u64 + work.so.stack as u64;
            self.shared
                .queue
                .write_buffer(work.scratch, offset * 4, bytemuck::cast_slice(&stack));
        }
        Ok(())
    }

    /// Whether the shared expert runs as an extra rank of the routed kernels.
    fn shared_expert_is_fused(shared: &Qwen4ExpGpuShared, moe: &MoeW) -> bool {
        let gate_up = shared.weights.matrix(moe.sh_gateup);
        let down = shared.weights.matrix(moe.sh_down);
        gate_up.kind == GemvKind::Q8_0
            && down.kind == GemvKind::Q8_0
            && moe.gate_exps.kind != GemvKind::F32
            && moe.down_exps.kind != GemvKind::F32
            && (gate_up.rows, gate_up.cols)
                == (2 * moe.gate_exps.rows_per_expert, moe.gate_exps.cols)
            && (down.rows, down.cols) == (moe.down_exps.rows_per_expert, moe.down_exps.cols)
    }

    /// Record the parts of the shared expert that no other dispatch covers: its
    /// score unless it is a router row, and its projections unless they run as
    /// an extra rank of the routed kernels.
    fn shared_expert(&self, batch: &mut Batch<'_>, work: &Work<'_>, layer: usize, m: usize) {
        let shared = batch.shared;
        let cfg = &shared.cfg;
        let moe = &shared.layers[layer].moe;
        let (scratch, so) = (work.scratch, &work.so);
        let stride = so.total_words;
        if shared.weights.matrix(moe.gate_inp).rows == cfg.n_expert {
            let score = Matrix {
                buf: &shared.aux,
                kind: GemvKind::F32,
                rows: 1,
                cols: cfg.n_embd,
                base: moe.shexp_score_off / 4,
                scales: 0,
                lower: 0,
                bounds: 0,
            };
            work.gemm(batch, score, so.mixed2, so.dot, m);
        }
        if let Some(long) = work.long {
            long.shared_expert(batch, moe, m);
            return;
        }
        if Self::shared_expert_is_fused(shared, moe) {
            return;
        }
        let gate_up = shared.weights.matrix(moe.sh_gateup);
        // One rank per token: the shared expert itself.
        let packed = gate_up.kind == GemvKind::Q8_0;
        batch.experts_gate_up_batched(
            gate_up.kind,
            gate_up.buf,
            packed.then_some(gate_up),
            m as u32,
            1,
            cfg.n_ff_shared,
            gate_up.cols,
            gate_up.weight_off(),
            gate_up.weight_off() + (cfg.n_ff_shared * gate_up.cols) as u32,
            ExpertSlots {
                words: 0,
                table: None,
                host: &self.shared.dummy,
            },
            scratch,
            so.mixed2,
            stride,
            scratch,
            so.sh_h,
            stride,
            0,
        );
        let down = shared.weights.matrix(moe.sh_down);
        batch.gemm(down, scratch, so.sh_h, so.sh_down, stride, m);
    }

    /// Routed experts of one layer for the `m` tokens at `so`, combined with the
    /// shared expert. GPU-managed experts are
    /// only recorded and the caller submits; otherwise the pending work is
    /// submitted, the routed experts are read back and staged by the CPU, and
    /// the kernels are submitted while the cache lock is held.
    fn routed_moe<'a>(
        &self,
        shared: &'a Qwen4ExpGpuShared,
        batch: &mut Batch<'a>,
        work: &Work<'_>,
        layer: usize,
        m: usize,
    ) -> Result<(), EngineError> {
        let so = &work.so;
        let moe = &shared.layers[layer].moe;
        let top_k = moe.top_k;
        let cache = match &shared.experts {
            ExpertStore::Managed(experts) => {
                if let Some(long) = work.long {
                    let stats = (&self.scratch, self.so.expert_stats);
                    long.routed_experts(batch, experts, layer, m, stats);
                    self.combine_experts(batch, work, layer, m, so.sh_down);
                    return Ok(());
                }
                experts.record_fetch(
                    batch,
                    moe,
                    layer,
                    work.scratch,
                    so,
                    self.so.expert_stats,
                    m * top_k,
                );
                let slots = ExpertSlots {
                    words: (moe.slot_stride() / 4) as u32,
                    table: Some(so.expert_slots),
                    host: &experts.host[layer],
                };
                self.routed_kernels(batch, work, layer, m, &experts.cache[layer], slots);
                return Ok(());
            }
            ExpertStore::Staged(cache) => cache,
        };
        batch.submit()?;
        let routes = self.read_u32(work.scratch, so.routes, m * (top_k + 1), &self.router_rb)?;
        let mut experts = Vec::with_capacity(m * top_k);
        for route in routes.chunks_exact(top_k + 1) {
            if route[top_k] != 0 {
                return Err(non_finite_router());
            }
            experts.extend(route[..top_k].iter().map(|&expert| expert as usize));
        }
        // Resolve every host slice before touching the cache so a bad slice
        // cannot leave entries marked resident.
        let mut slices: Vec<[(&[u8], usize); 3]> = Vec::with_capacity(experts.len());
        for &expert in &experts {
            let mut parts: [(&[u8], usize); 3] = [(&[], 0); 3];
            for (part, (tensor, offset)) in parts.iter_mut().zip([
                (&moe.gate_exps, moe.gate_off()),
                (&moe.up_exps, moe.up_off()),
                (&moe.down_exps, moe.down_off()),
            ]) {
                let slice = expert
                    .checked_mul(tensor.sub_bytes)
                    .and_then(|start| Some(start..start.checked_add(tensor.sub_bytes)?))
                    .and_then(|range| {
                        Some(shared.gguf.tensor_bytes(&tensor.name).map(|b| b.get(range)))
                    })
                    .transpose()?
                    .flatten()
                    .ok_or_else(|| {
                        EngineError::Inference(format!(
                            "qwen4exp gpu: expert {expert} is out of range for '{}'",
                            tensor.name
                        ))
                    })?;
                *part = (slice, offset);
            }
            slices.push(parts);
        }
        let slot_bytes = shared.layout_info.expert_slot_bytes;
        let staging = if m == 1 {
            &self.active_experts
        } else {
            &self.batch_experts
        };
        // Hold the cache lock through encoding and submit: residency metadata
        // must stay ordered with the GPU copies that read and write slots.
        let mut cache = cache.lock().map_err(|_| EngineError::LockPoisoned)?;
        let staged = (|| {
            for (rank, &expert) in experts.iter().enumerate() {
                if self.fail_next_staging.replace(false) {
                    return Err(EngineError::Inference(
                        "qwen4exp gpu: injected staging failure".into(),
                    ));
                }
                let staged_at = rank as u64 * slot_bytes;
                let need = moe.slot_need as u64;
                let (slot, hit) = cache.acquire(layer, expert);
                let (chunk, slot_byte) = cache.slot_location(slot);
                if hit {
                    batch.copy_buffer(&cache.chunks[chunk], slot_byte, staging, staged_at, need);
                } else {
                    for &(slice, offset) in &slices[rank] {
                        shared
                            .queue
                            .write_buffer(staging, staged_at + offset as u64, slice);
                        cache.uploaded_bytes += slice.len() as u64;
                    }
                    batch.copy_buffer(staging, staged_at, &cache.chunks[chunk], slot_byte, need);
                }
            }
            let slots = ExpertSlots {
                words: (slot_bytes / 4) as u32,
                table: None,
                host: &shared.dummy,
            };
            self.routed_kernels(batch, work, layer, m, staging, slots);
            batch.submit()
        })();
        if staged.is_err() {
            cache.invalidate();
        }
        staged
    }

    /// Gate+up, down, and the fused combine + hyper-connection write + next
    /// grouped RMS norm (next layer's attention norm, or the output norm) for
    /// all routed experts of `m` tokens.
    fn routed_kernels(
        &self,
        batch: &mut Batch<'_>,
        work: &Work<'_>,
        layer: usize,
        m: usize,
        experts: &wgpu::Buffer,
        slots: ExpertSlots<'_>,
    ) {
        let shared = batch.shared;
        let cfg = &shared.cfg;
        let moe = &shared.layers[layer].moe;
        let (scratch, so) = (work.scratch, &work.so);
        let stride = so.total_words;
        let top_k = moe.top_k;
        let (ge, de) = (&moe.gate_exps, &moe.down_exps);
        let gate_up = shared.weights.matrix(moe.sh_gateup);
        let down = shared.weights.matrix(moe.sh_down);
        let fused = Self::shared_expert_is_fused(shared, moe);
        let token_ranks = (top_k + fused as usize) as u32;
        let ranks = m as u32 * token_ranks;
        batch.experts_gate_up_batched(
            ge.kind,
            experts,
            fused.then_some(gate_up),
            ranks,
            token_ranks,
            ge.rows_per_expert,
            ge.cols,
            (moe.gate_off() / 4) as u32,
            (moe.up_off() / 4) as u32,
            slots,
            scratch,
            so.mixed2,
            stride,
            scratch,
            so.exp_h_all,
            stride,
            ge.rows_per_expert as u32,
        );
        batch.experts_down_batched(
            de.kind,
            experts,
            fused.then_some(down),
            ranks,
            token_ranks,
            de.rows_per_expert,
            de.cols,
            (moe.down_off() / 4) as u32,
            slots,
            scratch,
            so.exp_h_all,
            stride,
            ge.rows_per_expert as u32,
            scratch,
            so.exp_down_tmp,
            stride,
            de.rows_per_expert as u32,
        );
        // A fused shared expert is the last rank.
        let shared_down = if fused {
            so.exp_down_tmp + (top_k * cfg.n_embd) as u32
        } else {
            so.sh_down
        };
        self.combine_experts(batch, work, layer, m, shared_down);
    }

    /// Add the experts of `layer`, weighted by the router, to the streams and normalize
    /// these for the next layer. The shared expert left its results at `shared_down`.
    fn combine_experts(
        &self,
        batch: &mut Batch<'_>,
        work: &Work<'_>,
        layer: usize,
        m: usize,
        shared_down: u32,
    ) {
        let shared = batch.shared;
        let cfg = &shared.cfg;
        let (scratch, so) = (work.scratch, &work.so);
        let p = OpParams::new()
            .n(cfg.n_embd)
            .groups(cfg.hc_count)
            .a(shared.layers[layer].moe.top_k as u32)
            .off(0, so.exp_down_tmp)
            .off(1, shared_down)
            .off(2, so.dot)
            .off(3, so.top_w)
            .off(4, so.stack)
            .off(5, so.xnorm)
            .off(6, shared.layers[layer].next_norm)
            .off(7, so.hc_raw)
            .f0(cfg.rms_eps)
            .h(so.total_words);
        batch.ops(
            "moe_combine_hc_norm",
            p,
            [
                scratch,
                scratch,
                scratch,
                scratch,
                scratch,
                scratch,
                &shared.aux,
                scratch,
            ],
            (cfg.hc_count as u32, m as u32),
        );
    }

    /// Hyper-connection read of `pass`: low-rank projection of the normalized
    /// streams (`xnorm`) and their mix into `out_mixed`. With `inject` the
    /// projection also yields the injection gains of the following write.
    #[allow(clippy::too_many_arguments)]
    fn hc_read(
        &self,
        batch: &mut Batch<'_>,
        work: &Work<'_>,
        tokens: usize,
        down_idx: usize,
        up_idx: usize,
        out_mixed: u32,
        inject: bool,
    ) {
        let shared = &self.shared;
        let cfg = &shared.cfg;
        let (scratch, so) = (work.scratch, &work.so);
        let streams = cfg.hc_count;
        let lowrank = cfg.hc_lowrank;
        let down = shared.weights.matrix(down_idx);
        // Epilogue 3 applies SiLU(x / streams) only to the low-rank rows and
        // leaves the trailing injection rows untouched; 1 applies it to all.
        let (rows, epilogue, epi_rows) = if inject {
            (lowrank + streams, 3, lowrank as u32)
        } else {
            (lowrank, 1, 0)
        };
        work.gemm_epi(
            batch,
            down.first_rows(rows),
            so.xnorm,
            so.hc_low,
            tokens,
            (epilogue, 1.0 / streams as f32, epi_rows),
        );
        let up = shared.weights.matrix(up_idx);
        if let Some(long) = work.long {
            long.hc_mix(batch, up, out_mixed, streams, tokens);
            return;
        }
        batch.hc_up_mix(
            up,
            cfg.n_embd,
            scratch,
            so.hc_low,
            scratch,
            so.xnorm,
            scratch,
            out_mixed,
            streams,
            so.total_words,
            tokens,
        );
    }

    /// Longest short pass from `pos` for `remaining` tokens.
    fn pass_len(&self, pos: usize, remaining: usize) -> usize {
        remaining
            .min(PREFILL_CHUNK_TOKENS)
            .min(self.same_attention(pos))
    }

    /// Tokens from `pos` on that can share a pass: attention is either dense or sparse
    /// for all of them.
    fn same_attention(&self, pos: usize) -> usize {
        let cfg = &self.shared.cfg;
        let ratio = cfg.indexer_compress_ratio.max(1);
        // First position with more complete blocks than the indexer budget.
        let sparse_from = (cfg.indexer_budget / ratio + 1) * ratio - 1;
        if pos < sparse_from {
            sparse_from - pos
        } else {
            usize::MAX
        }
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<(), EngineError> {
        let n_vocab = self.shared.cfg.n_vocab;
        if let Some(&token) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
            return Err(EngineError::InvalidToken(token));
        }
        let needed = self.pos + tokens.len();
        if needed > self.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed,
                capacity: self.capacity,
            });
        }
        Ok(())
    }

    /// Forward `tokens` (one `pass_len`) from the current position. The
    /// recurrent state is final up to position `keep`; `rewind` can drop the
    /// tokens after it.
    fn forward_pass(
        &mut self,
        tokens: &[u32],
        keep: usize,
        want: LogitRows,
    ) -> Result<DraftRings, EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let start = self.pos;
        let m = tokens.len();
        self.check_tokens(tokens)?;
        self.confirm_draft_context(start, tokens);
        let work = self.work();
        let so = work.so;
        let pass = Pass { pos: start, m };
        let ngram_rows = match shared.ple {
            Some(_) => Some(self.gather_ngram_rows(tokens)?),
            None => None,
        };
        self.write_embeddings(&work, start, tokens)?;
        self.write_draft_tokens(start, tokens);
        let commit = StateCommit {
            replayed: start - self.committed,
            first: self.committed,
            fold: keep.saturating_sub(self.committed),
        };

        let mut batch = Batch::new(&shared, self.gpu_id);
        self.record_layers(&shared, &mut batch, &work, pass, commit, ngram_rows)?;
        if shared.mtp.is_some() {
            self.save_residual(&mut batch, &work, pass);
        }

        let first_row = match want {
            LogitRows::None => m,
            LogitRows::Last => m - 1,
            LogitRows::Speculate { .. } => 0,
        };
        if first_row < m {
            let at = work.token(first_row);
            let rows = at.so;
            self.hc_read(
                &mut batch,
                &at,
                m - first_row,
                shared.out_hc_down,
                shared.out_hc_up,
                rows.mixed,
                false,
            );
            let head = shared.weights.matrix(shared.output);
            let count = m - first_row;
            if matches!(
                want,
                LogitRows::Speculate {
                    need_logits: false,
                    ..
                }
            ) {
                batch.head(head, &self.scratch, &rows, rows.logits, count, true);
            } else {
                let (x, y, stride) = (rows.mixed, rows.logits, rows.total_words);
                batch.gemm(head, &self.scratch, x, y, stride, count);
            }
        }

        // The draft block follows the final tokens: with every chunk of a
        // prompt, otherwise once a full chunk is pending or drafts are wanted.
        let settled = keep.max(self.committed);
        let end = start + m;
        let mut read_rows = m - first_row;
        if shared.mtp.is_some() {
            let pending = settled.saturating_sub(self.draft_pos);
            let speculate = matches!(want, LogitRows::Speculate { .. });
            if pending >= PREFILL_CHUNK_TOKENS || (settled == end && m > 1) || speculate {
                self.record_draft_context(&shared, &mut batch, settled)?;
            }
        }
        if let LogitRows::Speculate { chain, need_logits } = want {
            // The greedy choices take the next positions; draft after each.
            self.record_select(&mut batch, &so, m, cfg.n_vocab, start + 1, DRAFT_TOKENS_OFF);
            if shared.mtp.is_some() && end < self.capacity {
                self.record_drafts(&shared, &mut batch, start + 1, end + 1, start + 1)?;
                self.record_chain(&shared, &mut batch, end, self.chain_len(end, chain))?;
            }
            if !need_logits {
                read_rows = 0;
            }
        }
        let rings = if first_row < m {
            self.read_results(&mut batch, first_row, read_rows)?
        } else {
            batch.submit()?;
            let submitted = batch.submitted.take();
            self.limit_queued_passes(submitted, MAX_QUEUED_PASSES);
            DraftRings([0u32; DRAFT_RING_WORDS])
        };
        if self.can_draft() && matches!(want, LogitRows::Speculate { .. }) && end < self.capacity {
            self.draft_pos = end + 1;
            self.ahead_from = start + 1;
            self.ahead.clear();
            self.ahead
                .extend((start + 1..=end).map(|pos| rings.token(pos).0));
        }
        self.pos = start + m;
        self.written = self.written.max(self.pos);
        self.committed = settled;
        self.tokens.extend_from_slice(tokens);
        Ok(rings)
    }

    /// Record all decoder layers for `pass` and submit most of them.
    fn record_layers<'a>(
        &self,
        shared: &'a Qwen4ExpGpuShared,
        batch: &mut Batch<'a>,
        work: &Work<'_>,
        pass: Pass,
        commit: StateCommit,
        mut ngram_rows: Option<NgramRows>,
    ) -> Result<(), EngineError> {
        let mut unsubmitted = 0usize;
        let mut submit_layers = 1usize;
        for layer in 0..shared.cfg.n_layer {
            if layer == PLE_LAYER {
                if let (Some(ple), Some(rows)) = (shared.ple.as_ref(), ngram_rows.take()) {
                    self.inject_ngrams(batch, work, ple, rows, pass)?;
                }
            }
            // Only the embedding and the n-gram injection leave the streams
            // without the norm that the previous layer's write produces.
            let normalized = layer != 0 && layer != PLE_LAYER;
            self.record_layer(shared, batch, work, layer, pass, 0, normalized, commit)?;
            unsubmitted += 1;
            // Start the GPU early, then trade latency for fewer submissions. Long passes
            // keep it busy anyway, and take so long that every layer is on its own.
            if unsubmitted >= submit_layers || work.long.is_some() {
                batch.submit()?;
                unsubmitted = 0;
                submit_layers = (submit_layers * 2).min(MAX_SUBMIT_LAYERS);
            }
        }
        Ok(())
    }

    /// Wait until at most `most` passes are queued, `submitted` being the last
    /// submission of the newest one.
    fn limit_queued_passes(&mut self, submitted: Option<wgpu::SubmissionIndex>, most: usize) {
        self.queued.extend(submitted);
        while self.queued.len() > most {
            if let Some(oldest) = self.queued.pop_front() {
                let _ = self
                    .shared
                    .device
                    .poll(wgpu::Maintain::WaitForSubmissionIndex(oldest));
            }
        }
    }

    /// Look up the n-gram table rows of `tokens` in the background: the table is
    /// far larger than RAM caches, so this overlaps with the first layer.
    fn gather_ngram_rows(&self, tokens: &[u32]) -> Result<NgramRows, EngineError> {
        let cfg = &self.shared.cfg;
        let eos = cfg.ple_eos_token_id as i32;
        let mut previous: Vec<i32> = (1..=cfg.ngram.context_len())
            .map(|back| {
                let at = self.tokens.len().checked_sub(back);
                at.map_or(eos, |at| self.tokens[at] as i32)
            })
            .collect();
        let mut ids = vec![0u64; tokens.len() * cfg.ngram_heads()];
        for (&token, row) in tokens.iter().zip(ids.chunks_exact_mut(cfg.ngram_heads())) {
            cfg.ngram
                .row_ids(&mut previous, token, eos, cfg.n_vocab as u32, row)
                .map_err(|e| EngineError::Inference(format!("qwen4exp n-gram hash: {e}")))?;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let gguf = Arc::clone(&self.shared.gguf);
        let mut rows = vec![0.0f32; tokens.len() * cfg.n_embd];
        let gather = move || {
            let result = lookup_rows(&gguf, NGRAM_TABLE, &ids, &mut rows).map(|()| rows);
            // The receiver is gone only when the forward pass failed.
            let _ = tx.send(result);
        };
        if tokens.len() <= FEW_TOKENS {
            self.shared.readers.spawn(gather);
        } else {
            rayon::spawn(gather);
        }
        Ok(rx)
    }

    /// Per-layer embedding stage: gate the projected n-gram rows per stream,
    /// convolve them over time and add them to the streams.
    fn inject_ngrams(
        &self,
        batch: &mut Batch<'_>,
        work: &Work<'_>,
        ple: &PleW,
        rows: NgramRows,
        pass: Pass,
    ) -> Result<(), EngineError> {
        let shared = &self.shared;
        let cfg = &shared.cfg;
        let so = &work.so;
        let (scratch, aux, d) = (work.scratch, &shared.aux, &shared.dummy);
        let hidden = cfg.n_embd;
        let streams = cfg.hc_count;
        let rows = rows
            .recv()
            .map_err(|_| EngineError::Inference("qwen4exp n-gram lookup did not finish".into()))?
            .map_err(|e| EngineError::Inference(format!("qwen4exp n-gram table: {e}")))?;
        let kv = shared.weights.matrix(ple.keyvalue);
        if let Some(long) = work.long {
            long.ngram_keys(batch, &rows, kv, pass.m);
        } else {
            for (t, row) in rows.chunks_exact(hidden).enumerate() {
                shared.queue.write_buffer(
                    scratch,
                    so.token(t).ple_emb as u64 * 4,
                    bytemuck::cast_slice(row),
                );
            }
            work.gemm(batch, kv, so.ple_emb, so.ple_key, pass.m);
        }
        let p = OpParams::new()
            .n(hidden)
            .groups(streams)
            .off(0, so.ple_key)
            .off(1, ple.norm_key)
            .off(2, so.stack)
            .off(3, ple.norm_query)
            .off(4, so.ple_gate)
            .f0(cfg.rms_eps)
            .f1(1.0 / (hidden as f32).sqrt())
            .h(so.total_words);
        batch.ops(
            "ple_norm_gate",
            p,
            [scratch, aux, scratch, aux, scratch, d, d, d],
            (streams as u32, pass.m as u32),
        );
        let p = OpParams::new()
            .n(hidden)
            .groups(streams)
            .off(0, so.ple_value)
            .off(1, so.ple_gate)
            .off(2, ple.norm_conv)
            .off(3, so.ple_gated)
            .off(4, so.ple_gated_normed)
            .f0(cfg.rms_eps)
            .h(so.total_words);
        batch.ops(
            "ple_gate_rmsnorm",
            p,
            [scratch, scratch, aux, scratch, scratch, d, d, d],
            (streams as u32, pass.m as u32),
        );
        let p = OpParams::new()
            .n(cfg.hc_width())
            .a(cfg.ple_ngram_size as u32)
            .b(pass.pos as u32)
            .c(ple_ring_positions(cfg) as u32)
            .off(0, so.ple_gated_normed)
            .off(1, so.ple_gated)
            .off(2, ple.conv_taps)
            .off(4, so.stack)
            .g(pass.m as u32)
            .h(so.total_words);
        batch.ops(
            "ple_conv_write",
            p,
            [scratch, scratch, aux, &self.ple_ring, scratch, d, d, d],
            grid_1d(cfg.hc_width(), 256),
        );
        Ok(())
    }

    /// Record one decoder layer for `pass`. Slots before `live` only extend the
    /// attention cache; their outputs are not computed. Every dense projection
    /// reads its weights once for all tokens, and per-token arithmetic does not
    /// depend on how tokens are grouped into passes.
    #[allow(clippy::too_many_arguments)]
    fn record_layer<'a>(
        &self,
        shared: &'a Qwen4ExpGpuShared,
        batch: &mut Batch<'a>,
        work: &Work<'_>,
        layer: usize,
        pass: Pass,
        live: usize,
        normalized: bool,
        commit: StateCommit,
    ) -> Result<(), EngineError> {
        let cfg = &shared.cfg;
        let so = &work.so;
        let (scratch, aux, d) = (work.scratch, &shared.aux, &shared.dummy);
        let hidden = cfg.n_embd;
        let streams = cfg.hc_count;
        let stride = so.total_words;
        let w = &shared.layers[layer];
        if !normalized {
            let p = OpParams::new()
                .n(cfg.hc_width())
                .groups(streams)
                .gs(hidden)
                .off(0, so.stack)
                .off(1, w.attn_hc_norm)
                .off(2, so.xnorm)
                .f0(cfg.rms_eps)
                .h(stride);
            batch.ops(
                "rms_norm_groups",
                p,
                [scratch, aux, scratch, d, d, d, d, d],
                (streams as u32, pass.m as u32),
            );
        }
        self.hc_read(
            batch,
            work,
            pass.m,
            w.hc_attn_down,
            w.hc_attn_up,
            so.mixed,
            true,
        );
        match &w.mixer {
            MixerW::Gdn(gdn) => self.record_gdn(batch, work, gdn, w.mixer_index, pass, commit),
            MixerW::Qsa(qsa) => self.record_qsa(batch, work, qsa, w.mixer_index, pass, live),
        }
        let m = pass.m - live;
        if m == 0 {
            return Ok(());
        }
        let work = &work.token(live);
        let so = &work.so;

        // Hyper-connection write of the mixer output + the grouped RMS
        // norm of the FFN input in one fused dispatch.
        let p = OpParams::new()
            .n(hidden)
            .groups(streams)
            .off(0, so.stack)
            .off(1, so.y)
            .off(2, so.xnorm)
            .off(3, so.hc_raw)
            .off(4, w.ffn_hc_norm)
            .f0(cfg.rms_eps)
            .h(stride);
        batch.ops(
            "hc_write_norm",
            p,
            [scratch, scratch, aux, scratch, scratch, d, d, d],
            (streams as u32, m as u32),
        );
        self.hc_read(batch, work, m, w.hc_ffn_down, w.hc_ffn_up, so.mixed2, true);
        let router = shared.weights.matrix(w.moe.gate_inp);
        work.gemm(batch, router, so.mixed2, so.router_logits, m);
        let p = OpParams::new()
            .n(cfg.n_expert)
            .a(w.moe.top_k as u32)
            .off(0, so.router_logits)
            .off(1, so.routes)
            .off(2, so.top_w)
            .h(stride);
        batch.ops(
            "moe_route_select",
            p,
            [scratch, scratch, scratch, d, d, d, d, d],
            (1, m as u32),
        );
        self.shared_expert(batch, work, layer, m);
        self.routed_moe(shared, batch, work, layer, m)
    }

    /// Gated delta-rule mixer of recurrent layer `index`: `mixed` -> `y`.
    fn record_gdn(
        &self,
        batch: &mut Batch<'_>,
        work: &Work<'_>,
        w: &GdnLayerW,
        index: usize,
        pass: Pass,
        commit: StateCommit,
    ) {
        let shared = batch.shared;
        let cfg = &shared.cfg;
        let so = &work.so;
        let (scratch, aux, perm, d) = (work.scratch, &shared.aux, &shared.perm, &shared.dummy);
        let stride = so.total_words;
        let m = pass.m as u32;
        let hd = cfg.gdn_head_dim;
        let k_heads = cfg.gdn_k_heads;
        let v_heads = cfg.gdn_v_heads;
        let state = GdnStateLayout::new(cfg);
        let base = index * state.layer_words;

        let qkv = shared.weights.matrix(w.qkv_beta);
        work.gemm(batch, qkv, so.mixed, so.qkv, pass.m);
        let p = OpParams::new()
            .n(v_heads)
            .k(hd)
            .groups(GDN_RING_POSITIONS)
            .gs(w.ssm_norm_off as usize)
            .a((v_heads / k_heads.max(1)) as u32)
            .b(commit.replayed as u32)
            .c(commit.fold as u32)
            .d(commit.first as u32)
            .e((base + state.journal) as u32)
            .f(pass.pos as u32)
            .off(0, so.qkv)
            .off(1, base as u32)
            .off(2, w.conv_taps_off)
            .off(3, so.beta_alpha)
            .off(4, (base + state.matrix) as u32)
            .off(5, so.x_tiled)
            .off(6, w.ssma_off)
            .off(7, w.dt_bias_off)
            .g(m)
            .h(stride)
            .f0(1e-6)
            .f1(1.0 / (hd as f32).sqrt())
            .f2(cfg.rms_eps);
        batch.ops(
            "gdn_step",
            p,
            [scratch, &self.gdn_state, aux, perm, d, d, d, d],
            (v_heads as u32, 1),
        );
        let out = shared.weights.matrix(w.ssm_out);
        work.gemm(batch, out, so.x_tiled, so.y, pass.m);
    }

    /// Sparse attention of attention layer `index`: extends the K/V cache and
    /// the block index with all tokens and attends from slots `live..`
    /// (`mixed` -> `y`).
    fn record_qsa(
        &self,
        batch: &mut Batch<'_>,
        work: &Work<'_>,
        w: &QsaLayerW,
        index: usize,
        pass: Pass,
        live: usize,
    ) {
        let shared = batch.shared;
        let cfg = &shared.cfg;
        let so = &work.so;
        let (scratch, aux, d) = (work.scratch, &shared.aux, &shared.dummy);
        let cache = &self.cache.layers[index];
        let rope = &self.cache.rope;
        let stride = so.total_words;
        let m = pass.m as u32;
        let hd = cfg.head_dim;
        let idim = cfg.indexer_head_dim;
        let ratio = cfg.indexer_compress_ratio.max(1);

        for (projection, out) in [(w.attn_qkv, so.q_gate_raw), (w.indexer_qk, so.iq_raw)] {
            let weight = shared.weights.matrix(projection);
            work.gemm(batch, weight, so.mixed, out, pass.m);
        }
        let p = OpParams::new()
            .n(cfg.n_head_kv)
            .k(hd)
            .a(cfg.rope_dim as u32)
            .b(pass.pos as u32)
            .c(cfg.kv_dim() as u32)
            .off(0, so.k_raw)
            .off(1, so.v_raw)
            .off(2, w.k_norm_off)
            .f0(cfg.rms_eps)
            .h(stride);
        if let Some(scales) = &cache.scales {
            batch.ops(
                "qsa_k_norm_rope_store_i8",
                p,
                [scratch, scratch, aux, rope, &cache.k, &cache.v, scales, d],
                (cfg.n_head_kv as u32, m),
            );
        } else {
            batch.ops(
                "qsa_k_norm_rope_store",
                p,
                [scratch, scratch, aux, rope, &cache.k, &cache.v, d, d],
                (cfg.n_head_kv as u32, m),
            );
        }
        let p = OpParams::new()
            .k(idim)
            .a(cfg.rope_dim as u32)
            .b(pass.pos as u32)
            .d(ratio as u32)
            .e(index_ring_positions(cfg) as u32)
            .off(0, so.ik_raw)
            .off(1, (index * index_ring_positions(cfg) * idim) as u32)
            .off(2, w.ik_norm_off)
            .f0(cfg.rms_eps)
            .g(m)
            .h(stride);
        // Many tokens would overwrite ring entries that are still needed.
        let steps: &[u32] = if work.long.is_some() { &[1, 2] } else { &[0] };
        for &step in steps {
            batch.ops(
                "indexer_pool",
                p.f(step),
                [scratch, &self.index_ring, aux, rope, &cache.pooled, d, d, d],
                (1, m),
            );
        }

        let (pos, tokens) = (pass.pos + live, pass.m - live);
        if tokens == 0 {
            return;
        }
        let so = &so.token(live);
        let m = tokens as u32;
        let p = OpParams::new()
            .n(cfg.n_head)
            .k(hd)
            .a(cfg.rope_dim as u32)
            .b(pos as u32)
            .off(0, so.q_gate_raw)
            .off(1, w.q_norm_off)
            .off(3, so.q_normed)
            .off(4, so.gate_sig)
            .f0(cfg.rms_eps)
            .h(stride);
        batch.ops(
            "qsa_q_norm_rope_gate",
            p,
            [scratch, aux, rope, scratch, scratch, d, d, d],
            (cfg.n_head as u32, m),
        );
        // `pass_len` never mixes dense and sparse positions.
        let blocks = (pos + tokens) / ratio;
        let budget_blocks = cfg.indexer_budget / ratio;
        let sparse = blocks > budget_blocks;
        if sparse {
            let p = OpParams::new()
                .n(cfg.indexer_heads)
                .k(idim)
                .a(cfg.rope_dim as u32)
                .b(pos as u32)
                .off(0, so.iq_raw)
                .off(1, w.iq_norm_off)
                .off(3, so.iq)
                .f0(cfg.rms_eps)
                .h(stride);
            batch.ops(
                "indexer_q_norm_rope",
                p,
                [scratch, aux, rope, scratch, d, d, d, d],
                (cfg.indexer_heads as u32, m),
            );
            // As many tokens at a time as there is room for their scores.
            let scores = work.long.map_or(&self.cache.scores, |long| &long.scores);
            let rows = (scores.size() as usize / 4 / blocks).max(1);
            for first in (0..tokens).step_by(rows) {
                let (pos, m) = (pos + first, (tokens - first).min(rows));
                let so = so.token(first);
                let blocks = ((pos + m) / ratio) as u32;
                let p = OpParams::new()
                    .k(idim)
                    .a(cfg.indexer_heads as u32)
                    .b(pos as u32)
                    .c(blocks)
                    .d(ratio as u32)
                    .g(m as u32)
                    .off(0, so.iq)
                    .f0(1.0 / (idim as f32).sqrt())
                    .h(stride);
                let (kernel, group_tokens) = INDEX_SCORES[work.long.is_some() as usize];
                batch.ops(
                    kernel,
                    p,
                    [scratch, &cache.pooled, scores, d, d, d, d, d],
                    (
                        blocks.div_ceil(SCORE_GROUP_BLOCKS),
                        m.div_ceil(group_tokens) as u32,
                    ),
                );
                if work.long.is_none() && blocks > INDEXER_RADIX_MIN_BLOCKS && budget_blocks > 0 {
                    let g = INDEXER_RADIX_GROUPS;
                    let base_p = OpParams::new()
                        .k(budget_blocks)
                        .a(ratio as u32)
                        .b(pos as u32)
                        .c(blocks)
                        .f(g)
                        .off(1, so.positions)
                        .off(2, so.select_scratch)
                        .h(stride);
                    let only_s = [d, d, scratch, d, d, d, d, d];
                    let scores_s = [scores, d, scratch, d, d, d, d, d];
                    batch.ops("indexer_radix_init", base_p, only_s, (1, m as u32));
                    for (shift, mask) in [
                        (24u32, 0u32),
                        (16u32, 0xff00_0000u32),
                        (8u32, 0xffff_0000u32),
                        (0u32, 0xffff_ff00u32),
                    ] {
                        let rp = base_p.d(shift).e(mask);
                        batch.ops("indexer_radix_hist", rp, scores_s, (g, m as u32));
                        batch.ops("indexer_radix_step", rp, only_s, (1, m as u32));
                    }
                    batch.ops("indexer_radix_count", base_p, scores_s, (g, m as u32));
                    batch.ops("indexer_radix_prefix", base_p, only_s, (1, m as u32));
                    batch.ops(
                        "indexer_radix_emit",
                        base_p,
                        [scores, scratch, d, d, d, d, d, d],
                        (g, m as u32),
                    );
                } else {
                    let p = OpParams::new()
                        .k(budget_blocks)
                        .a(ratio as u32)
                        .b(pos as u32)
                        .c(blocks)
                        .off(1, so.positions)
                        .h(stride);
                    batch.ops(
                        "indexer_select_attended",
                        p,
                        [scores, scratch, d, d, d, d, d, d],
                        (1, m as u32),
                    );
                }
            }
        }
        // A span each, however many tokens the pass has, and always more than one: this way
        // the results for a token are the same to the last bit in all short passes.
        let splits = match work.long {
            Some(_) => 1,
            None => (pos + tokens).min(MAX_ATTENDED).div_ceil(256).max(2) as u32,
        };
        let p = OpParams::new()
            .n(budget_blocks * ratio)
            .a(splits)
            .c(cfg.kv_dim() as u32)
            .d(if sparse { ratio as u32 } else { 0 })
            .e(pos as u32)
            .off(0, so.q_normed)
            .off(1, so.gate_sig)
            .off(4, so.positions)
            .off(5, so.attn_out)
            .off(6, so.attn_partial)
            .f0(1.0 / (hd as f32).sqrt())
            .h(stride);
        let kv_heads = cfg.n_head_kv as u32;
        let (attn_entry, buffers) = if let Some(scales) = &cache.scales {
            (
                "qsa_attention_i8",
                [
                    scratch, scratch, &cache.k, &cache.v, scratch, scratch, scales, d,
                ],
            )
        } else {
            (
                "qsa_attention",
                [scratch, scratch, &cache.k, &cache.v, scratch, scratch, d, d],
            )
        };
        batch.ops(attn_entry, p, buffers, (kv_heads * splits, m));
        if splits > 1 {
            batch.ops("qsa_attention_join", p, buffers, (kv_heads, m));
        }
        let out = shared.weights.matrix(w.attn_out);
        let work = work.token(live);
        work.gemm(batch, out, so.attn_out, so.y, tokens);
    }

    /// Keep the final residual streams of `pass` for the draft block.
    fn save_residual(&self, batch: &mut Batch<'_>, work: &Work<'_>, pass: Pass) {
        let width = self.shared.cfg.hc_width();
        let groups = (width / 4).div_ceil(256) as u32;
        let d = &self.shared.dummy;
        let p = OpParams::new()
            .n(width)
            .b(pass.pos as u32)
            .d(groups)
            .e(DRAFT_RING_POSITIONS as u32)
            .off(0, work.so.stack)
            .off(1, DRAFT_RESIDUAL_OFF as u32)
            .h(work.so.total_words);
        batch.ops(
            "mtp_save_residual",
            p,
            [work.scratch, &self.draft_state, d, d, d, d, d, d],
            (groups, pass.m as u32),
        );
    }

    fn write_draft_tokens(&self, pos: usize, tokens: &[u32]) {
        if !self.can_draft() {
            return;
        }
        for (t, token) in tokens.iter().enumerate() {
            let at = DRAFT_TOKENS_OFF + (pos + t) % DRAFT_RING_POSITIONS;
            self.shared.queue.write_buffer(
                &self.draft_state,
                at as u64 * 4,
                bytemuck::bytes_of(token),
            );
        }
    }

    /// Keep what the draft block has seen only as far as `tokens`, which the
    /// target is about to forward from `start`, confirm it.
    fn confirm_draft_context(&mut self, start: usize, tokens: &[u32]) {
        for (pos, &token) in (start..self.draft_pos).zip(tokens) {
            let seen = pos.checked_sub(self.ahead_from).map(|i| self.ahead.get(i));
            if seen != Some(Some(&token)) {
                self.draft_pos = pos;
                break;
            }
        }
    }

    /// Run the draft block up to position `end`, before which all tokens and
    /// residuals are final, to fill its attention cache.
    fn record_draft_context<'a>(
        &mut self,
        shared: &'a Qwen4ExpGpuShared,
        batch: &mut Batch<'a>,
        end: usize,
    ) -> Result<(), EngineError> {
        if self.draft_pos < end {
            self.record_drafts(shared, batch, self.draft_pos, end, end)?;
            self.draft_pos = end;
        }
        Ok(())
    }

    /// Run the draft block over the tokens at `pos..end` and record a draft after
    /// each of them from `drafts_from` on.
    fn record_drafts<'a>(
        &self,
        shared: &'a Qwen4ExpGpuShared,
        batch: &mut Batch<'a>,
        mut pos: usize,
        end: usize,
        drafts_from: usize,
    ) -> Result<(), EngineError> {
        while pos < end {
            let pass = Pass {
                pos,
                m: self.pass_len(pos, end - pos),
            };
            let live = drafts_from.saturating_sub(pos).min(pass.m);
            self.record_draft_block(shared, batch, pass, live, end - 1, DRAFT_TOKENS_OFF)?;
            pos += pass.m;
        }
        Ok(())
    }

    /// Extend the draft after the token at `last` by `count` more: each step
    /// continues from the previous draft and the last residual of the target.
    fn record_chain<'a>(
        &self,
        shared: &'a Qwen4ExpGpuShared,
        batch: &mut Batch<'a>,
        last: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        for pos in last + 1..=last + count {
            let pass = Pass { pos, m: 1 };
            self.record_draft_block(shared, batch, pass, 0, last, DRAFT_CANDIDATES_OFF)?;
        }
        Ok(())
    }

    /// Chained drafts that fit after the token at `last`.
    fn chain_len(&self, last: usize, chain: usize) -> usize {
        chain
            .min(PREFILL_CHUNK_TOKENS)
            .min(self.capacity.saturating_sub(last + 1))
    }

    /// Next-token prediction block over `pass`: each position combines its token
    /// from the ring at `tokens_off` with the target's residual streams at the
    /// previous position (at most `last - 1`) and runs one attention layer. Slots
    /// `live..` yield a draft for the position after their token.
    fn record_draft_block<'a>(
        &self,
        shared: &'a Qwen4ExpGpuShared,
        batch: &mut Batch<'a>,
        pass: Pass,
        live: usize,
        last: usize,
        tokens_off: usize,
    ) -> Result<(), EngineError> {
        let cfg = &shared.cfg;
        let mtp = shared.mtp.as_ref().ok_or_else(draft_block_missing)?;
        let work = &self.work();
        let so = &work.so;
        let hidden = cfg.n_embd;
        let streams = cfg.hc_count;
        let d = &shared.dummy;
        let p = OpParams::new()
            .n(hidden)
            .groups(streams)
            .a(last as u32)
            .b(pass.pos as u32)
            .c(DRAFT_RING_POSITIONS as u32)
            .d(mtp.embedding_row_bytes)
            .e(DRAFT_RING_POSITIONS as u32)
            .off(0, tokens_off as u32)
            .off(1, DRAFT_RESIDUAL_OFF as u32)
            .off(2, mtp.embedding_norm)
            .off(3, mtp.residual_norm)
            .off(4, so.draft_in)
            .f0(cfg.rms_eps)
            .h(so.total_words);
        batch.ops(
            "mtp_input",
            p,
            [
                &mtp.embedding,
                &self.draft_state,
                &shared.aux,
                &self.scratch,
                d,
                d,
                d,
                d,
            ],
            (streams as u32, pass.m as u32),
        );
        // One projection per stream, so the streams take the place of tokens.
        let proj = shared.weights.matrix(mtp.proj);
        for t in 0..pass.m {
            let slot = so.token(t);
            let mut p = [0u32; GEMV_UNIFORM_WORDS];
            p[3] = slot.draft_in;
            p[4] = slot.stack;
            p[9] = proj.cols as u32;
            p[10] = proj.rows as u32;
            p[12] = streams as u32;
            batch.dense(proj, &self.scratch, &self.scratch, p);
        }
        self.record_layer(
            shared,
            batch,
            work,
            cfg.n_layer,
            pass,
            live,
            false,
            StateCommit::default(),
        )?;
        let rows = pass.m - live;
        if rows > 0 {
            let work = work.token(live);
            let so = work.so;
            self.hc_read(
                batch,
                &work,
                rows,
                mtp.head_hc_down,
                mtp.head_hc_up,
                so.mixed,
                false,
            );
            let head = shared.weights.matrix(shared.output);
            let vocab = self.draft_vocab(head.rows);
            // Drafts are guesses, so estimates will do.
            let head = head.first_rows(vocab);
            batch.head(head, &self.scratch, &so, so.draft_logits, rows, false);
            let logits = ScratchOffsets {
                logits: so.draft_logits,
                ..so
            };
            let first = pass.pos + live + 1;
            self.record_select(batch, &logits, rows, vocab, first, DRAFT_CANDIDATES_OFF);
        }
        Ok(())
    }

    /// How many of the `n_vocab` lowest token ids a draft considers.
    fn draft_vocab(&self, n_vocab: usize) -> usize {
        let recent = self.tokens.iter().rev().take(DRAFT_RARE_WINDOW);
        let rare = recent.filter(|&&t| t as usize >= DRAFT_COMMON_VOCAB);
        if rare.count() < DRAFT_RARE_LIMIT {
            n_vocab.min(DRAFT_COMMON_VOCAB)
        } else {
            n_vocab
        }
    }

    /// Record the greedy choice among the first `n_vocab` logits of `rows` slots
    /// as the tokens at positions `first..` of the ring at `ring_off`.
    fn record_select(
        &self,
        batch: &mut Batch<'_>,
        so: &ScratchOffsets,
        rows: usize,
        n_vocab: usize,
        first: usize,
        ring_off: usize,
    ) {
        let d = &self.shared.dummy;
        let p = OpParams::new()
            .n(n_vocab)
            .b(first as u32)
            .c(DRAFT_RING_POSITIONS as u32)
            .off(0, so.logits)
            .off(1, ring_off as u32)
            .off(2, (ring_off + DRAFT_RING_POSITIONS) as u32)
            .off(3, so.spans)
            .h(so.total_words);
        let spans = n_vocab.div_ceil(SELECT_SPAN) as u32;
        for (entry, groups) in [("select_spans", spans), ("select_greedy", 1)] {
            batch.ops(
                entry,
                p,
                [&self.scratch, &self.draft_state, d, d, d, d, d, d],
                (groups, rows as u32),
            );
        }
    }

    /// Greedily predict up to `count` tokens after `anchor`, the next token of
    /// the sequence (not forwarded yet), with the model's next-token prediction
    /// block. The target state does not change; pass `anchor` and the drafts to
    /// [`Self::speculate`], whose own drafts make this call unnecessary as long as
    /// its greedy choices are followed.
    pub fn draft(&mut self, anchor: u32, count: usize) -> Result<Vec<Draft>, EngineError> {
        let shared = Arc::clone(&self.shared);
        if shared.mtp.is_none() {
            return Err(draft_block_missing());
        }
        if anchor as usize >= shared.cfg.n_vocab {
            return Err(EngineError::InvalidToken(anchor));
        }
        let pos = self.pos;
        if count == 0 || pos >= self.capacity {
            return Ok(Vec::new());
        }
        self.confirm_draft_context(pos, &[anchor]);
        self.write_draft_tokens(pos, &[anchor]);
        // Repeat the anchor if the block has seen it: its output is needed.
        let from = self.draft_pos.min(pos);
        let chain = self.chain_len(pos, count - 1);
        let mut batch = Batch::new(&shared, self.gpu_id);
        self.record_drafts(&shared, &mut batch, from, pos + 1, pos)?;
        self.record_chain(&shared, &mut batch, pos, chain)?;
        let rings = self.read_results(&mut batch, 0, 0)?;
        self.draft_pos = pos + 1;
        self.ahead_from = pos;
        self.ahead.clear();
        self.ahead.push(anchor);
        Ok((0..=chain).map(|i| rings.candidate(pos + 1 + i)).collect())
    }
}

impl SpeculativeRunner for Qwen4ExpGpuRunner {
    fn capacity(&self) -> usize {
        self.capacity
    }
    fn position(&self) -> usize {
        self.pos
    }
    fn rewind(&mut self, len: usize) -> Result<(), EngineError> {
        Qwen4ExpGpuRunner::rewind(self, len)
    }
    fn can_draft(&self) -> bool {
        Qwen4ExpGpuRunner::can_draft(self)
    }
    fn draft(
        &mut self,
        anchor: u32,
        count: usize,
        _taste: Option<&crate::sampler::Taste>,
    ) -> Result<Vec<Draft>, EngineError> {
        Qwen4ExpGpuRunner::draft(self, anchor, count)
    }
    fn speculate(&mut self, tokens: &[u32], need: Need<'_>) -> Result<Speculation, EngineError> {
        let need_logits = !matches!(need, Need::Greedy);
        Qwen4ExpGpuRunner::speculate(self, tokens, self.pos, 0, need_logits)
    }
    fn logit_rows(&self) -> &[f32] {
        &self.logits
    }
}

/// Contents of the position rings of the draft state.
struct DraftRings([u32; DRAFT_RING_WORDS]);

impl DraftRings {
    fn entry(&self, ring_off: usize, pos: usize) -> (u32, f32) {
        let at = ring_off + pos % DRAFT_RING_POSITIONS;
        (
            self.0[at],
            f32::from_bits(self.0[at + DRAFT_RING_POSITIONS]),
        )
    }

    /// The target's greedy choice for position `pos` and its probability.
    fn token(&self, pos: usize) -> (u32, f32) {
        self.entry(DRAFT_TOKENS_OFF, pos)
    }

    fn candidate(&self, pos: usize) -> Draft {
        let (token, probability) = self.entry(DRAFT_CANDIDATES_OFF, pos);
        Draft { token, probability }
    }
}

/// Dequantized n-gram table rows of a pass, produced in the background.
type NgramRows = std::sync::mpsc::Receiver<Result<Vec<f32>, NgramError>>;

/// Tokens at positions `pos..pos + m` in the first `m` scratch slots.
#[derive(Clone, Copy)]
struct Pass {
    pos: usize,
    m: usize,
}

/// How a pass advances the delta-rule state, which covers the first `first`
/// tokens: `replayed` tokens come from the journal before those of the pass, and
/// the state is stored again after `fold` tokens (0 = left as it is).
#[derive(Clone, Copy, Default)]
struct StateCommit {
    first: usize,
    replayed: usize,
    fold: usize,
}

/// What a pass computes from its final residual streams.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitRows {
    None,
    /// Logits after the last token.
    Last,
    /// Greedy choices and drafts after every token, and on request the logits.
    Speculate {
        chain: usize,
        need_logits: bool,
    },
}

fn draft_block_missing() -> EngineError {
    EngineError::UnsupportedFeature(
        "qwen4exp gpu: the model was loaded without its next-token prediction block".into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4exp::config::tests::synthetic_config;

    fn ops_pipeline(
        device: &wgpu::Device,
        entry: &'static str,
    ) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        test_pipeline(device, include_str!("../shaders/qwen4_ops.wgsl"), entry)
    }

    fn test_pipeline(
        device: &wgpu::Device,
        source: &str,
        entry: &'static str,
    ) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-qwen4-ops-test"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let mut entries = Vec::with_capacity(9);
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        for binding in 1..=8u32 {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-qwen4-ops-test-bgl"),
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-qwen4-ops-test-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: entry,
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
        });
        (bgl, pipe)
    }

    fn read_back(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: &wgpu::Buffer,
        bytes: u64,
    ) -> Vec<u8> {
        let rb = readback_buffer(device, "loki-qwen4-test-rb", (bytes / 4) as usize);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-qwen4-test-read"),
        });
        enc.copy_buffer_to_buffer(src, 0, &rb, 0, bytes);
        queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        rb.slice(0..bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let view = rb.slice(0..bytes).get_mapped_range();
        let out = view.to_vec();
        drop(view);
        rb.unmap();
        out
    }

    fn gpu_route_select(logits: &[f32], top_k: usize) -> Option<(Vec<u32>, Vec<f32>, u32)> {
        let (_, device, queue) = create_gpu_device().ok()?;
        let (bgl, pipe) = ops_pipeline(&device, "moe_route_select");
        let mut p = [0u32; 32];
        p[0] = logits.len() as u32; // n
        p[12] = top_k as u32; // a
        p[4] = 0; // off0
        p[5] = 0; // off1
        p[6] = 0; // off2
        let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test-route-p"),
            contents: bytemuck::cast_slice(&p),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let b0 = storage_init(&device, "test-route-logits", bytemuck::cast_slice(logits));
        let b1 = storage_buffer(&device, "test-route-idx", ((top_k + 1) * 4) as u64);
        let b2 = storage_buffer(&device, "test-route-w", (top_k.max(1) * 4) as u64);
        let dummy = storage_init(&device, "test-dummy", &[0u8; 16]);
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: pbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: b1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: b2.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: dummy.as_entire_binding(),
            },
        ];
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test-route-bg"),
            layout: &bgl,
            entries: &entries,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-route-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("test-route-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        let idx_raw = read_back(&device, &queue, &b1, ((top_k + 1) * 4) as u64);
        let w_raw = read_back(&device, &queue, &b2, (top_k.max(1) * 4) as u64);
        let idx: Vec<u32> = idx_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let w: Vec<f32> = w_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Some((idx[..top_k].to_vec(), w[..top_k].to_vec(), idx[top_k]))
    }

    fn gpu_indexer_select(
        scores: &[f32],
        budget_blocks: usize,
        ratio: usize,
        tail_count: usize,
        out_words: usize,
    ) -> Option<Vec<u32>> {
        let (_, device, queue) = create_gpu_device().ok()?;
        let (bgl, pipe) = ops_pipeline(&device, "indexer_select_attended");
        let mut p = [0u32; 32];
        p[1] = budget_blocks as u32; // k
        p[12] = ratio as u32; // a
        p[13] = (scores.len() * ratio + tail_count - 1) as u32; // b
        p[4] = 0;
        p[5] = 0;
        let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test-indexer-p"),
            contents: bytemuck::cast_slice(&p),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let b0 = storage_init(&device, "test-indexer-scores", bytemuck::cast_slice(scores));
        let b1 = storage_buffer(&device, "test-indexer-pos", (out_words * 4) as u64);
        let dummy = storage_init(&device, "test-dummy", &[0u8; 16]);
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: pbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: b1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: dummy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: dummy.as_entire_binding(),
            },
        ];
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test-indexer-bg"),
            layout: &bgl,
            entries: &entries,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-indexer-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("test-indexer-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        let raw = read_back(&device, &queue, &b1, (out_words * 4) as u64);
        Some(
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }

    #[test]
    fn gpu_route_select_matches_cpu_semantics_on_ties_extremes_and_nonfinite() {
        use crate::qwen4exp::ops::moe_route;
        let Some(_) = gpu_route_select(&[0.0], 1) else {
            eprintln!("skipping gpu_route_select_matches_cpu_semantics_on_ties_extremes_and_nonfinite: no GPU adapter");
            return;
        };
        let mut cases: Vec<Vec<f32>> = vec![
            vec![0.0; 16],
            vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 0.0, 0.0],
            (0..256)
                .map(|i| ((i * 37 + 11) % 97) as f32 * 0.125 - 6.0)
                .collect(),
        ];
        let mut extreme: Vec<f32> = vec![-1.0e35; 12];
        extreme[7] = -0.5e35;
        extreme[3] = -2.0e35;
        cases.push(extreme);
        for logits in cases {
            let (idx, weights, flag) = gpu_route_select(&logits, 8).unwrap();
            assert_eq!(flag, 0);
            let mut cpu_logits = logits.clone();
            let (cpu_idx, cpu_w) = moe_route(&mut cpu_logits, 8);
            assert_eq!(idx, cpu_idx.iter().map(|&i| i as u32).collect::<Vec<_>>());
            for (g, c) in weights.iter().zip(cpu_w.iter()) {
                assert!(
                    (g - c).abs() < 2.0e-5,
                    "route weight mismatch GPU {g} CPU {c} (logits {logits:?})"
                );
            }
        }
        // Non-finite logits are flagged instead of producing a silent selection.
        let bad_nan = vec![0.0, f32::NAN, 1.0, 2.0];
        let (_, _, flag) = gpu_route_select(&bad_nan, 2).unwrap();
        assert_eq!(flag, 1, "NaN router logits must set the non-finite flag");
        let bad_inf = vec![0.0, f32::INFINITY, 1.0, 2.0];
        let (_, _, flag) = gpu_route_select(&bad_inf, 2).unwrap();
        assert_eq!(flag, 1, "+inf router logits must set the non-finite flag");
    }

    #[test]
    fn gpu_indexer_select_matches_cpu_on_ties_tails_and_bounds() {
        use crate::qwen4exp::ops::{indexer_attended_positions, select_indexer_blocks};
        let Some(_) = gpu_indexer_select(&[0.0, 1.0], 1, 4, 0, 8) else {
            eprintln!(
                "skipping gpu_indexer_select_matches_cpu_on_ties_tails_and_bounds: no GPU adapter"
            );
            return;
        };
        let cases: Vec<(Vec<f32>, usize, usize, usize)> = vec![
            (vec![0.0; 12], 5, 4, 0),
            ((0..20).map(|i| (i % 4) as f32).collect(), 3, 4, 2),
            (
                (0..64).map(|i| ((i * 29 + 5) % 17) as f32 - 8.0).collect(),
                7,
                3,
                1,
            ),
            (
                (0..300)
                    .map(|i| ((i * 13 + 7) % 23) as f32 * -0.25)
                    .collect(),
                128,
                4,
                3,
            ),
        ];
        for (scores, budget, ratio, tail) in cases {
            let n = scores.len();
            let tail_start = (n * ratio) as u32;
            let out_len = budget * ratio + tail;
            let gpu = gpu_indexer_select(&scores, budget, ratio, tail, out_len).unwrap();
            let cpu_sel = select_indexer_blocks(&scores, budget);
            let cpu_pos = indexer_attended_positions(n, tail, ratio, &cpu_sel);
            assert_eq!(gpu.len(), out_len);
            let gpu_pos: Vec<u32> = gpu.iter().copied().take(cpu_pos.len()).collect();
            assert_eq!(
                gpu_pos,
                cpu_pos.iter().map(|&p| p as u32).collect::<Vec<_>>(),
                "indexer selection mismatch (budget {budget}, ratio {ratio}, tail {tail})"
            );
            assert!(gpu_pos.windows(2).all(|w| w[0] < w[1]));
            assert!(gpu_pos.iter().all(|&p| p < tail_start + tail as u32));
        }
    }

    fn gpu_indexer_select_radix(
        scores: &[f32],
        budget_blocks: usize,
        ratio: usize,
        tail_count: usize,
        out_words: usize,
    ) -> Option<Vec<u32>> {
        let (_, device, queue) = create_gpu_device().ok()?;
        let entries_list = [
            "indexer_radix_init",
            "indexer_radix_hist",
            "indexer_radix_step",
            "indexer_radix_count",
            "indexer_radix_prefix",
            "indexer_radix_emit",
        ];
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("test-radix-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("test-radix-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("test-radix-mod"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/qwen4_ops.wgsl").into()),
        });
        let pipes: HashMap<&str, wgpu::ComputePipeline> = entries_list
            .into_iter()
            .map(|e| (e, make_pipe(&device, &pl, &module, e)))
            .collect();
        let pos_off = 0u32;
        let sel_off = out_words.next_multiple_of(4) as u32;
        let scratch_words = sel_off as usize + INDEXER_RADIX_SCRATCH_WORDS;
        let b_scores = storage_init(&device, "test-radix-scores", bytemuck::cast_slice(scores));
        let b_scratch = storage_buffer(&device, "test-radix-scratch", (scratch_words * 4) as u64);
        let dummy = storage_init(&device, "test-radix-dummy", &[0u8; 16]);
        let g = INDEXER_RADIX_GROUPS;
        let base_p = OpParams::new()
            .k(budget_blocks)
            .a(ratio as u32)
            .b((scores.len() * ratio + tail_count - 1) as u32)
            .c(scores.len() as u32)
            .f(g)
            .off(1, pos_off)
            .off(2, sel_off)
            .h(scratch_words as u32);
        let make_bg = |p: OpParams, bufs: [&wgpu::Buffer; 8]| {
            let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test-radix-p"),
                contents: bytemuck::cast_slice(&p.0),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let entries = [
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bufs[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bufs[1].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bufs[2].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bufs[3].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bufs[4].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: bufs[5].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: bufs[6].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: bufs[7].as_entire_binding(),
                },
            ];
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test-radix-bg"),
                layout: &bgl,
                entries: &entries,
            })
        };
        let only_s = [
            &dummy, &dummy, &b_scratch, &dummy, &dummy, &dummy, &dummy, &dummy,
        ];
        let scores_s = [
            &b_scores, &dummy, &b_scratch, &dummy, &dummy, &dummy, &dummy, &dummy,
        ];
        let emit_s = [
            &b_scores, &b_scratch, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
        ];
        let dispatches = vec![
            ("indexer_radix_init", make_bg(base_p, only_s), 1u32),
            (
                "indexer_radix_hist",
                make_bg(base_p.d(24).e(0), scores_s),
                g,
            ),
            ("indexer_radix_step", make_bg(base_p.d(24).e(0), only_s), 1),
            (
                "indexer_radix_hist",
                make_bg(base_p.d(16).e(0xff00_0000), scores_s),
                g,
            ),
            (
                "indexer_radix_step",
                make_bg(base_p.d(16).e(0xff00_0000), only_s),
                1,
            ),
            (
                "indexer_radix_hist",
                make_bg(base_p.d(8).e(0xffff_0000), scores_s),
                g,
            ),
            (
                "indexer_radix_step",
                make_bg(base_p.d(8).e(0xffff_0000), only_s),
                1,
            ),
            (
                "indexer_radix_hist",
                make_bg(base_p.d(0).e(0xffff_ff00), scores_s),
                g,
            ),
            (
                "indexer_radix_step",
                make_bg(base_p.d(0).e(0xffff_ff00), only_s),
                1,
            ),
            ("indexer_radix_count", make_bg(base_p, scores_s), g),
            ("indexer_radix_prefix", make_bg(base_p, only_s), 1),
            ("indexer_radix_emit", make_bg(base_p, emit_s), g),
        ];
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-radix-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("test-radix-pass"),
                timestamp_writes: None,
            });
            for (name, bg, gx) in &dispatches {
                pass.set_pipeline(&pipes[*name]);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, 1, 1);
            }
        }
        queue.submit(Some(enc.finish()));
        let raw = read_back(&device, &queue, &b_scratch, (out_words * 4) as u64);
        Some(
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }

    #[test]
    fn gpu_indexer_radix_matches_cpu_including_large_context() {
        use crate::qwen4exp::ops::{indexer_attended_positions, select_indexer_blocks};
        let Some(_) = gpu_indexer_select_radix(&[0.0, 1.0], 1, 4, 0, 8) else {
            eprintln!(
                "skipping gpu_indexer_radix_matches_cpu_including_large_context: no GPU adapter"
            );
            return;
        };
        let large_ties: Vec<f32> = (0..87_351u32)
            .map(|i| {
                if i % 37 == 0 {
                    42.5
                } else {
                    ((i.wrapping_mul(2654435761) >> 16) % 4096) as f32 * 0.01
                }
            })
            .collect();
        let cases: Vec<(Vec<f32>, usize, usize, usize)> = vec![
            // Smaller than INDEXER_RADIX_GROUPS (32): tests empty trailing workgroups.
            (vec![0.0; 12], 5, 4, 0),
            ((0..20).map(|i| (i % 4) as f32).collect(), 3, 4, 2),
            (
                (0..64).map(|i| ((i * 29 + 5) % 17) as f32 - 8.0).collect(),
                7,
                3,
                1,
            ),
            (
                (0..8_192)
                    .map(|i| ((i * 13 + 7) % 23) as f32 * -0.25)
                    .collect(),
                512,
                4,
                3,
            ),
            // 349K-token context with dense ties spanning all 32 workgroups.
            (large_ties, 512, 4, 2),
        ];
        for (scores, budget, ratio, tail) in cases {
            let n = scores.len();
            let out_len = budget * ratio + tail;
            let cpu_sel = select_indexer_blocks(&scores, budget);
            let cpu_pos: Vec<u32> = indexer_attended_positions(n, tail, ratio, &cpu_sel)
                .into_iter()
                .map(|p| p as u32)
                .collect();
            let single = gpu_indexer_select(&scores, budget, ratio, tail, out_len).unwrap();
            let radix = gpu_indexer_select_radix(&scores, budget, ratio, tail, out_len).unwrap();
            assert_eq!(
                single[..cpu_pos.len()],
                cpu_pos[..],
                "single-WG 8-bit radix mismatch (n={n}, budget={budget}, ratio={ratio}, tail={tail})"
            );
            assert_eq!(
                radix[..cpu_pos.len()],
                cpu_pos[..],
                "multi-WG 8-bit radix mismatch (n={n}, budget={budget}, ratio={ratio}, tail={tail})"
            );
        }
    }

    /// Reference model of `expert_resolve`: hits first, then misses in rank
    /// order, each evicting the least recently used slot (lowest index first).
    struct LruModel {
        now: u32,
        expert_of: Vec<Option<u32>>,
        used: Vec<u32>,
    }

    impl LruModel {
        /// Slot per rank and the `(expert, slot)` fetches.
        fn resolve(&mut self, experts: &[u32]) -> (Vec<u32>, Vec<(u32, u32)>) {
            self.now += 1;
            for (expert, used) in self.expert_of.iter().zip(&mut self.used) {
                if expert.is_some_and(|e| experts.contains(&e)) {
                    *used = self.now;
                }
            }
            let mut fetches = Vec::new();
            let slots = experts
                .iter()
                .map(|&expert| {
                    if let Some(slot) = self.expert_of.iter().position(|&e| e == Some(expert)) {
                        return slot as u32;
                    }
                    let slot = (0..self.used.len()).min_by_key(|&s| self.used[s]).unwrap();
                    self.expert_of[slot] = Some(expert);
                    self.used[slot] = self.now;
                    fetches.push((expert, slot as u32));
                    slot as u32
                })
                .collect();
            (slots, fetches)
        }
    }

    #[test]
    fn gpu_expert_cache_matches_lru_model_and_fetches_experts() {
        check_expert_cache(0);
    }

    #[test]
    fn gpu_expert_cache_leaves_copies_for_few_ranks_to_the_expert_kernels() {
        check_expert_cache(1);
        check_expert_cache(2);
    }

    /// `direct`: ranks up to which the expert kernels would copy an expert.
    fn check_expert_cache(direct: usize) {
        const EXPERTS: usize = 40;
        const SLOTS: usize = 13;
        const TOP_K: usize = 3;
        const TOKENS: usize = 4;
        const SLOT_VECS: usize = 4100; // More than one `expert_fetch` workgroup.
        let Ok((_, device, queue)) = create_gpu_device() else {
            return;
        };
        let source = include_str!("../shaders/qwen4_expert_cache.wgsl");
        let (resolve_bgl, resolve) = test_pipeline(&device, source, "expert_resolve");
        let (fetch_bgl, fetch) = test_pipeline(&device, source, "expert_fetch");
        let ranks = TOKENS * TOP_K;
        // Scratch: routes, slot table, fetch list, counters; `meta_off` is the
        // second of two layers.
        let route_words = TOKENS * (TOP_K + 1);
        let slot_off = route_words;
        let fetch_off = slot_off + ranks;
        let stats_off = fetch_off + 1 + 2 * ranks;
        let scratch_words = stats_off + EXPERT_STAT_WORDS;
        let layer_words = GpuExperts::meta_words(EXPERTS, SLOTS);
        let params = [
            EXPERTS as u32,
            SLOTS as u32,
            ranks as u32,
            TOP_K as u32,
            layer_words as u32,
            0,
            slot_off as u32,
            fetch_off as u32,
            stats_off as u32,
            SLOT_VECS as u32,
            direct as u32,
            0,
        ];
        let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let host_words: Vec<u32> = (0..EXPERTS * SLOT_VECS * 4)
            .map(|i| (i as u32).wrapping_mul(0x9e37_79b9))
            .collect();
        let copyable = |bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let scratch = copyable(scratch_words as u64 * 4);
        let meta = copyable(2 * layer_words as u64 * 4);
        let host = storage_init(&device, "test-host", bytemuck::cast_slice(&host_words));
        let cache = copyable((SLOTS * SLOT_VECS * 16) as u64);
        let dummy = storage_init(&device, "test-dummy", &[0u8; 16]);
        let bind = |layout: &wgpu::BindGroupLayout| {
            let buffers = [
                &pbuf, &scratch, &meta, &host, &cache, &dummy, &dummy, &dummy, &dummy,
            ];
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: &entries,
            })
        };
        let (resolve_bg, fetch_bg) = (bind(&resolve_bgl), bind(&fetch_bgl));
        let mut model = LruModel {
            now: 0,
            expert_of: vec![None; SLOTS],
            used: vec![0; SLOTS],
        };
        let (mut hits, mut misses, mut marked) = (0u32, 0u32, 0);
        let mut state = 7u32;
        for round in 0..24 {
            let mut scratch_init = vec![0u32; stats_off];
            let mut experts = Vec::new();
            for token in 0..TOKENS {
                let first = experts.len();
                while experts.len() < first + TOP_K {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    // A skewed distribution mixes hits, misses and repeats.
                    let expert = ((state >> 16) % EXPERTS as u32) % (1 + (state >> 8) % 40);
                    if !experts[first..].contains(&expert) {
                        experts.push(expert);
                    }
                }
                scratch_init[token * (TOP_K + 1)..][..TOP_K].copy_from_slice(&experts[first..]);
            }
            // The last round reports a non-finite router for one token.
            scratch_init[TOP_K] = (round == 23) as u32;
            queue.write_buffer(&scratch, 0, bytemuck::cast_slice(&scratch_init));
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&resolve);
                pass.set_bind_group(0, &resolve_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&fetch);
                pass.set_bind_group(0, &fetch_bg, &[]);
                pass.dispatch_workgroups(
                    SLOT_VECS.div_ceil(FETCH_GROUP_VECS) as u32,
                    ranks as u32,
                    1,
                );
            }
            queue.submit(Some(encoder.finish()));
            let bytes = read_back(&device, &queue, &scratch, scratch_words as u64 * 4);
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let (mut slots, mut fetches) = model.resolve(&experts);
            misses += fetches.len() as u32;
            hits += (ranks - fetches.len()) as u32;
            fetches.retain(|&(expert, _)| {
                let wanted = experts.iter().filter(|&&e| e == expert).count();
                if wanted <= direct {
                    for (slot, _) in slots.iter_mut().zip(&experts).filter(|p| *p.1 == expert) {
                        *slot |= (expert + 1) << 16;
                        marked += 1;
                    }
                }
                wanted > direct
            });
            assert_eq!(words[slot_off..slot_off + ranks], slots, "round {round}");
            assert_eq!(words[fetch_off] as usize, fetches.len(), "round {round}");
            let listed: Vec<(u32, u32)> = words[fetch_off + 1..][..2 * fetches.len()]
                .chunks_exact(2)
                .map(|pair| (pair[0], pair[1]))
                .collect();
            assert_eq!(listed, fetches, "round {round}");
            assert_eq!(
                words[stats_off..],
                [
                    (round == 23) as u32,
                    hits,
                    misses,
                    misses * SLOT_VECS as u32,
                    0
                ],
                "round {round}"
            );
        }
        assert!(hits > 0 && misses as usize > SLOTS, "{hits} {misses}");
        assert_eq!(marked > 0, direct > 0);
        if direct > 0 {
            // The marked experts were never copied.
            return;
        }
        let bytes = read_back(&device, &queue, &cache, cache.size());
        for (slot, expert) in model.expert_of.iter().enumerate() {
            let expert = expert.expect("every slot was filled") as usize;
            let stride = SLOT_VECS * 16;
            let expected: &[u8] = bytemuck::cast_slice(&host_words);
            assert!(
                bytes[slot * stride..][..stride] == expected[expert * stride..][..stride],
                "slot {slot} does not hold expert {expert}"
            );
        }
    }

    #[test]
    fn bf16_packing_is_lossless_or_refused() {
        let bytes =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let values = [1.0f32, -0.0078125, f32::from_bits(0x6102_0000), 0.0];
        let packed = pack_bf16(&bytes(&values)).unwrap();
        let unpacked: Vec<f32> = packed
            .chunks_exact(2)
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        assert_eq!(unpacked, values);
        assert!(pack_bf16(&bytes(&[1.0, 0.1])).is_none());
    }

    /// The pruned output head must find the best logit of every token, although
    /// most rows are only estimated.
    #[test]
    fn gpu_head_refines_every_row_that_may_be_best() {
        const ROWS: usize = 9001; // Three spans, the last row group is short.
        const COLS: usize = 1120; // More than one round of the loop over blocks.
        const TOKENS: usize = 2;
        let Ok((_, device, queue)) = create_gpu_device() else {
            return;
        };
        let mut state = 1u32;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as f32 / 65536.0 - 0.5
        };
        let mut raw = Vec::with_capacity(ROWS * COLS / 32 * 34);
        let mut weights = Vec::with_capacity(ROWS * COLS);
        for _ in 0..ROWS * COLS / 32 {
            let scale = half::f16::from_f32(0.01 + 0.004 * random());
            raw.extend_from_slice(&scale.to_le_bytes());
            for _ in 0..32 {
                let value = (250.0 * random()) as i8;
                raw.push(value as u8);
                weights.push(scale.to_f32() * f32::from(value));
            }
        }
        let head = split_halves(&pack_q8_0(&raw, COLS), ROWS, COLS);
        let groups = ROWS.div_ceil(4);
        let half_vecs = groups * COLS / 32 * 4;
        let bounds = head.len() / 16 - groups;
        // Every token slot holds the activations, the logits and the limit.
        let stride = (COLS + ROWS + 2).next_multiple_of(4);
        let mut scratch = vec![0.0f32; TOKENS * stride];
        for token in scratch.chunks_exact_mut(stride) {
            token[..COLS].iter_mut().for_each(|x| *x = 4.0 * random());
        }
        let logits: Vec<Vec<f32>> = scratch
            .chunks_exact(stride)
            .map(|token| {
                let rows = weights.chunks_exact(COLS);
                rows.map(|row| row.iter().zip(token).map(|(w, x)| w * x).sum())
                    .collect()
            })
            .collect();
        let mut p = [0u32; GEMV_UNIFORM_WORDS];
        p[0] = ROWS as u32;
        p[1] = COLS as u32;
        p[4] = COLS as u32;
        p[7] = half_vecs as u32;
        p[9] = stride as u32;
        p[10] = stride as u32;
        p[12] = TOKENS as u32;
        p[18] = 2 * half_vecs as u32;
        p[20] = bounds as u32;
        p[21] = (COLS + ROWS) as u32;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&p),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let head = storage_init(&device, "test-head", &head);
        let bytes = (scratch.len() * 4) as u64;
        let scratch = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&scratch),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let dummy = storage_init(&device, "test-dummy", &[0u8; 16]);
        let source = quant_shader_source();
        let spans = ROWS.div_ceil(HEAD_LIMIT_ROWS) as u32;
        let mut estimates = 0;
        for (entry, grid) in [
            (HEAD_UPPER[TOKENS - 1], (groups as u32, 1)),
            ("head_limits", (spans, TOKENS as u32)),
            (HEAD_REFINE[TOKENS - 1], (groups as u32, 1)),
        ] {
            let (layout, pipe) = test_pipeline(&device, &source, entry);
            let buffers = [
                &params, &head, &scratch, &scratch, &dummy, &dummy, &dummy, &dummy, &dummy,
            ];
            let entries: Vec<_> = buffers
                .iter()
                .zip(0..)
                .map(|(buffer, binding)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &entries,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(grid.0, grid.1, 1);
            }
            queue.submit(Some(encoder.finish()));
            let words = read_back(&device, &queue, &scratch, bytes);
            let words: Vec<f32> = words
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            for (token, exact) in words.chunks_exact(stride).zip(&logits) {
                let got = &token[COLS..COLS + ROWS];
                let best = |values: &[f32]| {
                    let rows = values.iter().zip(0..);
                    rows.fold(
                        (f32::MIN, 0),
                        |a, (&v, row)| if v > a.0 { (v, row) } else { a },
                    )
                };
                if entry == HEAD_REFINE[TOKENS - 1] {
                    let (value, row) = best(got);
                    let (want, want_row) = best(exact);
                    assert_eq!(row, want_row);
                    assert!((value - want).abs() < 1e-4 * want.abs(), "{value} {want}");
                } else if entry == HEAD_UPPER[TOKENS - 1] {
                    let differs = got
                        .iter()
                        .zip(exact)
                        .filter(|(a, b)| (*a - *b).abs() > 1e-2);
                    estimates += differs.count();
                }
            }
        }
        assert!(estimates > ROWS, "{estimates}");
    }

    #[test]
    fn expert_cache_chunk_sizes_are_exact_and_bounded() {
        let slot_bytes = 2_301_952usize;
        let total_slots = 3731usize;
        let target = 256 * 1024 * 1024u64;
        let chunks = expert_cache_chunk_slots(total_slots, slot_bytes, target);
        assert_eq!(chunks.iter().sum::<usize>(), total_slots);
        assert_eq!(chunks.last().copied(), Some(19));
        assert!(chunks.iter().all(|&n| n > 0 && n <= 116));
        let allocated: u64 = chunks.iter().map(|&n| n as u64 * slot_bytes as u64).sum();
        assert_eq!(allocated, total_slots as u64 * slot_bytes as u64);
        assert!(chunks
            .iter()
            .all(|&n| n as u64 * slot_bytes as u64 <= target));
        // Small caches (fewer slots than one full chunk) fit in one exact chunk.
        assert_eq!(expert_cache_chunk_slots(3, slot_bytes, target), vec![3]);
        assert_eq!(
            expert_cache_chunk_slots(0, slot_bytes, target),
            Vec::<usize>::new()
        );
        // A single slot larger than the chunk target still gets one exact chunk.
        let big = 300 * 1024 * 1024usize;
        assert_eq!(expert_cache_chunk_slots(2, big, target), vec![1, 1]);
    }

    #[test]
    fn expert_layout_rejects_unaligned_row_strides() {
        // Q8_0 cols=96 -> 102-byte row stride (not a multiple of 4).
        let err = validate_expert_layout("gate", GemvKind::Q8_0, 96, 2, 4, 8, 8 * 102)
            .expect_err("Q8_0 row stride 102 must be rejected");
        assert!(matches!(err, EngineError::UnsupportedFeature(_)));
        assert!(err.to_string().contains("word-aligned"), "{err}");
        // Q6_K cols=256 -> 210-byte row stride (not a multiple of 4).
        let err = validate_expert_layout("down", GemvKind::Q6K, 256, 2, 4, 8, 8 * 210)
            .expect_err("Q6_K row stride 210 must be rejected");
        assert!(matches!(err, EngineError::UnsupportedFeature(_)));
        // Q4_K cols=64 is not block-aligned at all.
        assert!(validate_expert_layout("up", GemvKind::Q4K, 64, 2, 4, 8, 8 * 48).is_err());
        // Block- and word-aligned shapes are accepted with exact slice bytes.
        let (_, sub) = validate_expert_layout("g", GemvKind::Q8_0, 64, 2, 4, 8, 8 * 68).unwrap();
        assert_eq!(sub, 4 * 68);
        let (_, sub) = validate_expert_layout("d", GemvKind::Q6K, 512, 2, 4, 8, 8 * 420).unwrap();
        assert_eq!(sub, 4 * 420);
        assert!(validate_expert_layout("u", GemvKind::Q4K, 256, 2, 4, 8, 8 * 144).is_ok());
        // Wrong total row count or byte size stays an error.
        assert!(validate_expert_layout("g", GemvKind::Q8_0, 64, 2, 4, 7, 7 * 68).is_err());
        assert!(validate_expert_layout("g", GemvKind::Q8_0, 64, 2, 4, 8, 8 * 67).is_err());
    }

    #[test]
    fn capacity_limits_are_enforced_before_allocation() {
        use crate::config::KvCacheType;
        let cfg = synthetic_config();
        let generous = 1u64 << 40;
        let ok =
            validate_gpu_capacity(&cfg, 8, false, KvCacheType::F16, generous, generous).unwrap();
        assert!(ok.scratch_bytes > 0);
        assert_eq!(
            ok.state_bytes,
            ok.state
                .buffers()
                .iter()
                .map(|b| b.1 * b.2 * 4)
                .sum::<u64>()
        );
        let i8_large =
            validate_gpu_capacity(&cfg, 1024, false, KvCacheType::Int8, generous, generous)
                .unwrap();
        let f16_large =
            validate_gpu_capacity(&cfg, 1024, false, KvCacheType::F16, generous, generous).unwrap();
        assert_eq!(i8_large.state.kv * 2, f16_large.state.kv);
        assert!(i8_large.state.kv_scales > 0);
        assert!(i8_large.state_bytes < f16_large.state_bytes);
        let draft =
            validate_gpu_capacity(&cfg, 8, true, KvCacheType::F16, generous, generous).unwrap();
        assert!(draft.state_bytes > ok.state_bytes);
        assert!(draft.scratch_bytes > ok.scratch_bytes);
        assert!(ok.readback_bytes > 0);
        let err = validate_gpu_capacity(&cfg, 8, false, KvCacheType::F16, 1024, 1024)
            .expect_err("tiny buffer limit must reject the scratch arena");
        assert!(matches!(err, EngineError::UnsupportedFeature(_)));
        assert!(err.to_string().contains("adapter buffer"), "{err}");
        let err = validate_gpu_capacity(
            &cfg,
            2_000_000_000,
            false,
            KvCacheType::F16,
            generous,
            generous,
        )
        .expect_err("huge context must be rejected before allocation");
        assert!(matches!(err, EngineError::UnsupportedFeature(_)));
        let text = err.to_string();
        assert!(text.contains("u32") || text.contains("buffer"), "{text}");
    }

    #[test]
    fn expert_cache_acquire_evicts_lru_and_reloads() {
        // Pure metadata test (no device buffers needed): slots_per_chunk=2,
        // slot_bytes=8, 3 slots, every key a different (layer, expert).
        let mut cache = ExpertCache {
            chunks: Vec::new(),
            slots_per_chunk: 2,
            slot_bytes: 8,
            keys: vec![None; 3],
            stamps: vec![0; 3],
            map: HashMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            uploaded_bytes: 0,
        };
        let (s0, hit) = cache.acquire(0, 0);
        assert!(!hit && s0 < 3);
        let (s1, hit) = cache.acquire(0, 1);
        assert!(!hit && s1 != s0);
        let (s2, hit) = cache.acquire(0, 2);
        assert!(!hit && s2 != s0 && s2 != s1);
        // Hit refreshes (0,0) so (0,1) becomes LRU.
        assert_eq!(cache.acquire(0, 0), (s0, true));
        let (victim, hit) = cache.acquire(0, 3);
        assert!(!hit);
        assert_eq!(victim, s1, "LRU slot (0,1) must be evicted");
        assert_eq!(cache.map.get(&(0, 1)), None);
        // Reloading (0,1) evicts the next-LRU slot (0,2) and is a miss.
        let (reload, hit) = cache.acquire(0, 1);
        assert!(!hit);
        assert_eq!(reload, s2);
        assert_eq!(cache.acquire(0, 1), (reload, true));
        assert_eq!(cache.acquire(0, 0), (s0, true));
        let (hits, misses, uploaded) = cache.stats();
        assert_eq!(hits, 3);
        assert_eq!(misses, 5);
        assert_eq!(uploaded, 0);
        // Slot locations are chunk-relative and cover exact final chunks.
        assert_eq!(cache.slot_location(0), (0, 0));
        assert_eq!(cache.slot_location(1), (0, 8));
        assert_eq!(cache.slot_location(2), (1, 0));
    }
    /// Reading a real text in long and in short passes: speed, and how much the logits
    /// after it differ.
    #[test]
    #[ignore = "needs the model, MODEL=path"]
    fn long_passes_in_a_real_model() {
        const CAPACITY: usize = 8192;
        let gguf = Arc::new(GgufFile::open(std::env::var("MODEL").unwrap()).unwrap());
        let cfg = Qwen4ExpConfig::from_gguf(&gguf).unwrap();
        let tokenizer = loki_tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
        let tokens = tokenizer.encode(include_str!("../lookahead.rs"));
        let shared = Qwen4ExpGpuShared::new(gguf, cfg, CAPACITY, 1, None, None, true).unwrap();
        let mut runner = Qwen4ExpGpuRunner::from_shared(shared, CAPACITY).unwrap();
        for count in [1500, 6000] {
            let mut results = Vec::new();
            for step in [CAPACITY, CAPACITY, CAPACITY, PREFILL_CHUNK_TOKENS] {
                runner.reset();
                let before = runner.shared.cache_stats();
                let begin = std::time::Instant::now();
                let mut logits = Vec::new();
                for (i, part) in tokens[..count].chunks(step).enumerate() {
                    let last = i * step + part.len() == count;
                    let row = runner.prefill_batch(part, i * step, last).unwrap();
                    logits = row.unwrap_or_default();
                }
                let seconds = begin.elapsed().as_secs_f64();
                let after = runner.shared.cache_stats();
                eprintln!(
                    "{count} tokens, {step} at a time: {:.0} tok/s, {:.1} MB per token",
                    count as f64 / seconds,
                    (after.2 - before.2) as f64 / count as f64 / 1e6,
                );
                results.push(logits);
            }
            let (long, short) = (&results[2], &results[3]);
            let top = |row: &[f32]| (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b]));
            let size = short.iter().fold(0.0f32, |most, v| most.max(v.abs()));
            let error = long.iter().zip(short).map(|(a, b)| (a - b).abs());
            eprintln!(
                "greatest difference {:.4} of {size:.1}, tokens {:?} and {:?}",
                error.fold(0.0f32, f32::max),
                top(long),
                top(short),
            );
        }
    }

    /// Times of passes over real text, with and without the draft block.
    #[test]
    #[ignore = "needs the model, MODEL=path"]
    fn times_of_passes_in_a_real_model() {
        let gguf = Arc::new(GgufFile::open(std::env::var("MODEL").unwrap()).unwrap());
        let cfg = Qwen4ExpConfig::from_gguf(&gguf).unwrap();
        let tokenizer = loki_tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
        let text = include_str!("../lookahead.rs");
        let tokens = tokenizer.encode(&text[..24_000]);
        for draft in [false, true] {
            let shared =
                Qwen4ExpGpuShared::new(gguf.clone(), cfg.clone(), 8192, 1, None, None, draft)
                    .unwrap();
            let mut runner = Qwen4ExpGpuRunner::from_shared(shared, 8192).unwrap();
            runner.prefill_batch(&tokens[..1500], 0, true).unwrap();
            for round in 0..2 {
                for count in 1..=PREFILL_CHUNK_TOKENS {
                    let before = runner.shared.cache_stats();
                    let mut times: Vec<f64> = (0..40)
                        .map(|_| {
                            let pos = runner.position();
                            let begin = std::time::Instant::now();
                            let next = &tokens[pos..pos + count];
                            runner.speculate(next, pos, 0, false).unwrap();
                            begin.elapsed().as_secs_f64() * 1e3
                        })
                        .collect();
                    let mean = times.iter().sum::<f64>() / times.len() as f64;
                    times.sort_by(f64::total_cmp);
                    let after = runner.shared.cache_stats();
                    eprintln!(
                        "draft {draft}, round {round}, {count} tokens: median {:.1} mean {mean:.1} ms, {} experts, {} fetched, {:.1} MB",
                        times[20],
                        (after.0 + after.1 - before.0 - before.1) / 40,
                        (after.1 - before.1) / 40,
                        (after.2 - before.2) as f64 / 40e6,
                    );
                }
            }
        }
    }
}
