//! Dense part of the MiniMax-M3 forward pass on the GPU.
//!
//! Projections, norms, routers, shared experts and the output head read the same
//! weights for every token, so they are kept in VRAM. The routed experts stay next
//! to their RAM tier: the expert inputs and router scores of a layer come back
//! after [`DensePass::feed_forward`]. The attention runs in [`attention`], next to
//! a [`GpuCache`] for every sequence. Shapes that its kernels do not handle leave
//! it to the CPU, which costs another round trip per layer for its inputs
//! ([`DensePass::project`]). The residual stream never leaves the GPU.

mod attention;

use std::ops::Range;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, MutexGuard};

use loki_gguf::{GgmlType, GgufFile};

use crate::gpu::{
    adapter_name_matches_filter, create_gpu_device, gemv4_width, list_adapters, quant_gemv4_source,
    GEMV4_LANES,
};
use crate::gpu_awake::{Awake, GpuKeepAwake};
use crate::gpu_gemm::{self, DenseParams, Groups};
use crate::gpu_memory::WeightBuffer;
use crate::gpu_stream::{ExpertStream, OnDemand};
use crate::host_experts::{HostExperts, RoutedExpert, MAX_PROMPT_CHUNK};
use crate::minimaxm3::config::MinimaxM3Config;
use crate::minimaxm3::runner::{Projections, PREFILL_CHUNK};
use crate::planner::{DEFAULT_VRAM_BUDGET_MIB, MIB};
use crate::EngineError;

use attention::AttentionKernels;
pub(crate) use attention::GpuCache;

/// Distance between parameter blocks; every adapter supports this alignment.
const PARAMS_STRIDE: usize = 256;
/// Size of a parameter block, large enough for every kernel.
const PARAMS_BYTES: u64 = std::mem::size_of::<DenseParams>() as u64;
/// Bindings of [`gpu_gemm::dense`] in the bind groups of this module.
const GEMM_BINDINGS: &str = "
@group(0) @binding(1) var<storage, read_write> B0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> TABLES: array<u32>;
";
/// Marks an unused operand of an elementwise step.
const NONE: u32 = u32::MAX;
const UPLOAD_CHUNK: usize = 4 << 20;
const UPLOAD_THREADS: usize = 16;
/// Fewer tokens do not fill the kernels that multiply many vectors at once.
const GEMM_MIN_TOKENS: usize = 8;
/// Shorter chunks leave the routed experts to the CPU.
const STREAM_MIN_TOKENS: usize = PREFILL_CHUNK;
/// VRAM that the experts of long chunks need next to their inputs and outputs.
const STREAM_BYTES: u64 = 512 * MIB;

fn gpu_err(message: impl std::fmt::Display) -> EngineError {
    EngineError::Inference(format!("minimaxm3 gpu: {message}"))
}

fn unsupported(message: impl std::fmt::Display) -> EngineError {
    EngineError::UnsupportedFeature(format!("minimaxm3 gpu: {message}"))
}

/// Name of the shader decoder for a weight type.
fn decoder(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::F32 => "f32",
        GgmlType::Q8_0 => "q8_0",
        GgmlType::Q3_K => "q3k",
        GgmlType::Q4_K => "q4k",
        GgmlType::Q5_K => "q5k",
        GgmlType::Q6_K => "q6k",
        _ => return None,
    })
}

struct Matrix {
    rows: u32,
    cols: u32,
    kind: &'static str,
    pipeline: usize,
    bindings: wgpu::BindGroup,
    _weights: WeightBuffer,
}

enum FeedForward {
    Dense {
        gate: usize,
        up: usize,
        down: usize,
    },
    Sparse {
        router: usize,
        /// Gate, up and down of the shared expert.
        shared: [usize; 3],
    },
}

struct LayerWeights {
    /// Query, key, value, indexer query and indexer key projections.
    projections: [usize; 5],
    output: usize,
    ffn: FeedForward,
}

#[derive(Clone, Copy)]
enum Bindings {
    /// Of the elementwise steps.
    Steps,
    Matrix(usize),
    /// Of the caches of the sequence and layer at hand.
    Cache,
}

struct Dispatch {
    pipeline: usize,
    bindings: Bindings,
    params: u32,
    groups: (u32, u32, u32),
}

#[derive(Default)]
struct LayerPlan {
    project: Vec<Dispatch>,
    /// Norms and rotations of the attention inputs, if the GPU does them.
    rotate: Vec<Dispatch>,
    feed_forward: Vec<Dispatch>,
    /// Router of the next layer on this layer's residual, to predict its experts.
    predict: Vec<Dispatch>,
}

/// Scratch offsets in floats, for a fixed number of tokens. Regions that are read
/// back together are adjacent.
#[derive(Clone, Copy, Default)]
struct Regions {
    x: usize,
    normed: usize,
    projections: [usize; 5],
    attention: usize,
    added: usize,
    ffn_input: usize,
    router: usize,
    predicted: usize,
    gate: usize,
    up: usize,
    ffn_output: usize,
    routed: usize,
    /// Sines and cosines of the positions.
    rotation: usize,
    /// Blocks that the queries look at.
    lists: usize,
    block_scores: usize,
    logits: usize,
    total: usize,
}

impl Regions {
    fn new(cfg: &MinimaxM3Config, tokens: usize) -> Self {
        let mut total = 0;
        let mut take = |width: usize| {
            let at = total;
            total += width * tokens;
            at
        };
        let (hidden, ff) = (cfg.n_embd, cfg.n_ff.max(cfg.n_ff_expert));
        let mut regions = Self {
            x: take(hidden),
            normed: take(hidden),
            projections: projection_widths(cfg).map(&mut take),
            attention: take(cfg.q_dim()),
            added: take(hidden),
            ffn_input: take(hidden),
            router: take(cfg.n_expert),
            predicted: take(cfg.n_expert),
            gate: take(ff),
            up: take(ff),
            ffn_output: take(hidden),
            routed: take(hidden),
            rotation: take(cfg.rope_dim.next_multiple_of(4)),
            lists: take(cfg.n_head_kv * cfg.indexer_top_k.next_multiple_of(4)),
            ..Self::default()
        };
        regions.block_scores = total;
        total += attention::SCORE_FLOATS;
        regions.logits = total;
        regions.total = total + cfg.n_vocab;
        regions
    }
}

fn projection_widths(cfg: &MinimaxM3Config) -> [usize; 5] {
    [
        cfg.q_dim(),
        cfg.kv_dim(),
        cfg.kv_dim(),
        cfg.indexer_q_dim(),
        cfg.indexer_head_dim,
    ]
}

/// Dispatches of a whole forward pass; they only depend on the token count.
struct Plan {
    tokens: usize,
    regions: Regions,
    layers: Vec<LayerPlan>,
    head: Vec<Dispatch>,
    /// Attention of the pass; the same for every layer.
    attend: Vec<Dispatch>,
}

/// Inputs of the routed experts of a chunk, one row per token.
#[derive(Default)]
pub(crate) struct ExpertInputs {
    pub(crate) x: Vec<f32>,
    pub(crate) router: Vec<f32>,
    /// Predicted router scores of the next layer, if they were requested.
    pub(crate) predicted: Vec<f32>,
}

/// The dense weights in VRAM and everything needed to run them.
pub(crate) struct DenseGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter: String,
    cfg: MinimaxM3Config,
    pipelines: Vec<wgpu::ComputePipeline>,
    matrices: Vec<Matrix>,
    layers: Vec<LayerWeights>,
    head: usize,
    /// Kernels of [`gpu_gemm::dense`] per kind of weights and division.
    gemm: Vec<((&'static str, Groups), usize)>,
    op_bindings: wgpu::BindGroup,
    attention: Option<AttentionKernels>,
    norms: wgpu::Buffer,
    params: wgpu::Buffer,
    scratch: wgpu::Buffer,
    readback: wgpu::Buffer,
    weight_bytes: u64,
    awake: Option<GpuKeepAwake>,
    /// VRAM that may be used, and how much of it is.
    budget: u64,
    used: Arc<AtomicU64>,
    /// Most tokens of a pass.
    chunk: usize,
    /// Plan of the last pass; the lock is held while a pass runs.
    plan: Mutex<Option<Plan>>,
    /// Runs the routed experts of long chunks; made for the first one.
    stream: Mutex<OnDemand<ExpertStream>>,
}

/// Pipelines of `minimaxm3_ops.wgsl`; they come first in `DenseGpu::pipelines`.
const OPS: [&str; 3] = ["rms_norm", "residual", "swiglu"];
const RMS_NORM: usize = 0;
const RESIDUAL: usize = 1;
const SWIGLU: usize = 2;

/// Dispatches per layer next to the matrix products, rounded up.
const FIXED_OPS: usize = 12;
/// Matrix products per layer.
const MATRIX_OPS: usize = 11;

/// Where the parameters start that depend on the position.
fn attend_params(cfg: &MinimaxM3Config) -> usize {
    ((MATRIX_OPS + FIXED_OPS) * cfg.n_layer + FIXED_OPS) * PARAMS_STRIDE
}

fn params_bytes(cfg: &MinimaxM3Config) -> usize {
    attend_params(cfg) + attention::MAX_DISPATCHES * PARAMS_STRIDE
}

fn readback_floats(cfg: &MinimaxM3Config, tokens: usize) -> usize {
    let projections: usize = projection_widths(cfg).iter().sum();
    let inputs = cfg.n_embd + 2 * cfg.n_expert;
    (projections.max(inputs) * tokens).max(cfg.n_vocab)
}

/// Whether the tensor stays in VRAM (routed experts and the embedding do not).
fn is_dense_matrix(name: &str) -> bool {
    name == "output.weight"
        || (name.starts_with("blk.")
            && !name.contains("_exps.")
            && !name.contains("norm.")
            && name.ends_with(".weight"))
}

struct Loader<'a> {
    device: &'a Arc<wgpu::Device>,
    queue: &'a wgpu::Queue,
    gguf: &'a GgufFile,
    layout: &'a wgpu::BindGroupLayout,
    params: &'a wgpu::Buffer,
    scratch: &'a wgpu::Buffer,
    tables: &'a wgpu::Buffer,
    /// Matrix kernels in use, in pipeline order after [`OPS`].
    kernels: Vec<(&'static str, usize)>,
    matrices: Vec<Matrix>,
    bytes: u64,
}

fn bindings(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    weights: &wgpu::Buffer,
    scratch: &wgpu::Buffer,
    tables: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("loki-minimaxm3"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: params,
                    offset: 0,
                    size: wgpu::BufferSize::new(PARAMS_BYTES),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: weights.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: scratch.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: scratch.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: tables.as_entire_binding(),
            },
        ],
    })
}

impl Loader<'_> {
    /// Upload a matrix and return its index.
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> Result<usize, EngineError> {
        let info = self
            .gguf
            .tensor(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        if info.dims != [cols as u64, rows as u64] {
            return Err(gpu_err(format!(
                "tensor '{name}' has shape {:?}, expected [{cols}, {rows}]",
                info.dims
            )));
        }
        let kind = decoder(info.ty)
            .ok_or_else(|| unsupported(format!("tensor '{name}' uses {:?} weights", info.ty)))?;
        let row_bytes = cols / info.ty.block_size() * info.ty.type_size();
        let block = info.ty.block_size().max(64);
        if rows % 4 != 0 || cols % block != 0 || row_bytes % 4 != 0 || rows / 4 > 65_535 {
            return Err(unsupported(format!(
                "tensor '{name}' ({rows}x{cols} {:?}) does not fit the matrix kernels",
                info.ty
            )));
        }
        let bytes = self.gguf.tensor_bytes(name)?;
        let buffer = WeightBuffer::new(self.device, name, bytes.len() as u64);
        let size = wgpu::BufferSize::new(bytes.len() as u64);
        let view = size.and_then(|size| self.queue.write_buffer_with(&buffer, 0, size));
        let mut view = view.ok_or_else(|| gpu_err(format!("no memory to upload '{name}'")))?;
        copy_parallel(bytes, &mut view);
        drop(view);
        // Releases the staging memory of the previous uploads.
        self.queue.submit(None);
        self.device.poll(wgpu::Maintain::Poll);
        self.bytes += bytes.len() as u64;
        let kernel = (kind, GEMV4_LANES[gemv4_width(rows)]);
        let at = match self.kernels.iter().position(|&known| known == kernel) {
            Some(at) => at,
            None => {
                self.kernels.push(kernel);
                self.kernels.len() - 1
            }
        };
        self.matrices.push(Matrix {
            rows: rows as u32,
            cols: cols as u32,
            kind,
            pipeline: OPS.len() + at,
            bindings: bindings(
                self.device,
                self.layout,
                self.params,
                &buffer,
                self.scratch,
                self.tables,
            ),
            _weights: buffer,
        });
        Ok(self.matrices.len() - 1)
    }
}

/// Copy with several threads, so that page faults of the mapped file overlap.
fn copy_parallel(src: &[u8], dst: &mut [u8]) {
    let threads = src.len().div_ceil(UPLOAD_CHUNK).min(UPLOAD_THREADS);
    let jobs = Mutex::new(dst.chunks_mut(UPLOAD_CHUNK).zip(src.chunks(UPLOAD_CHUNK)));
    let work = || loop {
        let job = jobs.lock().unwrap_or_else(|p| p.into_inner()).next();
        let Some((dst, src)) = job else { return };
        dst.copy_from_slice(src);
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(work);
        }
        work();
    });
}

/// Captures wgpu errors, which would otherwise abort the process.
struct ErrorScope<'a>(Option<&'a wgpu::Device>);

impl<'a> ErrorScope<'a> {
    fn new(device: &'a wgpu::Device) -> Self {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        Self(Some(device))
    }

    fn close(&mut self) -> Option<wgpu::Error> {
        let device = self.0.take()?;
        let memory = pollster::block_on(device.pop_error_scope());
        let validation = pollster::block_on(device.pop_error_scope());
        memory.or(validation)
    }

    fn finish(mut self) -> Result<(), EngineError> {
        match self.close() {
            Some(error) => Err(gpu_err(error)),
            None => Ok(()),
        }
    }
}

impl Drop for ErrorScope<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

fn default_budget_mib() -> u64 {
    crate::gpu_memory::default_vram_budget_mib(DEFAULT_VRAM_BUDGET_MIB, false)
}

/// Whether an adapter is present and the dense weights fit the VRAM budget.
pub(crate) fn usable(gguf: &GgufFile, cfg: &MinimaxM3Config, vram_budget_mib: Option<u64>) -> bool {
    let budget_mib = vram_budget_mib.unwrap_or_else(default_budget_mib);
    let filter = std::env::var("LOKI_GPU_ADAPTER").unwrap_or_default();
    DenseGpu::required_bytes(gguf, cfg, PREFILL_CHUNK) <= budget_mib.saturating_mul(MIB)
        && list_adapters()
            .iter()
            .any(|adapter| adapter_name_matches_filter(&adapter.name, &filter))
}

impl DenseGpu {
    /// VRAM needed for the dense weights and passes of up to `tokens` tokens.
    fn required_bytes(gguf: &GgufFile, cfg: &MinimaxM3Config, tokens: usize) -> u64 {
        let weights: u64 = gguf
            .tensors()
            .iter()
            .filter(|tensor| is_dense_matrix(&tensor.name))
            .map(|tensor| tensor.byte_len)
            .sum();
        let floats = Regions::new(cfg, tokens).total + readback_floats(cfg, tokens);
        let working = (floats * 4 + params_bytes(cfg)) as u64;
        if tokens <= STREAM_MIN_TOKENS {
            return weights + working;
        }
        // Inputs, sums and the sums of the CPU.
        let experts = (3 * tokens * cfg.n_embd * 4) as u64;
        weights + working + experts + STREAM_BYTES
    }

    /// Upload the dense weights if they fit the VRAM budget.
    pub(crate) fn new(
        gguf: &GgufFile,
        cfg: &MinimaxM3Config,
        vram_budget_mib: Option<u64>,
    ) -> Result<Self, EngineError> {
        let budget_mib = vram_budget_mib.unwrap_or_else(default_budget_mib);
        let budget = budget_mib.saturating_mul(MIB);
        let required = Self::required_bytes(gguf, cfg, PREFILL_CHUNK);
        if required > budget {
            return Err(unsupported(format!(
                "the dense weights need {} MiB of VRAM, more than the budget of {budget_mib} MiB",
                required.div_ceil(MIB)
            )));
        }
        for width in projection_widths(cfg).into_iter().chain([
            cfg.n_embd,
            cfg.n_ff,
            cfg.n_ff_expert,
            cfg.n_expert,
        ]) {
            if width % 4 != 0 {
                return Err(unsupported(format!("width {width} is not a multiple of 4")));
            }
        }
        let (adapter, device, queue) = create_gpu_device().map_err(gpu_err)?;
        let limits = device.limits();
        let binding = u64::from(limits.max_storage_buffer_binding_size);
        let largest = binding.min(limits.max_buffer_size);
        // Long chunks are faster, because the weights are read once per chunk.
        let mut chunk = MAX_PROMPT_CHUNK;
        while chunk > PREFILL_CHUNK
            && (Self::required_bytes(gguf, cfg, chunk) > budget
                || Regions::new(cfg, chunk).total as u64 * 4 > largest)
        {
            chunk /= 2;
        }
        loop {
            let chunk_now = chunk.max(PREFILL_CHUNK);
            let scope = ErrorScope::new(&device);
            let name = adapter.name.clone();
            let gpu = Self::load(gguf, cfg, name, &device, &queue, chunk_now, budget);
            match scope.finish().and(gpu) {
                // Other programs may use a part of the budget.
                Err(_) if chunk_now > PREFILL_CHUNK => chunk = chunk_now / 4,
                done => return done,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gguf: &GgufFile,
        cfg: &MinimaxM3Config,
        adapter: String,
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        chunk: usize,
        budget: u64,
    ) -> Result<Self, EngineError> {
        let storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-minimaxm3"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(PARAMS_BYTES),
                    },
                    count: None,
                },
                storage(1),
                storage(2),
                storage(3),
                storage(4),
            ],
        });
        let buffer = |label: &str, bytes: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = buffer(
            "loki-minimaxm3-params",
            params_bytes(cfg),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let scratch = buffer(
            "loki-minimaxm3-scratch",
            Regions::new(cfg, chunk).total * 4,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let readback = buffer(
            "loki-minimaxm3-readback",
            readback_floats(cfg, chunk) * 4,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let words = gpu_gemm::table_words();
        let tables = buffer(
            "loki-minimaxm3-tables",
            words.len() * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        queue.write_buffer(&tables, 0, bytemuck::cast_slice(&words));

        // Attention and FFN norm of every layer, then the output norm.
        let mut norms = Vec::with_capacity((2 * cfg.n_layer + 1) * cfg.n_embd);
        for layer in 0..cfg.n_layer {
            for part in ["attn_norm", "ffn_norm"] {
                norms.extend(gguf.tensor_f32(&format!("blk.{layer}.{part}.weight"))?);
            }
        }
        norms.extend(gguf.tensor_f32("output_norm.weight")?);
        if norms.len() != (2 * cfg.n_layer + 1) * cfg.n_embd {
            return Err(gpu_err("unexpected norm weight length"));
        }
        norms.extend(attention::norm_weights(gguf, cfg)?);
        let norms_buffer = buffer(
            "loki-minimaxm3-norms",
            norms.len() * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        queue.write_buffer(&norms_buffer, 0, bytemuck::cast_slice(&norms));

        let mut loader = Loader {
            device,
            queue,
            gguf,
            layout: &layout,
            params: &params,
            scratch: &scratch,
            tables: &tables,
            kernels: Vec::new(),
            matrices: Vec::new(),
            bytes: 0,
        };
        let hidden = cfg.n_embd;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            let mut load = |name: &str, rows: usize, cols: usize| {
                loader.matrix(&format!("blk.{layer}.{name}.weight"), rows, cols)
            };
            let [q, k, v, idx_q, idx_k] = projection_widths(cfg);
            layers.push(LayerWeights {
                projections: [
                    load("attn_q", q, hidden)?,
                    load("attn_k", k, hidden)?,
                    load("attn_v", v, hidden)?,
                    load("indexer.q_proj", idx_q, hidden)?,
                    load("indexer.k_proj", idx_k, hidden)?,
                ],
                output: load("attn_output", hidden, q)?,
                ffn: if cfg.is_dense_layer(layer) {
                    FeedForward::Dense {
                        gate: load("ffn_gate", cfg.n_ff, hidden)?,
                        up: load("ffn_up", cfg.n_ff, hidden)?,
                        down: load("ffn_down", hidden, cfg.n_ff)?,
                    }
                } else {
                    FeedForward::Sparse {
                        router: load("ffn_gate_inp", cfg.n_expert, hidden)?,
                        shared: [
                            load("ffn_gate_shexp", cfg.n_ff_expert, hidden)?,
                            load("ffn_up_shexp", cfg.n_ff_expert, hidden)?,
                            load("ffn_down_shexp", hidden, cfg.n_ff_expert)?,
                        ],
                    }
                },
            });
        }
        let head = loader.matrix("output.weight", cfg.n_vocab, hidden)?;
        let Loader {
            kernels,
            matrices,
            bytes: weight_bytes,
            ..
        } = loader;

        let module = |label: &str, source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let ops = module(
            "loki-minimaxm3-ops",
            include_str!("../shaders/minimaxm3_ops.wgsl").to_string(),
        );
        let mut kinds: Vec<&str> = kernels.iter().map(|&(kind, _)| kind).collect();
        kinds.sort_unstable();
        kinds.dedup();
        let gemv = module("loki-minimaxm3-gemv", quant_gemv4_source(&kinds));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-minimaxm3"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module,
                entry_point: entry,
                compilation_options: Default::default(),
            })
        };
        let mut pipelines: Vec<_> = OPS.iter().map(|entry| pipeline(&ops, entry)).collect();
        for (kind, lanes) in kernels {
            pipelines.push(pipeline(&gemv, &format!("gemv4_{kind}_{lanes}")));
        }
        let mut gemm = Vec::new();
        for kind in kinds {
            for groups in Groups::ALL {
                let source = gpu_gemm::dense(kind, groups, GEMM_BINDINGS);
                gemm.push(((kind, groups), pipelines.len()));
                pipelines.push(pipeline(&module("loki-minimaxm3-gemm", source), "dense"));
            }
        }
        let attention = AttentionKernels::new(device, cfg, &mut pipelines);
        Ok(Self {
            gemm,
            attention,
            budget,
            used: Arc::new(AtomicU64::new(Self::required_bytes(gguf, cfg, chunk))),
            op_bindings: bindings(device, &layout, &params, &norms_buffer, &scratch, &tables),
            awake: GpuKeepAwake::new(device, queue),
            device: Arc::clone(device),
            queue: Arc::clone(queue),
            adapter,
            cfg: cfg.clone(),
            pipelines,
            matrices,
            layers,
            head,
            norms: norms_buffer,
            params,
            scratch,
            readback,
            weight_bytes,
            chunk,
            plan: Mutex::new(None),
            stream: Mutex::default(),
        })
    }

    pub(crate) fn gpu(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.device, &self.queue)
    }

    pub(crate) fn adapter(&self) -> &str {
        &self.adapter
    }

    pub(crate) fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Most tokens of a pass.
    pub(crate) fn chunk(&self) -> usize {
        self.chunk
    }

    /// Start a forward pass on the embedded tokens `x`, whose first position is
    /// `start`. For long chunks, the GPU can take a part of the routed experts from
    /// `host`.
    pub(crate) fn begin(
        &self,
        x: &[f32],
        start: usize,
        host: Option<&HostExperts>,
    ) -> Result<DensePass<'_>, EngineError> {
        let tokens = x.len() / self.cfg.n_embd;
        if tokens == 0 || tokens > self.chunk || x.len() != tokens * self.cfg.n_embd {
            return Err(gpu_err(format!("invalid chunk of {} values", x.len())));
        }
        let awake = self.awake.as_ref().map(GpuKeepAwake::hold);
        let mut plan = self.plan.lock().unwrap_or_else(|p| p.into_inner());
        let scope = ErrorScope::new(&self.device);
        if plan.as_ref().is_none_or(|plan| plan.tokens != tokens) {
            let mut planner = Planner {
                gpu: self,
                tokens,
                regions: Regions::new(&self.cfg, tokens),
                params: Vec::new(),
            };
            *plan = Some(planner.plan());
            self.queue.write_buffer(&self.params, 0, &planner.params);
        }
        if let (Some(kernels), Some(plan)) = (&self.attention, plan.as_mut()) {
            plan.attend = self.plan_attention(kernels, &plan.regions, start, tokens);
        }
        let stream = host.filter(|_| tokens > STREAM_MIN_TOKENS).map(|host| {
            let mut stream = self.stream.lock().unwrap_or_else(|p| p.into_inner());
            let new = |tokens| ExpertStream::new(&self.device, &self.queue, host, tokens);
            stream.get(self.chunk, self.chunk, new);
            stream
        });
        let pass = DensePass {
            gpu: self,
            scope,
            plan,
            stream,
            _awake: awake,
        };
        pass.upload(pass.plan().regions.x, x);
        Ok(pass)
    }
}

/// Builds the dispatches and parameter blocks of a [`Plan`].
struct Planner<'a> {
    gpu: &'a DenseGpu,
    tokens: usize,
    regions: Regions,
    params: Vec<u8>,
}

/// Operands of an elementwise step, as scratch offsets in floats.
#[derive(Default)]
struct Operands {
    x: usize,
    a: usize,
    b: Option<usize>,
    y: usize,
    /// Row of the norm weights.
    norm: usize,
}

impl Planner<'_> {
    fn params(&mut self, words: &[u32]) -> u32 {
        let at = self.params.len();
        self.params.extend_from_slice(bytemuck::cast_slice(words));
        self.params.resize(at + PARAMS_STRIDE, 0);
        at as u32
    }

    /// `y = matrix * x` for `tokens` rows.
    fn product(
        &mut self,
        out: &mut Vec<Dispatch>,
        matrix: usize,
        x: usize,
        y: usize,
        tokens: usize,
    ) {
        let gpu = self.gpu;
        let weights = &gpu.matrices[matrix];
        let (rows, cols) = (weights.rows, weights.cols);
        let (x, y) = (x as u32, y as u32);
        let wanted = (weights.kind, Groups::of(rows as usize, tokens));
        let gemm = gpu.gemm.iter().find(|(key, _)| *key == wanted);
        let (pipeline, params, groups) = match gemm {
            Some(&((_, groups), pipeline)) if tokens >= GEMM_MIN_TOKENS => {
                let params = DenseParams {
                    rows,
                    cols,
                    weights: 0,
                    x,
                    y,
                    x_step: cols,
                    y_step: rows,
                    tokens: tokens as u32,
                    head_words: 0,
                    padding: [0; 3],
                };
                let groups = groups.grid(tokens, rows as usize, 1);
                (
                    pipeline,
                    self.params(bytemuck::cast_slice(&[params])),
                    groups,
                )
            }
            _ => {
                let params = self.params(&[rows, cols, 0, x, y, cols, rows, 0]);
                (weights.pipeline, params, (rows / 4, 1, tokens as u32))
            }
        };
        out.push(Dispatch {
            pipeline,
            bindings: Bindings::Matrix(matrix),
            params,
            groups,
        });
    }

    fn step(
        &mut self,
        out: &mut Vec<Dispatch>,
        op: usize,
        width: usize,
        tokens: usize,
        at: Operands,
    ) {
        let vec4 = |floats: usize| (floats / 4) as u32;
        let params = self.params(&[
            vec4(width),
            tokens as u32,
            vec4(at.x),
            vec4(at.a),
            at.b.map_or(NONE, vec4),
            vec4(at.y),
            vec4(at.norm * self.gpu.cfg.n_embd),
            self.gpu.cfg.rms_eps.to_bits(),
        ]);
        out.push(Dispatch {
            pipeline: op,
            bindings: Bindings::Steps,
            params,
            groups: if op == RMS_NORM {
                (tokens as u32, 1, 1)
            } else {
                (vec4(width).div_ceil(64), tokens as u32, 1)
            },
        });
    }

    /// `ffn_output = down(swiglu(gate(input), up(input)))`.
    fn feed_forward(&mut self, out: &mut Vec<Dispatch>, [gate, up, down]: [usize; 3]) {
        let (at, tokens) = (self.regions, self.tokens);
        let width = self.gpu.matrices[gate].rows as usize;
        self.product(out, gate, at.ffn_input, at.gate, tokens);
        self.product(out, up, at.ffn_input, at.up, tokens);
        let operands = Operands {
            a: at.gate,
            b: Some(at.up),
            y: at.gate,
            ..Operands::default()
        };
        self.step(out, SWIGLU, width, tokens, operands);
        self.product(out, down, at.gate, at.ffn_output, tokens);
    }

    /// Add the feed-forward output of `layer` to the residual stream.
    fn finish_layer(&mut self, out: &mut Vec<Dispatch>, layer: usize) {
        let at = self.regions;
        let sparse = matches!(self.gpu.layers[layer].ffn, FeedForward::Sparse { .. });
        let operands = Operands {
            x: at.x,
            a: at.ffn_output,
            b: sparse.then_some(at.routed),
            ..Operands::default()
        };
        self.step(out, RESIDUAL, self.gpu.cfg.n_embd, self.tokens, operands);
    }

    fn norm(&mut self, out: &mut Vec<Dispatch>, x: usize, y: usize, norm: usize, tokens: usize) {
        let operands = Operands {
            x,
            y,
            norm,
            ..Operands::default()
        };
        self.step(out, RMS_NORM, self.gpu.cfg.n_embd, tokens, operands);
    }

    fn plan(&mut self) -> Plan {
        let (gpu, at, tokens) = (self.gpu, self.regions, self.tokens);
        let hidden = gpu.cfg.n_embd;
        let mut layers = Vec::with_capacity(gpu.layers.len());
        for (layer, weights) in gpu.layers.iter().enumerate() {
            let mut plan = LayerPlan::default();
            let out = &mut plan.project;
            if layer > 0 {
                self.finish_layer(out, layer - 1);
            }
            self.norm(out, at.x, at.normed, 2 * layer, tokens);
            for (matrix, y) in weights.projections.into_iter().zip(at.projections) {
                self.product(out, matrix, at.normed, y, tokens);
            }
            if let Some(kernels) = &gpu.attention {
                self.rotate(&mut plan.rotate, kernels, layer);
            }

            let out = &mut plan.feed_forward;
            self.product(out, weights.output, at.attention, at.added, tokens);
            let operands = Operands {
                x: at.x,
                a: at.added,
                ..Operands::default()
            };
            self.step(out, RESIDUAL, hidden, tokens, operands);
            self.norm(out, at.x, at.ffn_input, 2 * layer + 1, tokens);
            match weights.ffn {
                FeedForward::Dense { gate, up, down } => self.feed_forward(out, [gate, up, down]),
                FeedForward::Sparse { router, shared } => {
                    self.product(out, router, at.ffn_input, at.router, tokens);
                    self.feed_forward(out, shared);
                }
            }

            if let Some(LayerWeights {
                ffn: FeedForward::Sparse { router, .. },
                ..
            }) = gpu.layers.get(layer + 1)
            {
                // `added` is already part of the residual and free again.
                let out = &mut plan.predict;
                self.norm(out, at.x, at.added, 2 * layer + 3, tokens);
                self.product(out, *router, at.added, at.predicted, tokens);
            }
            layers.push(plan);
        }
        let mut head = Vec::new();
        self.finish_layer(&mut head, gpu.layers.len() - 1);
        let last = at.x + (tokens - 1) * hidden;
        self.norm(&mut head, last, at.normed, 2 * gpu.layers.len(), 1);
        self.product(&mut head, gpu.head, at.normed, at.logits, 1);
        Plan {
            tokens,
            regions: at,
            layers,
            head,
            attend: Vec::new(),
        }
    }
}

/// One forward pass. Its methods must be called layer by layer.
pub(crate) struct DensePass<'a> {
    gpu: &'a DenseGpu,
    scope: ErrorScope<'a>,
    plan: MutexGuard<'a, Option<Plan>>,
    stream: Option<MutexGuard<'a, OnDemand<ExpertStream>>>,
    _awake: Option<Awake<'a>>,
}

/// Floats of the scratch buffer to copy to the start of a buffer.
type Copy<'a> = (Range<usize>, &'a wgpu::Buffer);

impl DensePass<'_> {
    fn plan(&self) -> &Plan {
        self.plan.as_ref().expect("the pass has a plan")
    }

    fn upload(&self, at: usize, values: &[f32]) {
        self.gpu.queue.write_buffer(
            &self.gpu.scratch,
            at as u64 * 4,
            bytemuck::cast_slice(values),
        );
    }

    fn stream(&self) -> Option<&ExpertStream> {
        match &**self.stream.as_ref()? {
            OnDemand::Ready(stream) => Some(stream),
            _ => None,
        }
    }

    /// Submit the dispatches, followed by the copies.
    fn submit(
        &self,
        lists: &[&[Dispatch]],
        cache: Option<&wgpu::BindGroup>,
        copies: &[Copy<'_>],
    ) -> wgpu::SubmissionIndex {
        let gpu = self.gpu;
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let mut current = usize::MAX;
            for dispatch in lists.iter().copied().flatten() {
                if dispatch.pipeline != current {
                    pass.set_pipeline(&gpu.pipelines[dispatch.pipeline]);
                    current = dispatch.pipeline;
                }
                let bindings = match dispatch.bindings {
                    Bindings::Matrix(matrix) => &gpu.matrices[matrix].bindings,
                    Bindings::Steps => &gpu.op_bindings,
                    Bindings::Cache => cache.expect("a pass with attention has a cache"),
                };
                pass.set_bind_group(0, bindings, &[dispatch.params]);
                let (x, y, z) = dispatch.groups;
                pass.dispatch_workgroups(x, y, z);
            }
        }
        for (from, to) in copies {
            let (start, len) = (from.start as u64 * 4, from.len() as u64 * 4);
            encoder.copy_buffer_to_buffer(&gpu.scratch, start, to, 0, len);
        }
        gpu.queue.submit(Some(encoder.finish()))
    }

    /// Wait for `submission` and hand over the first `len` floats of the readback.
    fn read(
        &self,
        submission: wgpu::SubmissionIndex,
        len: usize,
        consume: impl FnOnce(&[f32]),
    ) -> Result<(), EngineError> {
        let slice = self.gpu.readback.slice(..len as u64 * 4);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.gpu
            .device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(submission));
        receiver
            .recv()
            .map_err(|_| gpu_err("readback callback dropped"))?
            .map_err(|error| gpu_err(format!("readback failed: {error}")))?;
        consume(bytemuck::cast_slice(&slice.get_mapped_range()));
        self.gpu.readback.unmap();
        Ok(())
    }

    /// Attention inputs of `layer`; finishes the layer before it.
    pub(crate) fn project(
        &mut self,
        layer: usize,
        out: &mut Projections,
    ) -> Result<(), EngineError> {
        let plan = self.plan();
        let start = plan.regions.projections[0];
        let submission = self.submit(
            &[&plan.layers[layer].project],
            None,
            &[(start..plan.regions.attention, &self.gpu.readback)],
        );
        let len = plan.regions.attention - start;
        self.read(submission, len, |mut values| {
            for part in [
                &mut out.q,
                &mut out.k,
                &mut out.v,
                &mut out.idx_q,
                &mut out.idx_k,
            ] {
                let (head, tail) = values.split_at(part.len());
                part.copy_from_slice(head);
                values = tail;
            }
        })
    }

    /// Add the attention output of a dense layer and run its feed-forward block.
    pub(crate) fn dense_feed_forward(&mut self, layer: usize, attention: &[f32]) {
        let plan = self.plan();
        self.upload(plan.regions.attention, attention);
        self.submit(&[&plan.layers[layer].feed_forward], None, &[]);
    }

    /// A whole dense layer, with the attention on the GPU.
    pub(crate) fn dense_layer(&mut self, layer: usize, cache: &GpuCache) {
        let plan = self.plan();
        let at = &plan.layers[layer];
        let lists = [&*at.project, &at.rotate, &plan.attend, &at.feed_forward];
        self.submit(&lists, Some(cache.bindings(layer)), &[]);
    }

    /// Like [`Self::feed_forward`], but starting with the attention.
    pub(crate) fn sparse_layer(
        &mut self,
        layer: usize,
        cache: &GpuCache,
        predict: bool,
        out: &mut ExpertInputs,
    ) -> Result<(), EngineError> {
        let plan = self.plan();
        let at = &plan.layers[layer];
        let lists = [&*at.project, &at.rotate, &plan.attend, &at.feed_forward];
        self.expert_inputs(layer, &lists, Some(cache.bindings(layer)), predict, out)
    }

    /// Add the attention output of a sparse layer and run its shared expert.
    /// Returns the inputs of the routed experts, whose output must be handed to
    /// [`Self::add_routed`]. With `predict`, also scores the next layer's experts.
    pub(crate) fn feed_forward(
        &mut self,
        layer: usize,
        attention: &[f32],
        predict: bool,
        out: &mut ExpertInputs,
    ) -> Result<(), EngineError> {
        let plan = self.plan();
        self.upload(plan.regions.attention, attention);
        let lists = [&*plan.layers[layer].feed_forward];
        self.expert_inputs(layer, &lists, None, predict, out)
    }

    /// Submit `lists`, which end with the inputs of the routed experts of `layer`.
    fn expert_inputs(
        &self,
        layer: usize,
        lists: &[&[Dispatch]],
        cache: Option<&wgpu::BindGroup>,
        predict: bool,
        out: &mut ExpertInputs,
    ) -> Result<(), EngineError> {
        let plan = self.plan();
        let at = plan.regions;
        let predict: &[Dispatch] = if predict {
            &plan.layers[layer].predict
        } else {
            &[]
        };
        let end = if predict.is_empty() {
            at.predicted
        } else {
            at.gate
        };
        let mut copies = vec![(at.ffn_input..end, &self.gpu.readback)];
        if let Some(stream) = self.stream() {
            copies.push((at.ffn_input..at.router, stream.inputs()));
        }
        let lists: Vec<&[Dispatch]> = lists.iter().copied().chain([predict]).collect();
        let submission = self.submit(&lists, cache, &copies);
        self.read(submission, end - at.ffn_input, |values| {
            let (x, scores) = values.split_at(at.router - at.ffn_input);
            let (router, predicted) = scores.split_at(at.predicted - at.router);
            out.x.clear();
            out.x.extend_from_slice(x);
            out.router.clear();
            out.router.extend_from_slice(router);
            out.predicted.clear();
            out.predicted.extend_from_slice(predicted);
        })
    }

    /// Run the routed experts of the last sparse layer on the CPU and the GPU.
    /// Returns how many different ones there were, or `None` if that is not
    /// possible and [`Self::add_routed`] needs their sum.
    pub(crate) fn run_routed(
        &mut self,
        host: &HostExperts,
        layer: usize,
        x: &[f32],
        routes: &[RoutedExpert],
    ) -> Result<Option<usize>, EngineError> {
        let Some(OnDemand::Ready(stream)) = self.stream.as_deref_mut() else {
            return Ok(None);
        };
        let experts = stream.evaluate(host, layer, x, routes)?;
        let gpu = self.gpu;
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let to = self.plan.as_ref().map_or(0, |plan| plan.regions.routed) as u64 * 4;
        let bytes = std::mem::size_of_val(x) as u64;
        encoder.copy_buffer_to_buffer(stream.sums(), 0, &gpu.scratch, to, bytes);
        gpu.queue.submit(Some(encoder.finish()));
        Ok(Some(experts))
    }

    /// Weighted sum of the routed experts of the last sparse layer.
    pub(crate) fn add_routed(&mut self, routed: &[f32]) {
        self.upload(self.plan().regions.routed, routed);
    }

    /// Logits of the last token, after all layers.
    pub(crate) fn logits(&mut self, out: &mut Vec<f32>) -> Result<(), EngineError> {
        let plan = self.plan();
        let (start, len) = (plan.regions.logits, self.gpu.cfg.n_vocab);
        let copies = [(start..start + len, &self.gpu.readback)];
        let submission = self.submit(&[&plan.head], None, &copies);
        self.read(submission, len, |values| {
            out.clear();
            out.extend_from_slice(values);
        })
    }

    /// End the pass and report errors of its commands.
    pub(crate) fn finish(mut self) -> Result<(), EngineError> {
        if let Some(OnDemand::Ready(stream)) = self.stream.as_deref_mut() {
            stream.shrink();
        }
        self.scope.finish()
    }
}
