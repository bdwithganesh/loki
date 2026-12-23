//! Long prompts, layer by layer.
//!
//! The GPU takes its part of a layer in batches of tokens, whose attention, choice
//! of compressed rows and mixing run side by side. The experts of the layer then
//! serve the whole chunk at once, so that their weights are read from disk and
//! memory and decoded once for all tokens that need them.

use std::cell::RefCell;

use rayon::prelude::*;

use super::*;
use crate::gpu_gemm::{self, DenseParams, Division};
use crate::gpu_stream::ExpertStream;
use crate::host_experts::MAX_PROMPT_CHUNK;

/// Shorter prompts run token by token.
pub(super) const MIN_TOKENS: usize = 4;
/// Tokens per batch on the GPU.
const BATCH_TOKENS: usize = 128;
/// Tokens per chunk worth a try when there is no memory for more.
const FEWEST_TOKENS: usize = 128;
/// Room for the scores of compressed rows. Tokens that need more take turns.
const SCORE_WORDS: usize = 8 << 20;
/// Dispatches per submission.
const MAX_DISPATCHES: usize = 512;
/// Distance of their parameters. No GPU wants a larger alignment.
const PARAMS_STRIDE: usize = 256;
/// Vec4s of the mixing weights of a block.
const MIX_VEC4S: usize = 6;
/// Query heads per workgroup of the attention.
const HEAD_GROUP: usize = 16;

const SHADER: &str = include_str!("../../shaders/ds41_prompt.wgsl");
const KERNELS: [&str; 15] = [
    "expand",
    "mixes",
    "pre_norm",
    "post",
    "engram_gate",
    "norm",
    "rope",
    "quantize",
    "ring",
    "append",
    "pool",
    "activate",
    "score",
    "block_best",
    "select_top",
];
const ATTEND: &str = "attend";

const DENSE_BINDINGS: &str = "
@group(0) @binding(1) var<storage, read_write> B0: array<u32>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> TABLES: array<u32>;
";

/// Parameters of the kernels; see the shader.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Params {
    first: u32,
    position: u32,
    x: u32,
    y: u32,
    len: u32,
    heads: u32,
    weights: u32,
    mode: u32,
    ratio: u32,
    turns: u32,
    token: u32,
    scores: u32,
    width: u32,
    list: u32,
    keep: u32,
    blocks: u32,
    scale: f32,
    eps: f32,
    iterations: u32,
    base: u32,
}

/// Where the tokens keep a vector: the first one, and the distance to the next,
/// in vec4s.
#[derive(Clone, Copy, Debug, Default)]
struct Field {
    at: u32,
    step: u32,
}

impl Field {
    /// The same vector `rows` tokens later.
    fn after(self, rows: usize) -> Self {
        Self {
            at: self.at + self.step * rows as u32,
            ..self
        }
    }
}

/// Hands out consecutive places.
#[derive(Default)]
struct Places(usize);

impl Places {
    fn field(&mut self, floats: usize, rows: usize) -> Field {
        let step = floats.div_ceil(4);
        let at = self.0;
        self.0 += step * rows;
        Field {
            at: at as u32,
            step: step as u32,
        }
    }

    fn bytes(&self) -> u64 {
        self.0 as u64 * 16
    }
}

/// What a batch needs within a layer.
struct Arena {
    /// Inputs of the attention.
    x: Field,
    qr: Field,
    q: Field,
    /// Keys, which are the values too: those of the positions before the batch
    /// that it still sees, then its own.
    near: Field,
    attended: Field,
    grouped: Field,
    out: Field,
    gate: Field,
    up: Field,
    /// Compressed rows, and what they are made of: like `near`, with the rows
    /// before the batch that belong to an unfinished group.
    latent: Field,
    pool: [Field; 2],
    idx_q: Field,
    idx_weights: Field,
    idx_k: Field,
    engram: Field,
    engram_kv: Field,
    mixes: Field,
    router: Field,
    /// Of a single token.
    logits: Field,
    bytes: u64,
}

fn largest_ratio(cfg: &DeepSeekV41Config) -> usize {
    cfg.compress_ratios
        .iter()
        .copied()
        .max()
        .unwrap_or(0)
        .max(1) as usize
}

fn engram_width(cfg: &DeepSeekV41Config) -> usize {
    cfg.engram_hash_cols() * cfg.engram_head_dim
}

impl Arena {
    fn new(cfg: &DeepSeekV41Config) -> Self {
        let mut places = Places::default();
        let tokens = BATCH_TOKENS;
        let engram = usize::from(!cfg.engram_layers.is_empty()) * tokens;
        let ratio = largest_ratio(cfg);
        Self {
            x: places.field(cfg.n_embd, tokens),
            qr: places.field(cfg.q_lora_rank, tokens),
            q: places.field(cfg.q_dim(), tokens),
            near: places.field(cfg.head_dim, cfg.window - 1 + tokens),
            attended: places.field(cfg.q_dim(), tokens),
            grouped: places.field(cfg.o_groups * cfg.o_lora_rank, tokens),
            out: places.field(cfg.n_embd, tokens),
            gate: places.field(cfg.moe_inter, tokens),
            up: places.field(cfg.moe_inter, tokens),
            latent: places.field(cfg.head_dim, tokens),
            pool: [(); 2].map(|()| places.field(cfg.head_dim, ratio - 1 + tokens)),
            idx_q: places.field(cfg.index_heads * cfg.index_head_dim, tokens),
            idx_weights: places.field(cfg.index_heads, tokens),
            idx_k: places.field(cfg.index_head_dim, tokens),
            engram: places.field(engram_width(cfg), engram),
            engram_kv: places.field((cfg.hc_mult + 1) * cfg.n_embd, engram),
            mixes: places.field(cfg.hc_mix_count(), tokens),
            router: places.field(cfg.n_expert, tokens),
            logits: places.field(cfg.n_vocab, 1),
            bytes: places.bytes(),
        }
    }
}

/// What the tokens of a chunk keep from layer to layer.
struct Kept {
    stack: Field,
    /// Mixing weights of the attention and of the experts.
    mix: [Field; 2],
    shared: Field,
    /// Sines and cosines of all positions, for layers without and with
    /// compression.
    turns: [Field; 2],
    bytes: u64,
}

impl Kept {
    fn new(cfg: &DeepSeekV41Config, tokens: usize) -> Self {
        let mut places = Places::default();
        let positions = tokens + largest_ratio(cfg);
        Self {
            stack: places.field(cfg.hc_mult * cfg.n_embd, tokens),
            mix: [(); 2].map(|()| places.field(MIX_VEC4S * 4, tokens)),
            shared: places.field(cfg.n_embd, tokens),
            turns: [(); 2].map(|()| places.field(cfg.rope_dim, positions)),
            bytes: places.bytes(),
        }
    }
}

/// Index of the mixing weights in [`Kept::mix`].
const ATTENTION: usize = 0;
const EXPERTS: usize = 1;

/// Word offsets in the buffer of the lists.
struct Lists {
    /// Per token, the compressed rows that it attends to.
    rows: usize,
    /// Per token, the blocks that later layers choose from.
    blocks: usize,
    scores: usize,
    words: usize,
}

impl Lists {
    fn new(cfg: &DeepSeekV41Config, tokens: usize) -> Self {
        let blocks = tokens * cfg.index_topk;
        let scores = blocks + tokens * cfg.candidate_topk_blocks;
        Self {
            rows: 0,
            blocks,
            scores,
            words: scores + SCORE_WORDS,
        }
    }
}

/// Buffers and kernels for the prompt tokens of one pass over all layers.
pub(super) struct LongChunk {
    tokens: usize,
    at: Arena,
    kept_at: Kept,
    lists_at: Lists,
    arena: wgpu::Buffer,
    kept: wgpu::Buffer,
    lists: wgpu::Buffer,
    params: wgpu::Buffer,
    tables: wgpu::Buffer,
    /// Router logits and expert inputs.
    readback: wgpu::Buffer,
    stream: ExpertStream,
    layout: wgpu::BindGroupLayout,
    kernels: HashMap<&'static str, wgpu::ComputePipeline>,
    dense: HashMap<(DenseKind, Division), wgpu::ComputePipeline>,
}

/// Video memory that long prompts will ask for, with experts of `expert_bytes`.
pub(super) fn vram_bytes(cfg: &DeepSeekV41Config, expert_bytes: u64) -> u64 {
    let tokens = MAX_PROMPT_CHUNK;
    Arena::new(cfg).bytes
        + Kept::new(cfg, tokens).bytes
        + Lists::new(cfg, tokens).words as u64 * 4
        + ExpertStream::vram_bytes(cfg.n_embd, cfg.moe_inter, expert_bytes, tokens)
}

/// Made for the first long prompt.
#[derive(Default)]
pub(super) enum LongState {
    #[default]
    Unused,
    Ready(Box<LongChunk>),
    /// There is no memory for it.
    Failed,
}

impl DenseKind {
    fn ty(self) -> GgmlType {
        match self {
            Self::F32 => GgmlType::F32,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q5K => GgmlType::Q5_K,
        }
    }

    /// The kernel for matrices of `rows` rows.
    fn division(self, rows: usize, cols: usize) -> Option<Division> {
        let bytes = self.row_bytes(cols).ok()?;
        Division::of(self.ty(), rows, cols, bytes)
    }
}

/// Whether the kernels handle the shapes of the model.
pub(super) fn supported(shared: &DeepSeekV41GpuShared) -> bool {
    let cfg = &shared.cfg;
    let sizes = [
        cfg.n_embd,
        cfg.head_dim,
        cfg.rope_dim,
        cfg.q_lora_rank,
        cfg.o_lora_rank,
        cfg.moe_inter,
        cfg.index_head_dim,
        cfg.hc_mix_count(),
    ];
    let ratio = |layer: Option<usize>| layer.map(|layer| cfg.compress_ratios[layer]);
    let owner = |layer: usize| ratio(cfg.index_key_owner(layer));
    // The kernels derive from one ratio how many rows a token sees.
    let ratios_agree = (0..cfg.n_layer)
        .filter(|&layer| cfg.compress_ratios[layer] > 0)
        .all(|layer| {
            let from = cfg.index_source_layers.iter().rev().find(|&&l| l <= layer);
            from.is_some_and(|&from| {
                let candidates = cfg.candidate_source_layer;
                ratio(cfg.kv_source_for(layer)) == owner(from)
                    && owner(from).is_some_and(|ratio| ratio > 0)
                    && (from <= candidates || owner(from) == owner(candidates))
            })
        });
    let limits = shared.device.limits();
    sizes.iter().all(|size| size % 4 == 0)
        && cfg.window > 0
        && cfg.index_topk > 0
        && cfg.candidate_block_size > 0
        && cfg.candidate_topk_blocks * cfg.candidate_block_size >= cfg.index_topk
        && ratios_agree
        && shared
            .dense
            .iter()
            .all(|w| w.kind.division(w.rows, w.cols).is_some())
        && shared.layers.iter().all(|lw| {
            let o_a = &shared.dense[lw.o_a as usize];
            o_a.kind.division(cfg.o_lora_rank, o_a.cols).is_some()
        })
        && limits.max_compute_workgroup_storage_size >= gpu_gemm::WORKGROUP_BYTES
        && limits.max_compute_invocations_per_workgroup >= 256
}

impl LongChunk {
    /// For as many tokens as there is memory for.
    fn largest(shared: &DeepSeekV41GpuShared, host: &HostExperts) -> LongState {
        let mut tokens = host.prompt_chunk_tokens();
        while tokens >= FEWEST_TOKENS {
            match Self::new(shared, host, tokens) {
                Ok(long) => return LongState::Ready(Box::new(long)),
                Err(_) => tokens /= 4,
            }
        }
        LongState::Failed
    }

    fn new(
        shared: &DeepSeekV41GpuShared,
        host: &HostExperts,
        tokens: usize,
    ) -> Result<Self, EngineError> {
        let cfg = &shared.cfg;
        let device = &shared.device;
        let at = Arena::new(cfg);
        let kept_at = Kept::new(cfg, tokens);
        let lists_at = Lists::new(cfg, tokens);
        let stream = ExpertStream::new(device, &shared.queue, host, tokens)?;
        let resize = Resize::begin(device, &shared.queue);
        let vram = |label: &str, bytes| resize.allocate(label, bytes, Placement::Vram);
        let arena = vram("loki-ds41-prompt-batch", at.bytes)?;
        let kept = vram("loki-ds41-prompt-kept", kept_at.bytes)?;
        let lists = vram("loki-ds41-prompt-lists", lists_at.words as u64 * 4)?;
        drop(resize);

        let entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match binding {
                    0 => wgpu::BufferBindingType::Uniform,
                    _ => wgpu::BufferBindingType::Storage { read_only: false },
                },
                has_dynamic_offset: binding == 0,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-ds41-prompt"),
            entries: &[0, 1, 2, 3, 4, 5, 6, 7].map(entry),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-ds41-prompt"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let source = source(cfg, &kept_at);
        let mut kernels = HashMap::new();
        for entry in KERNELS.into_iter().chain([ATTEND]) {
            let kernel = make_pipe(device, &pipeline_layout, entry, &source, entry);
            kernels.insert(entry, kernel);
        }
        let mut dense = HashMap::new();
        let grouped = shared.layers.iter().map(|lw| {
            let o_a = &shared.dense[lw.o_a as usize];
            (o_a.kind, cfg.o_lora_rank, o_a.cols)
        });
        let whole = shared.dense.iter().map(|w| (w.kind, w.rows, w.cols));
        for (kind, rows, cols) in whole.chain(grouped) {
            if let (Some(division), Some(name)) =
                (kind.division(rows, cols), gpu_gemm::kind(kind.ty()))
            {
                dense.entry((kind, division)).or_insert_with(|| {
                    let source = division.source(name, DENSE_BINDINGS);
                    make_pipe(device, &pipeline_layout, "dense", &source, "dense")
                });
            }
        }
        let read = (at.router.step as usize * 4 + cfg.n_embd) * tokens;
        Ok(Self {
            tokens,
            at,
            kept_at,
            lists_at,
            arena,
            kept,
            lists,
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-ds41-prompt-params"),
                size: (MAX_DISPATCHES * PARAMS_STRIDE) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            tables: storage_init(
                device,
                "loki-ds41-prompt-tables",
                bytemuck::cast_slice(&gpu_gemm::table_words()),
            ),
            readback: readback_buffer(device, "loki-ds41-prompt-readback", read.max(cfg.n_vocab)),
            stream,
            layout,
            kernels,
            dense,
        })
    }
}

/// The shader with the constants of the model.
fn source(cfg: &DeepSeekV41Config, kept: &Kept) -> String {
    let constants = [
        ("H4", cfg.n_embd / 4),
        ("HC", cfg.hc_mult),
        ("HEADS", cfg.n_head),
        ("HD4", cfg.head_dim / 4),
        ("R4", cfg.rope_dim / 4),
        ("IH", cfg.index_heads),
        ("ID4", cfg.index_head_dim / 4),
        ("WINDOW", cfg.window),
        ("BLOCK", cfg.candidate_block_size),
        ("BLOCKS", cfg.candidate_topk_blocks),
        ("STACK", kept.stack.at as usize),
        ("SHARED", kept.shared.at as usize),
        ("TURNS", kept.turns[0].at as usize),
    ];
    let constants = constants
        .iter()
        .map(|(name, value)| format!("const {name}: u32 = {value}u;\n"));
    constants.collect::<String>() + SHADER
}

/// How a chunk ended.
enum Outcome {
    /// With the logits, if they were wanted.
    Done(Option<Vec<f32>>),
    /// The state has to go back to this position.
    Cancelled(usize),
}

/// Tokens of a chunk that the GPU takes at once.
#[derive(Clone, Copy)]
struct Part {
    at: usize,
    len: usize,
}

/// Rows that grow with the context, of one layer.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Cache {
    None,
    Compressed(usize),
    IndexKeys(usize),
}

/// Buffers for the vectors of the tokens.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Place {
    Arena,
    Kept,
    /// Inputs of the experts.
    Inputs,
}

#[derive(PartialEq, Eq, Hash)]
enum Bindings {
    /// With the sums of the experts instead of their inputs.
    Kernel(Cache, bool),
    Dense(u32, Place, Place),
}

/// What all batches of a chunk have in common.
struct Chunk<'a> {
    shared: &'a DeepSeekV41GpuShared,
    long: &'a LongChunk,
    state: &'a wgpu::Buffer,
    caches: &'a RowCaches,
    /// Position of its first token.
    start: usize,
    bindings: RefCell<HashMap<Bindings, Arc<wgpu::BindGroup>>>,
}

impl Chunk<'_> {
    fn bindings(&self, key: Bindings) -> Arc<wgpu::BindGroup> {
        if let Some(found) = self.bindings.borrow().get(&key) {
            return Arc::clone(found);
        }
        let (shared, long) = (self.shared, self.long);
        let dummy = &shared.dummy;
        let place = |place: Place| match place {
            Place::Arena => &long.arena,
            Place::Kept => &long.kept,
            Place::Inputs => long.stream.inputs(),
        };
        let buffers = match key {
            Bindings::Kernel(cache, sums) => {
                let cache = match cache {
                    Cache::None => None,
                    Cache::Compressed(layer) => self.caches.compress[layer].as_ref(),
                    Cache::IndexKeys(layer) => self.caches.index[layer].as_ref(),
                };
                let experts = if sums {
                    long.stream.sums()
                } else {
                    long.stream.inputs()
                };
                [
                    &long.kept,
                    &long.arena,
                    self.state,
                    &shared.aux,
                    cache.unwrap_or(dummy),
                    experts,
                    &long.lists,
                ]
            }
            Bindings::Dense(id, x, y) => [
                &shared.dense[id as usize].buffer,
                place(x),
                place(y),
                &long.tables,
                dummy,
                dummy,
                dummy,
            ],
        };
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &long.params,
                offset: 0,
                size: NonZeroU64::new(PARAMS_STRIDE as u64),
            }),
        }];
        entries.extend(
            (1..)
                .zip(buffers)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }),
        );
        let made = Arc::new(shared.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-ds41-prompt"),
            layout: &long.layout,
            entries: &entries,
        }));
        self.bindings.borrow_mut().insert(key, Arc::clone(&made));
        made
    }
}

struct Record<'a> {
    pipeline: &'a wgpu::ComputePipeline,
    bindings: Arc<wgpu::BindGroup>,
    grid: (u32, u32, u32),
}

struct Copy<'a> {
    from: (&'a wgpu::Buffer, u64),
    to: (&'a wgpu::Buffer, u64),
    bytes: u64,
}

/// Work on a batch of tokens, recorded until it is submitted.
struct Batch<'a> {
    chunk: &'a Chunk<'a>,
    part: Part,
    records: Vec<Record<'a>>,
    params: Vec<u8>,
    /// To do after the dispatches.
    copies: Vec<Copy<'a>>,
}

fn missing(what: &str) -> EngineError {
    gpu_err(format!("missing {what}"))
}

impl<'a> Batch<'a> {
    fn new(chunk: &'a Chunk<'a>, part: Part) -> Self {
        Self {
            chunk,
            part,
            records: Vec::new(),
            params: Vec::new(),
            copies: Vec::new(),
        }
    }

    /// Position of the first token.
    fn position(&self) -> usize {
        self.chunk.start + self.part.at
    }

    fn record(
        &mut self,
        pipeline: &'a wgpu::ComputePipeline,
        bindings: Bindings,
        params: &[u8],
        grid: (u32, u32, u32),
    ) {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return;
        }
        if self.records.len() == MAX_DISPATCHES {
            self.flush();
        }
        self.params.extend_from_slice(params);
        self.params
            .resize((self.records.len() + 1) * PARAMS_STRIDE, 0);
        self.records.push(Record {
            pipeline,
            bindings: self.chunk.bindings(bindings),
            grid,
        });
    }

    /// Run a kernel of the shader with the results or inputs of the experts.
    fn run_with(
        &mut self,
        entry: &'static str,
        cache: Cache,
        sums: bool,
        params: Params,
        grid: (usize, usize),
    ) {
        let params = Params {
            first: self.part.at as u32,
            ..params
        };
        let kernel = &self.chunk.long.kernels[entry];
        let bindings = Bindings::Kernel(cache, sums);
        let grid = (grid.0 as u32, grid.1 as u32, 1);
        self.record(kernel, bindings, bytemuck::bytes_of(&params), grid);
    }

    fn run(&mut self, entry: &'static str, params: Params, rows: usize) {
        self.run_with(entry, Cache::None, false, params, (rows, 1));
    }

    /// Multiply matrix `id` with `count` vectors.
    fn dense(&mut self, id: u32, x: (Place, Field), y: (Place, Field), count: usize) {
        let rows = self.chunk.shared.dense[id as usize].rows;
        self.dense_heads(id, x, y, count, rows, 1);
    }

    /// Multiply the matrices of `rows` rows each that `id` consists of with
    /// consecutive parts of the vectors.
    fn dense_heads(
        &mut self,
        id: u32,
        (from, x): (Place, Field),
        (to, y): (Place, Field),
        count: usize,
        rows: usize,
        heads: usize,
    ) {
        let weight = &self.chunk.shared.dense[id as usize];
        let division = weight.kind.division(rows, weight.cols);
        let division = division.expect("checked by `supported`");
        let row_words = weight.kind.row_words(weight.cols).unwrap_or(0);
        let params = DenseParams {
            rows: rows as u32,
            cols: weight.cols as u32,
            weights: 0,
            x: x.at * 4,
            y: y.at * 4,
            x_step: x.step * 4,
            y_step: y.step * 4,
            tokens: count as u32,
            head_words: rows as u32 * row_words,
            padding: [0; 3],
        };
        self.record(
            &self.chunk.long.dense[&(weight.kind, division)],
            Bindings::Dense(id, from, to),
            bytemuck::bytes_of(&params),
            division.grid(count, rows, heads),
        );
    }

    /// Submit what is recorded.
    fn flush(&mut self) {
        let shared = self.chunk.shared;
        let label = Some("loki-ds41-prompt");
        shared
            .queue
            .write_buffer(&self.chunk.long.params, 0, &self.params);
        let mut encoder = shared
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label,
                timestamp_writes: None,
            });
            for (index, record) in self.records.iter().enumerate() {
                pass.set_pipeline(record.pipeline);
                let offset = (index * PARAMS_STRIDE) as u32;
                pass.set_bind_group(0, &record.bindings, &[offset]);
                pass.dispatch_workgroups(record.grid.0, record.grid.1, record.grid.2);
            }
        }
        for copy in &self.copies {
            let ((from, at), (to, to_at)) = (copy.from, copy.to);
            encoder.copy_buffer_to_buffer(from, at, to, to_at, copy.bytes);
        }
        shared.queue.submit(Some(encoder.finish()));
        self.records.clear();
        self.params.clear();
        self.copies.clear();
    }

    fn cfg(&self) -> &'a DeepSeekV41Config {
        &self.chunk.shared.cfg
    }

    /// The residual streams, or with `one` of [`Kept`] another field.
    fn kept(&self, field: Field) -> (Place, Field) {
        (Place::Kept, field.after(self.part.at))
    }

    /// Mixing weights `which` from their projection `id`.
    fn mixes(&mut self, which: usize, id: u32, base: u32, scale: u32) {
        let (cfg, long) = (self.cfg(), self.chunk.long);
        let stack = self.kept(long.kept_at.stack);
        self.dense(id, stack, (Place::Arena, long.at.mixes), self.part.len);
        let params = Params {
            x: long.at.mixes.at,
            y: long.kept_at.mix[which].at,
            len: long.at.mixes.step,
            weights: scale,
            base,
            iterations: cfg.hc_iters as u32,
            scale: cfg.hc_eps,
            eps: cfg.rms_eps,
            ..Params::default()
        };
        self.run("mixes", params, self.part.len);
    }

    /// Mix the streams with the weights `which` and normalize the sum, for the
    /// experts or else to `y`.
    fn pre_norm(&mut self, which: usize, weights: u32, y: Option<Field>) {
        let params = Params {
            x: self.chunk.long.kept_at.mix[which].at,
            y: y.map_or(0, |field| field.at),
            mode: u32::from(y.is_none()),
            weights,
            eps: self.cfg().rms_eps,
            ..Params::default()
        };
        self.run("pre_norm", params, self.part.len);
    }

    fn norm(&mut self, x: Field, weights: u32, rows: usize) {
        let params = Params {
            x: x.at,
            len: x.step,
            weights,
            eps: self.cfg().rms_eps,
            ..Params::default()
        };
        self.run("norm", params, rows);
    }

    /// Rotate rows of `heads` heads. The first one belongs to `position`, the
    /// others follow at a distance of `ratio`.
    #[allow(clippy::too_many_arguments)]
    fn rope(
        &mut self,
        layer: usize,
        x: Field,
        heads: usize,
        position: usize,
        ratio: usize,
        rows: usize,
        back: bool,
    ) {
        let (cfg, kept) = (self.cfg(), &self.chunk.long.kept_at);
        let compressed = usize::from(cfg.compress_ratios[layer] > 0);
        let table = (kept.turns[compressed].at - kept.turns[0].at) / kept.turns[0].step;
        let turn = position + largest_ratio(cfg) - self.chunk.start;
        let params = Params {
            x: x.at,
            len: x.step / heads as u32,
            heads: heads as u32,
            turns: table + turn as u32,
            ratio: ratio as u32,
            mode: u32::from(back),
            ..Params::default()
        };
        self.run("rope", params, rows);
    }

    fn quantize(&mut self, x: Field, mode: u32, rows: usize) {
        let params = Params {
            x: x.at,
            len: x.step,
            mode,
            ..Params::default()
        };
        self.run("quantize", params, rows);
    }

    /// Continue `rows`, whose first `before` rows belong to the positions before
    /// the batch, with the ring of `keep` rows at `ring`, and update the ring.
    fn ring(&mut self, rows: Field, before: usize, ring: u32, keep: usize) {
        let position = self.position() as u32;
        let params = Params {
            x: rows.at,
            len: rows.step,
            list: ring / 4,
            keep: keep as u32,
            position: position.wrapping_sub(before as u32),
            ..Params::default()
        };
        self.run("ring", params, before);
        let new = self.part.len.min(keep);
        let skipped = self.part.len - new;
        let params = Params {
            x: rows.after(before + skipped).at,
            position: position + skipped as u32,
            mode: 1,
            ..params
        };
        self.run("ring", params, new);
    }

    fn append(&mut self, cache: Cache, x: Field, first: usize, rows: usize) {
        let params = Params {
            x: x.at,
            len: x.step,
            position: first as u32,
            ..Params::default()
        };
        self.run_with("append", cache, false, params, (rows, 1));
    }

    fn layer(&mut self, layer: usize) -> Result<(), EngineError> {
        let (cfg, shared, at) = (self.cfg(), self.chunk.shared, &self.chunk.long.at);
        let kept = &self.chunk.long.kept_at;
        let lw = &shared.layers[layer];
        let count = self.part.len;
        let position = self.position();
        let arena = |field: Field| (Place::Arena, field);

        if let (Some(kv), Some(gate), true) = (lw.engram_kv, lw.engram_gate, self.with_engram()) {
            self.dense(kv, arena(at.engram), arena(at.engram_kv), count);
            let params = Params {
                x: at.engram_kv.at,
                weights: gate,
                eps: cfg.rms_eps,
                scale: 1.0 / (cfg.n_embd as f32).sqrt(),
                ..Params::default()
            };
            let grid = (cfg.hc_mult, count);
            self.run_with("engram_gate", Cache::None, false, params, grid);
        }

        self.mixes(ATTENTION, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale);
        // The streams go in as the experts before weighted them.
        self.pre_norm(EXPERTS, lw.attn_norm, Some(at.x));
        self.dense(lw.q_a, arena(at.x), arena(at.qr), count);
        self.norm(at.qr, lw.q_a_norm, count);
        self.dense(lw.q_b, arena(at.qr), arena(at.q), count);
        self.rope(layer, at.q, cfg.n_head, position, 1, count, false);
        let before = cfg.window - 1;
        let own = at.near.after(before);
        self.dense(lw.kv, arena(at.x), arena(own), count);
        self.norm(own, lw.kv_norm, count);
        self.rope(layer, own, 1, position, 1, count, false);
        self.quantize(own, 0, count);
        let window = (layer * cfg.window * cfg.head_dim) as u32;
        let window = shared.state_layout.window_base + window;
        self.ring(at.near, before, window, cfg.window);

        let ratio = cfg.compress_ratios[layer] as usize;
        let source = cfg.kv_source_for(layer).filter(|_| ratio > 0);
        if source == Some(layer) {
            self.compress(layer, ratio)?;
        }
        if ratio > 0 && cfg.is_index_source(layer) {
            self.choose(layer)?;
        }
        if source == Some(layer) {
            let (first, groups) = self.groups(ratio);
            self.rope(layer, at.latent, 1, first * ratio, ratio, groups, false);
            self.quantize(at.latent, 2, groups);
            self.append(Cache::Compressed(layer), at.latent, first, groups);
        }

        let params = Params {
            x: at.q.at,
            y: at.attended.at,
            position: position as u32,
            weights: at.near.at,
            base: lw.sinks,
            list: self.chunk.long.lists_at.rows as u32,
            keep: source.map_or(0, |_| cfg.index_topk as u32),
            ratio: source.map_or(1, |source| cfg.compress_ratios[source]),
            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            ..Params::default()
        };
        let cache = source.map_or(Cache::None, Cache::Compressed);
        let grid = (cfg.n_head.div_ceil(HEAD_GROUP), count);
        self.run_with(ATTEND, cache, false, params, grid);
        self.rope(layer, at.attended, cfg.n_head, position, 1, count, true);
        self.quantize(at.attended, 0, count);
        let (x, y) = (arena(at.attended), arena(at.grouped));
        self.dense_heads(lw.o_a, x, y, count, cfg.o_lora_rank, cfg.o_groups);
        self.dense(lw.o_b, arena(at.grouped), arena(at.out), count);
        let params = Params {
            x: at.out.at,
            y: kept.mix[ATTENTION].at,
            ..Params::default()
        };
        self.run("post", params, count);

        self.mixes(EXPERTS, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale);
        self.pre_norm(ATTENTION, lw.ffn_norm, None);
        let inputs = Field {
            at: 0,
            step: at.x.step,
        };
        let inputs = (Place::Inputs, inputs.after(self.part.at));
        self.dense(lw.router, inputs, arena(at.router), count);
        self.dense(lw.sh_gate, inputs, arena(at.gate), count);
        self.dense(lw.sh_up, inputs, arena(at.up), count);
        let params = Params {
            x: at.gate.at,
            y: at.up.at,
            len: at.gate.step,
            scale: cfg.swiglu_clamp_shexp[layer],
            ..Params::default()
        };
        self.run("activate", params, count);
        let shared_out = self.kept(kept.shared);
        self.dense(lw.sh_down, arena(at.gate), shared_out, count);
        Ok(())
    }

    fn with_engram(&self) -> bool {
        self.chunk.long.at.engram_kv.step > 0
    }

    /// First group of `ratio` positions that ends in this batch, and how many do.
    fn groups(&self, ratio: usize) -> (usize, usize) {
        let first = self.position() / ratio;
        (first, (self.position() + self.part.len) / ratio - first)
    }

    /// Compressed rows of the groups that end in this batch, and their keys for the
    /// indexer.
    fn compress(&mut self, layer: usize, ratio: usize) -> Result<(), EngineError> {
        let (cfg, shared, at) = (self.cfg(), self.chunk.shared, &self.chunk.long.at);
        let lw = &shared.layers[layer];
        let count = self.part.len;
        let (first, groups) = self.groups(ratio);
        let arena = |field: Field| (Place::Arena, field);
        let kv = lw.comp_kv.ok_or_else(|| missing("compressor weights"))?;
        let norm = lw.comp_norm.ok_or_else(|| missing("compressor norm"))?;
        if ratio == 1 {
            self.dense(kv, arena(at.x), arena(at.latent), count);
        } else {
            let gate = lw.comp_gate.ok_or_else(|| missing("compressor gate"))?;
            let state = &shared.state_layout;
            let rings = [state.partial_kv[layer], state.partial_score[layer]];
            let before = ratio - 1;
            for ((id, rows), ring) in [kv, gate].into_iter().zip(at.pool).zip(rings) {
                let ring = ring.ok_or_else(|| missing("compressor state"))?;
                self.dense(id, arena(at.x), arena(rows.after(before)), count);
                self.ring(rows, before, ring, ratio);
            }
            let params = Params {
                x: at.pool[0].at,
                scores: at.pool[1].at,
                y: at.latent.at,
                len: at.latent.step,
                // The rows begin `before` positions before the batch.
                list: (first * ratio + before - self.position()) as u32,
                ratio: ratio as u32,
                ..Params::default()
            };
            self.run("pool", params, groups);
        }
        self.norm(at.latent, norm, groups);
        if cfg.owns_index_key(layer) {
            let key = lw.idx_k.ok_or_else(|| missing("indexer key weights"))?;
            let norm = lw.idx_knorm.ok_or_else(|| missing("indexer key norm"))?;
            self.dense(key, arena(at.latent), arena(at.idx_k), groups);
            self.norm(at.idx_k, norm, groups);
            self.rope(layer, at.idx_k, 1, first * ratio, ratio, groups, false);
            self.quantize(at.idx_k, 1, groups);
            self.append(Cache::IndexKeys(layer), at.idx_k, first, groups);
        }
        Ok(())
    }

    /// Choose the compressed rows that the tokens see in this layer and in those
    /// up to the next choice.
    fn choose(&mut self, layer: usize) -> Result<(), EngineError> {
        let (cfg, shared, long) = (self.cfg(), self.chunk.shared, self.chunk.long);
        let (at, lists) = (&long.at, &long.lists_at);
        let lw = &shared.layers[layer];
        let count = self.part.len;
        let owner = cfg.index_key_owner(layer);
        let owner = owner.ok_or_else(|| missing("owner of the index keys"))?;
        let ratio = cfg.compress_ratios[owner] as usize;
        let rows = (self.position() + count) / ratio;
        if rows == 0 {
            return Ok(());
        }
        let arena = |field: Field| (Place::Arena, field);
        let query = lw.idx_q_b.ok_or_else(|| missing("indexer query weights"))?;
        let project = lw.idx_proj.ok_or_else(|| missing("indexer projection"))?;
        self.dense(query, arena(at.qr), arena(at.idx_q), count);
        self.rope(
            layer,
            at.idx_q,
            cfg.index_heads,
            self.position(),
            1,
            count,
            false,
        );
        self.quantize(at.idx_q, 1, count);
        self.dense(project, arena(at.x), arena(at.idx_weights), count);

        let (block, keep) = (cfg.candidate_block_size, cfg.candidate_topk_blocks);
        let narrowed = rows > block * keep
            && cfg
                .index_source_layers
                .contains(&cfg.candidate_source_layer);
        let finds_blocks = narrowed && layer == cfg.candidate_source_layer;
        let within = narrowed && layer > cfg.candidate_source_layer;
        let width = if within { block * keep } else { rows };
        let blocks = if finds_blocks {
            rows.div_ceil(block)
        } else {
            0
        };
        let together = (SCORE_WORDS / (width + blocks)).clamp(1, count);
        if width + blocks > SCORE_WORDS {
            return Err(gpu_err(format!("no room for the scores of {rows} rows")));
        }
        for token in (0..count).step_by(together) {
            let tokens = together.min(count - token);
            let common = Params {
                position: self.position() as u32,
                ratio: ratio as u32,
                token: token as u32,
                scores: lists.scores as u32,
                width: width as u32,
                blocks: lists.blocks as u32,
                mode: u32::from(within),
                ..Params::default()
            };
            let params = Params {
                x: at.idx_q.at,
                y: at.idx_weights.at,
                scale: 1.0 / ((cfg.index_head_dim * cfg.index_heads) as f32).sqrt(),
                ..common
            };
            let grid = (width.div_ceil(64), tokens);
            self.run_with("score", Cache::IndexKeys(owner), false, params, grid);
            if finds_blocks {
                let best = lists.scores + tokens * width;
                let params = Params {
                    list: best as u32,
                    keep: blocks as u32,
                    ..common
                };
                let grid = (blocks.div_ceil(64), tokens);
                self.run_with("block_best", Cache::None, false, params, grid);
                let params = Params {
                    scores: best as u32,
                    width: blocks as u32,
                    list: lists.blocks as u32,
                    keep: keep as u32,
                    mode: 2,
                    ..common
                };
                self.run("select_top", params, tokens);
            }
            let params = Params {
                list: lists.rows as u32,
                keep: cfg.index_topk as u32,
                ..common
            };
            self.run("select_top", params, tokens);
        }
        Ok(())
    }

    /// Add what the experts of the layer before made of the tokens.
    fn finish_experts(&mut self) {
        let params = Params {
            y: self.chunk.long.kept_at.mix[EXPERTS].at,
            mode: 1,
            ..Params::default()
        };
        self.run_with("post", Cache::None, true, params, (self.part.len, 1));
    }
}

impl DeepSeekV41GpuRunner {
    /// Whether long prompts run layer by layer.
    pub(super) fn reads_chunks(&self) -> bool {
        self.shared.host.is_some() && self.shared.reads_chunks
    }

    /// Prompt tokens per pass over the layers.
    pub fn prompt_chunk(&self) -> usize {
        match &self.shared.host {
            Some(host) if self.reads_chunks() => host.prompt_chunk_tokens(),
            _ => 1,
        }
    }

    /// Keep a copy of the state at `pos` when the next prompt passes it, as
    /// [`Self::checkpoint`] does at the current position. Returns whether the
    /// runner is able to.
    pub fn checkpoint_at(&mut self, pos: usize) -> bool {
        let able = self.reads_chunks();
        self.mark = able.then_some(pos);
        able
    }

    /// Append `tokens` to the sequence. When the request is cancelled midway, the
    /// position stays behind the end and there are no logits. `None` if there is no
    /// memory for the buffers.
    pub(super) fn prefill_long(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
    ) -> Option<Result<(), EngineError>> {
        let shared = Arc::clone(&self.shared);
        let host = shared.host.as_ref()?;
        let mut long = shared
            .long_chunk
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if matches!(*long, LongState::Unused) {
            *long = LongChunk::largest(&shared, host);
        }
        let LongState::Ready(long) = &mut *long else {
            return None;
        };
        let _awake = shared.awake.as_ref().map(GpuKeepAwake::hold);
        let end = self.pos + tokens.len();
        for chunk in tokens.chunks(long.tokens) {
            let want_logits = want_logits && self.pos + chunk.len() == end;
            match self.run_chunk(&shared, host, long, chunk, want_logits) {
                Ok(Outcome::Done(None)) => {}
                Ok(Outcome::Done(Some(logits))) => self.logits = logits,
                Ok(Outcome::Cancelled(start)) => {
                    self.wind_back(start);
                    break;
                }
                Err(error) => {
                    self.reset();
                    return Some(Err(error));
                }
            }
        }
        long.stream.shrink();
        Some(Ok(()))
    }

    fn run_chunk(
        &mut self,
        shared: &DeepSeekV41GpuShared,
        host: &HostExperts,
        long: &mut LongChunk,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Outcome, EngineError> {
        let cfg = &shared.cfg;
        let start = self.pos;
        let count = tokens.len();
        host.begin_scan();
        self.host_exec.computed.clear();

        // A checkpoint within the chunk needs a batch that ends there.
        let mark = self.mark.and_then(|mark| mark.checked_sub(start));
        let mark = mark.filter(|mark| (1..count).contains(mark));
        if mark.is_some() {
            self.mark = None;
        }
        let mut parts: Vec<Part> = Vec::new();
        for (from, to) in [(0, mark.unwrap_or(0)), (mark.unwrap_or(0), count)] {
            parts.extend((from..to).step_by(BATCH_TOKENS).map(|at| Part {
                at,
                len: BATCH_TOKENS.min(to - at),
            }));
        }
        let histories = self.engram_histories(tokens);
        let mut checkpoints = std::mem::take(&mut self.checkpoints);
        checkpoints.forget_after(start);
        let copy = mark.and_then(|mark| {
            let state = [&*self.state];
            let history = histories[mark];
            checkpoints.begin(&shared.device, &shared.queue, start + mark, &state, history)
        });
        let copy = copy.and_then(|copies| copies.first());

        let embeddings = self.prompt_embeddings(tokens)?;
        let bytes = bytemuck::cast_slice(&embeddings);
        shared.queue.write_buffer(long.stream.inputs(), 0, bytes);
        drop(embeddings);
        let turns = turn_table(shared, long, start, count);
        let at = u64::from(long.kept_at.turns[0].at) * 16;
        let bytes = bytemuck::cast_slice(&turns);
        shared.queue.write_buffer(&long.kept, at, bytes);

        let caches = Arc::clone(&self.caches);
        let state = Arc::clone(&self.state);
        // Whether the sums of the experts are still to be added, and how many
        // different ones the layer before needed.
        let mut sums = false;
        let mut needed = 0;
        for layer in 0..cfg.n_layer {
            if crate::cancel::requested() {
                // The state is somewhere between the start and the end.
                checkpoints.forget_after(start);
                self.checkpoints = checkpoints;
                self.pos = start + count;
                self.tokens.extend_from_slice(tokens);
                return Ok(Outcome::Cancelled(start));
            }
            // The disk works while the GPU does.
            host.prefetch_scan(layer, needed);
            let engram = self.prompt_engram(layer, tokens, &histories)?;
            {
                let chunk = Chunk {
                    shared,
                    long,
                    state: &state,
                    caches: &caches,
                    start,
                    bindings: RefCell::default(),
                };
                for part in &parts {
                    let mut batch = Batch::new(&chunk, *part);
                    if layer == 0 {
                        let params = Params {
                            y: long.kept_at.mix[EXPERTS].at,
                            ..Params::default()
                        };
                        batch.run("expand", params, part.len);
                    }
                    if sums {
                        batch.finish_experts();
                    }
                    if let Some(rows) = &engram {
                        let width = engram_width(cfg);
                        let rows = &rows[part.at * width..][..part.len * width];
                        let at = u64::from(long.at.engram.at) * 16;
                        let bytes = bytemuck::cast_slice(rows);
                        shared.queue.write_buffer(&long.arena, at, bytes);
                    }
                    batch.layer(layer)?;
                    read_inputs(&mut batch, count);
                    if let (Some(copy), true) = (copy, mark == Some(part.at + part.len)) {
                        for (at, words) in layer_state(shared, layer) {
                            batch.copies.push(Copy {
                                from: (&state, at * 4),
                                to: (copy, at * 4),
                                bytes: words * 4,
                            });
                        }
                    }
                    batch.flush();
                }
            }
            needed = self.prompt_experts(shared, host, long, layer, count)?;
            sums = true;
        }

        let logits = if want_logits {
            let chunk = Chunk {
                shared,
                long,
                state: &state,
                caches: &caches,
                start,
                bindings: RefCell::default(),
            };
            let last = Part {
                at: count - 1,
                len: 1,
            };
            let mut batch = Batch::new(&chunk, last);
            batch.finish_experts();
            batch.pre_norm(EXPERTS, shared.aux_layout.output_norm, Some(long.at.x));
            let (x, y) = ((Place::Arena, long.at.x), (Place::Arena, long.at.logits));
            batch.dense(shared.output, x, y, 1);
            batch.copies.push(Copy {
                from: (&long.arena, u64::from(long.at.logits.at) * 16),
                to: (&long.readback, 0),
                bytes: cfg.n_vocab as u64 * 4,
            });
            batch.flush();
            Some(self.read_f32(&long.readback, cfg.n_vocab)?)
        } else {
            None
        };
        self.checkpoints = checkpoints;
        self.pos = start + count;
        self.tokens.extend_from_slice(tokens);
        self.engram_history = histories[count];
        self.shared_topk.clear();
        self.shared_candidates.clear();
        Ok(Outcome::Done(logits))
    }

    /// Inputs of the first layer.
    fn prompt_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        let hidden = self.shared.cfg.n_embd;
        let view = mat_view(&self.shared.gguf, "token_embd.weight")?;
        let (images, start) = (&self.images, self.pos);
        let mut rows = vec![0.0f32; tokens.len() * hidden];
        rows.par_chunks_exact_mut(hidden)
            .zip(tokens)
            .enumerate()
            .try_for_each(|(index, (row, &token))| {
                if let Some(image) = images.row(start + index) {
                    row.copy_from_slice(image);
                    return Ok::<_, EngineError>(());
                }
                let at = token as usize * view.row_bytes;
                let bytes = view.bytes.get(at..at + view.row_bytes);
                let bytes = bytes.ok_or(EngineError::InvalidToken(token))?;
                dequantize_row(view.ty, bytes, row)?;
                Ok(())
            })?;
        Ok(rows)
    }

    /// The Engram history before each of the tokens and after the last one.
    fn engram_histories(&self, tokens: &[u32]) -> Vec<[u32; 3]> {
        let mut history = self.engram_history;
        let mut histories = vec![history];
        for (index, &token) in tokens.iter().enumerate() {
            history = if self.images.row(self.pos + index).is_some() {
                // No n-gram reaches over an image.
                [self.pad_compressed; 3]
            } else {
                let own = self.token_map.get(token as usize).copied().unwrap_or(0);
                [own, history[0], history[1]]
            };
            histories.push(history);
        }
        histories
    }

    /// Embeddings of the n-grams that end at the tokens, if `layer` takes any.
    /// Those of image tokens are zero, which adds nothing.
    fn prompt_engram(
        &self,
        layer: usize,
        tokens: &[u32],
        histories: &[[u32; 3]],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let cfg = &self.shared.cfg;
        let Some(index) = cfg.engram_layer_index(layer) else {
            return Ok(None);
        };
        let width = engram_width(cfg);
        let mut out = vec![0.0f32; tokens.len() * width];
        let Some(table) = &self.engram else {
            return Ok(Some(out));
        };
        let base: u64 = cfg.engram_num_embeddings[..index].iter().sum();
        let (cols, max_ngram) = (cfg.engram_hash_cols(), cfg.engram_max_ngram);
        let mut rows = vec![0u64; tokens.len() * cols];
        rows.par_chunks_exact_mut(cols)
            .enumerate()
            .for_each(|(token, rows)| {
                let [before, after] = [histories[token], histories[token + 1]];
                let grams = [after[0], before[0], before[1], before[2]];
                engram_hash_rows(
                    base,
                    &grams[..max_ngram],
                    &cfg.engram_multipliers[index * max_ngram..][..max_ngram],
                    &cfg.engram_primes[index * cols..][..cols],
                    &cfg.engram_offsets[index * cols..][..cols],
                    cfg.engram_n_heads,
                    max_ngram,
                    rows,
                );
            });
        table.lookup(&rows, &mut out)?;
        for (token, row) in out.chunks_exact_mut(width).enumerate() {
            if self.images.row(self.pos + token).is_some() {
                row.fill(0.0);
            }
        }
        Ok(Some(out))
    }

    /// Run the experts of a layer for all tokens of the chunk. Returns how many
    /// different ones there were.
    fn prompt_experts(
        &self,
        shared: &DeepSeekV41GpuShared,
        host: &HostExperts,
        long: &mut LongChunk,
        layer: usize,
        count: usize,
    ) -> Result<usize, EngineError> {
        let cfg = &shared.cfg;
        let step = long.at.router.step as usize * 4;
        let read = self.read_f32(&long.readback, count * (step + cfg.n_embd))?;
        let (logits, x) = read.split_at(count * step);
        let first = shared.layers[layer].router_bias as usize;
        let text_bias = shared.aux_layout.values.get(first..first + cfg.n_expert);
        let text_bias = text_bias.ok_or_else(|| gpu_err("router bias slice out of range"))?;
        let (images, start) = (&self.images, self.pos);
        let image_bias = images.router_bias();
        let image_bias = image_bias.get(layer * cfg.n_expert..(layer + 1) * cfg.n_expert);
        let routes: Vec<RoutedExpert> = logits
            .par_chunks_exact(step)
            .enumerate()
            .flat_map_iter(|(token, logits)| {
                let image = images.row(start + token).is_some();
                let bias = image_bias.filter(|_| image).unwrap_or(text_bias);
                let mut scores = vec![0.0f32; cfg.n_expert];
                sqrt_softplus_scores(&logits[..cfg.n_expert], &mut scores);
                let selected = select_experts(&scores, bias, cfg.n_expert_used);
                let weights = route_weights(&scores, &selected, cfg.routed_scale);
                let routes = selected.into_iter().zip(weights);
                routes.map(move |(expert, weight)| RoutedExpert {
                    token: token as u32,
                    expert: expert as u32,
                    weight,
                })
            })
            .collect();
        long.stream.evaluate(host, layer, x, &routes)
    }
}

/// Sines and cosines of the positions from [`largest_ratio`] before `start` on, for
/// both kinds of layers: per vec4 those of two pairs of values.
fn turn_table(
    shared: &DeepSeekV41GpuShared,
    long: &LongChunk,
    start: usize,
    count: usize,
) -> Vec<f32> {
    let cfg = &shared.cfg;
    let positions = long.tokens + largest_ratio(cfg);
    let mut table = vec![0.0f32; 2 * positions * cfg.rope_dim];
    for (kind, table) in table.chunks_exact_mut(positions * cfg.rope_dim).enumerate() {
        let layer = (0..cfg.n_layer).find(|&l| usize::from(cfg.compress_ratios[l] > 0) == kind);
        let Some(layer) = layer else {
            continue;
        };
        let at = shared.layers[layer].inv_freq as usize;
        let inv_freq = &shared.aux_layout.values[at..at + cfg.rope_dim / 2];
        let rows = table.par_chunks_exact_mut(cfg.rope_dim).enumerate();
        rows.take(count + largest_ratio(cfg))
            .for_each(|(row, table)| {
                let position = (start + row).saturating_sub(largest_ratio(cfg));
                for (pair, freq) in table.chunks_exact_mut(2).zip(inv_freq) {
                    let (sine, cosine) = (position as f32 * freq).sin_cos();
                    pair.copy_from_slice(&[sine, cosine]);
                }
            });
    }
    table
}

/// Where the state buffer keeps what a layer needs of earlier positions: word
/// offsets and sizes.
fn layer_state(shared: &DeepSeekV41GpuShared, layer: usize) -> Vec<(u64, u64)> {
    let (cfg, state) = (&shared.cfg, &shared.state_layout);
    let window = (cfg.window * cfg.head_dim) as u64;
    let partial = u64::from(cfg.compress_ratios[layer]) * cfg.head_dim as u64;
    let mut ranges = vec![(u64::from(state.window_base) + layer as u64 * window, window)];
    let partials = [state.partial_kv[layer], state.partial_score[layer]];
    ranges.extend(
        partials
            .iter()
            .flatten()
            .map(|&at| (u64::from(at), partial)),
    );
    ranges
}

/// Copy the router logits and the expert inputs to [`LongChunk::readback`].
fn read_inputs(batch: &mut Batch<'_>, count: usize) {
    let long = batch.chunk.long;
    let (at, len) = (batch.part.at as u64, batch.part.len as u64);
    let router = long.at.router;
    let step = u64::from(router.step) * 16;
    batch.copies.push(Copy {
        from: (&long.arena, u64::from(router.at) * 16),
        to: (&long.readback, step * at),
        bytes: step * len,
    });
    let row = batch.cfg().n_embd as u64 * 4;
    batch.copies.push(Copy {
        from: (long.stream.inputs(), row * at),
        to: (&long.readback, step * count as u64 + row * at),
        bytes: row * len,
    });
}

#[cfg(test)]
mod tests {
    use super::super::tests::small_config;
    use super::*;
    use crate::deepseek_v41::runner::DeepSeekV41Runner;
    use crate::deepseek_v41::test_fixture::tiny_gguf;

    const LENGTH: usize = 60;

    /// A runner that reads chunks, one on the CPU and a text for them.
    fn runners() -> Option<(DeepSeekV41GpuRunner, DeepSeekV41Runner, Vec<u32>)> {
        if !gpu_available() {
            eprintln!("skipping: no GPU adapter");
            return None;
        }
        let gguf = Arc::new(tiny_gguf());
        let cfg = small_config();
        let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
        let options = DeepSeekV41GpuOptions {
            host_expert_cache_mib: Some(16),
            ..DeepSeekV41GpuOptions::default()
        };
        let shared = DeepSeekV41GpuShared::new(gguf.clone(), cfg.clone(), LENGTH + 4, 1, options);
        let gpu = shared.unwrap().create_runner(Some(table.clone()), 4);
        let gpu = gpu.unwrap();
        assert!(gpu.reads_chunks());
        let text = (0..LENGTH + 4).map(|i| (i * i * 7 + 5) as u32 % cfg.n_vocab as u32);
        let text = text.collect();
        let cpu = DeepSeekV41Runner::new(gguf, cfg, LENGTH + 4, Some(table), 4).unwrap();
        Some((gpu, cpu, text))
    }

    fn assert_near(got: &[f32], want: &[f32], what: &str) {
        let off = got.iter().zip(want).map(|(a, b)| (a - b).abs());
        let off = off.fold(0.0f32, f32::max);
        assert!(off < 2e-5, "{what}: logits are off by {off}");
    }

    #[test]
    fn long_prompts_match_the_cpu_runner() {
        let Some((mut gpu, mut cpu, text)) = runners() else {
            return;
        };
        let want: Vec<Vec<f32>> = (0..text.len())
            .map(|pos| cpu.forward_token(text[pos], pos).unwrap().to_vec())
            .collect();
        for pieces in [
            vec![4, 4, 5, 6, 7, 4, 9],
            vec![15, 44],
            vec![LENGTH],
            vec![33, 27],
        ] {
            gpu.reset();
            let mut pos = 0;
            for &piece in &pieces {
                let end = pos + piece;
                let got = gpu.prefill_batch(&text[pos..end], pos, true).unwrap();
                let what = format!("{pieces:?}, position {end}");
                assert_near(&got.unwrap(), &want[end - 1], &what);
                pos = end;
            }
            assert!(matches!(
                *gpu.shared.long_chunk.lock().unwrap(),
                LongState::Ready(_)
            ));
            // The state serves single tokens as well.
            while pos < text.len() {
                let got = gpu.forward_token(text[pos], pos).unwrap();
                assert_near(got, &want[pos], &format!("{pieces:?}, then position {pos}"));
                pos += 1;
            }
        }
    }

    #[test]
    fn long_prompts_take_images() {
        let Some((mut gpu, mut cpu, text)) = runners() else {
            return;
        };
        let cfg = small_config();
        let rows: Vec<Vec<f32>> = (0..3)
            .map(|row| {
                let values = (0..cfg.n_embd).map(|i| ((i * 7 + row * 3) as f32).sin() * 0.3);
                values.collect()
            })
            .collect();
        let rows = [(6, &rows[0][..]), (7, &rows[1][..]), (20, &rows[2][..])];
        let bias: Vec<f32> = (0..cfg.n_layer * cfg.n_expert)
            .map(|i| if i % 2 == 0 { 1e3 } else { 0.0 })
            .collect();
        let want = cpu.prefill_with_images(&text[..LENGTH], 0, true, &rows, &bias);
        let got = gpu.prefill_with_images(&text[..21], 0, false, &rows, &bias);
        assert!(got.unwrap().is_none());
        let got = gpu.prefill_batch(&text[21..LENGTH], 21, true).unwrap();
        assert_near(&got.unwrap(), &want.unwrap().unwrap(), "with images");
    }

    /// A checkpoint in the middle of a chunk continues like the text itself.
    #[test]
    fn long_prompts_leave_checkpoints() {
        let Some((mut gpu, mut cpu, mut text)) = runners() else {
            return;
        };
        gpu.prefill_batch(&text[..11], 0, false).unwrap();
        assert!(gpu.checkpoint_at(30));
        gpu.prefill_batch(&text[11..50], 11, false).unwrap();
        assert_eq!(gpu.wind_back(42), 30);
        for token in &mut text[30..] {
            *token = (*token + 1) % 64;
        }
        let want = cpu.prefill_batch(&text[..LENGTH], 0, true).unwrap();
        let got = gpu.prefill_batch(&text[30..LENGTH], 30, true).unwrap();
        assert_near(&got.unwrap(), &want.unwrap(), "after winding back");
    }

    /// A cancelled prompt leaves the runner where it began or before.
    #[test]
    fn cancelled_prompts_leave_a_usable_state() {
        let Some((mut gpu, mut cpu, text)) = runners() else {
            return;
        };
        gpu.prefill_batch(&text[..12], 0, false).unwrap();
        gpu.checkpoint();
        for layers in 0..4 {
            let asked = std::cell::Cell::new(0);
            let cancelled = || {
                asked.set(asked.get() + 1);
                asked.get() > layers
            };
            let read = || gpu.prefill_batch(&text[12..50], 12, true);
            assert!(crate::cancel::scope(&cancelled, read).unwrap().is_none());
            assert_eq!(gpu.position(), 12);
        }
        let got = gpu.prefill_batch(&text[12..LENGTH], 12, true).unwrap();
        let want = cpu.prefill_batch(&text[..LENGTH], 0, true).unwrap();
        assert_near(&got.unwrap(), &want.unwrap(), "after cancelled prompts");
    }
}
