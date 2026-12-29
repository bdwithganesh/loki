//! One to many tokens of the Muse-Glimmer model per pass over the layers.
//!
//! A single token needs every weight once, so the GPU spends its time on loading them.
//! Here, all tokens of a pass share that work: those of a prompt, or the last token and
//! guesses of what follows it, of one sequence or of several ones.
//!
//! In passes with up to [`FEW`] tokens of a sequence, the results of a token do not depend
//! on the others, to the last bit. So neither guesses nor other sequences change anything
//! but the time.

use super::*;
use crate::gpu_context::InFlight;
use crate::gpu_cores::{Cores, Halves, Input};
use crate::gpu_draft::{DraftCache, DraftModel, DraftPart, SEQUENCES};
use crate::gpu_layers::{
    gated, norm, read_parts, shader, steps_module, Matrix, Products, Region, Regions,
    SharedAttention, StepParams, Steps, FEW_TO,
};
use crate::gpu_layers::{ATTENTION, ATTENTION_I8};
use crate::gpu_shortlist::{self, Listed};

/// Tokens per pass.
pub(super) const TOKENS: usize = 256;
/// Tokens per pass if there is no memory for more, or the window is short.
pub(super) const FEWEST_TOKENS: usize = 64;
/// Most tokens of a sequence in a pass that gives the logits of all of them, and those of
/// all its sequences.
pub(super) use crate::gpu_layers::{FEW, ROWS};
/// Upper bounds for the operations of a layer and of what follows the last one, and for
/// those of each sequence.
const OPS_PER_LAYER: usize = 24;
const OPS_PER_PART: usize = 5;
const LAST_OPS: usize = 4 + 2 * SEQUENCES;
/// Layers per command buffer in passes with few tokens.
const FEW_LAYERS: usize = 4;

/// Matrices that get the same vectors may share a buffer, so their results follow each
/// other for every token.
#[derive(Clone, Copy)]
struct Places {
    x: Region,
    h: Region,
    /// The results of [`GpuLayer::attn_in`].
    attn_in: Region,
    attn: Region,
    proj: Region,
    /// The gates, then what they let through.
    ffn_in: Region,
    /// Of up to [`ROWS`] tokens, if the output matrix is on the GPU.
    logits: Region,
    /// The likely ones among them.
    lists: Region,
    /// For the attention of so many, with up to [`FEW_TO`] of each sequence.
    parts: Region,
    /// The vectors that the matrix units of a GPU take, and their scales.
    halves: Region,
    scales: Region,
}

/// Sizes of the vectors for the attention.
fn attn_inputs(cfg: &MuseGlimmerConfig) -> [usize; 4] {
    [cfg.kv_dim(), cfg.q_dim(), cfg.kv_dim(), cfg.q_dim()]
}

/// The regions for passes of `tokens`, and how many bytes they take.
fn places(cfg: &MuseGlimmerConfig, tokens: usize, full_gpu: bool) -> (Places, u64) {
    let mut regions = Regions::default();
    let part_floats = SharedAttention::part_floats(cfg.head_dim, cfg.n_head);
    let longest = cfg.n_embd.max(cfg.n_ff).max(cfg.q_dim());
    let places = Places {
        x: regions.add(cfg.n_embd, tokens),
        h: regions.add(cfg.n_embd, tokens),
        attn_in: regions.add(attn_inputs(cfg).iter().sum(), tokens),
        attn: regions.add(cfg.q_dim(), tokens),
        proj: regions.add(cfg.n_embd, tokens),
        ffn_in: regions.add(2 * cfg.n_ff, tokens),
        logits: regions.add(cfg.n_vocab, if full_gpu { ROWS } else { 0 }),
        lists: regions.add(gpu_shortlist::FLOATS, if full_gpu { ROWS } else { 0 }),
        parts: regions.add(part_floats, ROWS),
        halves: regions.add(Halves::floats(longest), Halves::blocks(tokens)),
        scales: regions.add(tokens, 1),
    };
    (places, regions.bytes())
}

/// Memory for the passes of all sequences.
pub(super) fn estimated_bytes(cfg: &MuseGlimmerConfig, full_gpu: bool) -> u64 {
    places(cfg, TOKENS, full_gpu).1
}

struct Kernels {
    products: Products,
    norm: wgpu::ComputePipeline,
    add_norm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    store: wgpu::ComputePipeline,
    attend: wgpu::ComputePipeline,
    attend_few: SharedAttention,
    sigmoid_gate: wgpu::ComputePipeline,
    silu_gate: wgpu::ComputePipeline,
    bend: wgpu::ComputePipeline,
    shortlist: wgpu::ComputePipeline,
    save: wgpu::ComputePipeline,
}

/// Buffers and kernels for chunks of up to `tokens`.
pub(super) struct PromptPass {
    pub(super) tokens: usize,
    places: Places,
    scratch: wgpu::Buffer,
    params: wgpu::Buffer,
    kernels: Kernels,
    plain: wgpu::BindGroup,
    /// Matrices of each layer in [`GpuLayer::matrices`] order.
    weights: Vec<Vec<wgpu::BindGroup>>,
    head: Option<wgpu::BindGroup>,
    /// The logits or lists, or the hidden states for the layers on the processor.
    results: wgpu::Buffer,
    /// For copies of hidden states to the draft model.
    to_draft: Option<wgpu::BindGroup>,
    in_flight: InFlight,
}

impl GpuMatrix {
    fn matrix(&self) -> Matrix {
        Matrix {
            ty: self.ty,
            rows: self.rows,
            cols: self.cols,
            row_bytes: self.row_bytes,
            first: 0,
        }
    }
}

/// The tokens of a sequence in a pass.
pub(super) struct Part<'a> {
    /// [`PromptPass::cache_bindings`] of its caches for so many positions.
    pub(super) caches: &'a [wgpu::BindGroup],
    pub(super) capacity: usize,
    /// Position of the first token.
    pub(super) start: usize,
    pub(super) tokens: usize,
    /// How many of the last tokens are to get logits.
    pub(super) logits: usize,
    /// If a list of the likely tokens is wanted instead of all logits.
    pub(super) listed: Option<Listed>,
    /// What a draft model knows of the sequence. It gets to know the tokens.
    pub(super) draft: Option<&'a mut DraftCache>,
}

/// The same while the steps are recorded.
struct Sequence<'a> {
    caches: &'a [wgpu::BindGroup],
    capacity: usize,
    start: usize,
    tokens: usize,
    logits: usize,
    listed: Option<Listed>,
    /// First token among those of the pass.
    first: usize,
    /// The same among the tokens of the sequences with up to [`FEW_TO`] of them.
    few: usize,
}

impl PromptPass {
    pub(super) fn new(shared: &MuseGlimmerGpuShared, tokens: usize) -> Result<Self, EngineError> {
        let (cfg, device) = (&shared.cfg, &shared.device);
        let int8 = shared.kv_type == KvCacheType::Int8;
        let group = cfg.n_head / cfg.n_head_kv;
        let limits = device.limits();
        let matrices = || {
            let layers = shared.layers.iter().flat_map(GpuLayer::matrices);
            layers.chain(&shared.head).map(GpuMatrix::matrix)
        };
        // A ring keeps the window of the first token while the last one is stored.
        let fits = tokens <= cfg.ring_margin() + 1
            && gpu_attention::fits(cfg.head_dim, group)
            && cfg.rope_dim == cfg.head_dim
            && cfg.n_vocab % 4 == 0
            && matrices().all(|m| [1, tokens].iter().all(|&t| m.division(t).is_some()))
            && limits.max_compute_workgroup_storage_size >= gpu_gemm::WORKGROUP_BYTES;
        if !fits {
            return Err(gpu_err("the kernels for prompts do not fit the model"));
        }

        let (places, bytes) = places(cfg, tokens, shared.full_gpu);
        let resize = Resize::begin(device, &shared.queue);
        let scratch = resize.allocate("muse-prompt", bytes, Placement::Vram)?;
        drop(resize);
        let results = if shared.full_gpu {
            ROWS * cfg.n_vocab.max(gpu_shortlist::FLOATS)
        } else {
            tokens * cfg.n_embd
        };
        let results = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("muse-prompt-results"),
            size: (results * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let ops = Self::ops(shared, SEQUENCES) as u64;
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("muse-prompt-params"),
            size: ops * shared.uniform_stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("muse-prompt"),
            bind_group_layouts: &[&shared.layout],
            push_constant_ranges: &[],
        });
        let cores = if matrices().all(|m| Cores::fits(&m)) {
            Cores::new(device, &shared.queue, &shared.layout)
        } else {
            None
        };
        let halves = Halves {
            at: places.halves.at,
            scales: places.scales.at,
        };
        let cores = cores.map(|cores| (cores, halves));
        let steps = steps_module(device);
        let step = |entry: &str| make_pipeline(device, &layout, entry, &steps, entry);
        let batch = gpu_attention::QUERIES / group;
        let attend_bindings = if int8 { ATTENTION_I8 } else { ATTENTION };
        let attend = gpu_attention::source(cfg.head_dim, group, batch, attend_bindings);
        let attend = shader(device, "muse-attention", &attend);
        let kernels = Kernels {
            norm: step("norm"),
            add_norm: step("add_norm"),
            rope: step("rope"),
            store: step(if int8 { "store_i8" } else { "store" }),
            attend: make_pipeline(device, &layout, "muse-attention", &attend, "attend"),
            attend_few: SharedAttention::new_with_kv_type(
                device,
                &layout,
                cfg.head_dim,
                group,
                int8,
            ),
            sigmoid_gate: step("sigmoid_gate"),
            silu_gate: step("silu_gate"),
            bend: step("bend"),
            shortlist: gpu_shortlist::pipeline(device, &layout),
            save: step("save"),
            products: Products::new(layout, cores),
        };
        let bindings = |weights: &wgpu::Buffer| {
            let buffers = [&params, &scratch, &shared.aux, weights, &shared.dummy_kv];
            bind_group(device, &shared.layout, "muse-prompt", buffers)
        };
        let plain = bindings(&shared.dummy_weight);
        let weights = shared
            .layers
            .iter()
            .map(|layer| layer.matrices().map(|m| bindings(&m.buffer)).collect())
            .collect();
        let head = shared.head.as_ref().map(|m| bindings(&m.buffer));
        Ok(Self {
            tokens,
            places,
            plain,
            weights,
            head,
            results,
            scratch,
            params,
            kernels,
            to_draft: None,
            in_flight: InFlight::default(),
        })
    }

    /// Bindings for the caches of a sequence.
    pub(super) fn cache_bindings(
        &self,
        shared: &MuseGlimmerGpuShared,
        kv_layers: &[wgpu::Buffer],
    ) -> Vec<wgpu::BindGroup> {
        let bindings = |kv: &wgpu::Buffer| {
            let (aux, weight) = (&shared.aux, &shared.dummy_weight);
            let buffers = [&self.params, &self.scratch, aux, weight, kv];
            bind_group(&shared.device, &shared.layout, "muse-prompt-kv", buffers)
        };
        kv_layers.iter().map(bindings).collect()
    }

    /// Upper bound for the operations of a pass with so many sequences.
    fn ops(shared: &MuseGlimmerGpuShared, parts: usize) -> usize {
        shared.gpu_layers * (OPS_PER_LAYER + parts * OPS_PER_PART) + LAST_OPS
    }

    /// Whether these fit into one pass.
    pub(super) fn has_room(&self, parts: &[Part<'_>]) -> bool {
        let few = parts.iter().filter(|part| part.tokens <= FEW_TO);
        (1..=SEQUENCES).contains(&parts.len())
            && parts.iter().map(|part| part.tokens).sum::<usize>() <= self.tokens
            && parts.iter().map(|part| part.logits).sum::<usize>() <= ROWS
            && few.map(|part| part.tokens).sum::<usize>() <= ROWS
    }

    /// Whether matrix units of the GPU do the products. The results of a token are then the
    /// same whatever else is in a pass, also if there are many tokens.
    pub(super) fn on_cores(&self) -> bool {
        self.kernels.products.on_cores()
    }

    /// Run the tokens of all `parts`, with the normalised embeddings `x` of each, through
    /// all layers. [`Self::results`] then gives the logits or lists for those tokens
    /// that are to get some, or all hidden states if there are layers on the processor.
    pub(super) fn run(
        &mut self,
        shared: &MuseGlimmerGpuShared,
        parts: &mut [Part<'_>],
        x: &[&[f32]],
        mut draft: Option<&mut DraftModel>,
    ) -> Result<(), EngineError> {
        let (cfg, device, queue) = (&shared.cfg, &shared.device, &shared.queue);
        let tokens: usize = parts.iter().map(|part| part.tokens).sum();
        let given = parts.iter().map(|part| part.tokens * cfg.n_embd);
        if !self.has_room(parts) || !given.eq(x.iter().map(|x| x.len())) {
            return Err(gpu_err("too many tokens for a pass"));
        }
        let logits: usize = parts.iter().map(|part| part.logits).sum();
        for matrix in shared.layers.iter().flat_map(GpuLayer::matrices) {
            let products = &mut self.kernels.products;
            products.prepare(device, &matrix.matrix(), tokens);
        }
        if let Some(head) = shared.head.as_ref().filter(|_| logits > 0) {
            let products = &mut self.kernels.products;
            products.prepare(device, &head.matrix(), logits);
        }
        if let Some(model) = draft.as_ref().filter(|_| self.to_draft.is_none()) {
            let (aux, weight) = (&shared.aux, &shared.dummy_weight);
            let buffers = [
                &self.params,
                &self.scratch,
                aux,
                weight,
                model.features(0).0,
            ];
            let bindings = bind_group(device, &shared.layout, "muse-prompt-draft", buffers);
            self.to_draft = Some(bindings);
        }
        let mut at = self.places.x.byte();
        for x in x {
            queue.write_buffer(&self.scratch, at, bytemuck::cast_slice(x));
            at += (x.len() * 4) as u64;
        }
        let (mut first, mut few) = (0, 0);
        let (sequences, caches): (Vec<_>, Vec<_>) = parts
            .iter_mut()
            .map(|part| {
                let sequence = Sequence {
                    caches: part.caches,
                    capacity: part.capacity,
                    start: part.start,
                    tokens: part.tokens,
                    logits: part.logits,
                    listed: part.listed,
                    first,
                    few,
                };
                first += part.tokens;
                few += if part.tokens <= FEW_TO {
                    part.tokens
                } else {
                    0
                };
                (sequence, part.draft.as_deref_mut())
            })
            .unzip();
        // The features of all tokens follow each other, so it is all sequences or none.
        let caches: Option<Vec<&mut DraftCache>> = caches.into_iter().collect();
        let mut draft = draft.as_deref_mut().zip(caches);

        let ops = Self::ops(shared, sequences.len());
        let mut params = ParamWriter::new(Vec::new(), shared.uniform_stride, ops);
        let mut sent = 0;
        // One layer per command buffer, so that a slow GPU stays far from the time limit
        // of the operating system.
        let together = if tokens <= ROWS { FEW_LAYERS } else { 1 };
        for first in (0..shared.gpu_layers).step_by(together) {
            let end = (first + together).min(shared.gpu_layers);
            let label = Some("muse-prompt");
            let descriptor = wgpu::CommandEncoderDescriptor { label };
            let mut encoder = device.create_command_encoder(&descriptor);
            let mut steps = Steps::new(&mut encoder, &mut params, tokens);
            for index in first..end {
                if let Some((model, _)) = &draft {
                    self.encode_features(&mut steps, model, index)?;
                }
                self.encode_layer(&mut steps, shared, index, &sequences)?;
            }
            let last = end == shared.gpu_layers;
            if last && logits > 0 {
                self.encode_logits(&mut steps, shared, &sequences)?;
            }
            drop(steps);
            if let Some((model, caches)) = draft.take_if(|_| last) {
                let parts = caches.into_iter().zip(&sequences);
                let mut parts: Vec<_> = parts
                    .map(|(cache, sequence)| DraftPart {
                        cache,
                        start: sequence.start,
                        tokens: sequence.tokens,
                    })
                    .collect();
                model.encode_context(&mut encoder, &mut parts)?;
            }
            if last && shared.full_gpu {
                let (mut row, mut to) = (0, 0);
                for sequence in &sequences {
                    let from = match sequence.listed {
                        Some(_) => self.places.lists,
                        None => self.places.logits,
                    };
                    to += self.copy_rows(&mut encoder, from, row..row + sequence.logits, to);
                    row += sequence.logits;
                }
            } else if last {
                self.copy_rows(&mut encoder, self.places.x, 0..tokens, 0);
            }
            queue.write_buffer(&self.params, sent as u64, &params.data[sent..]);
            sent = params.data.len();
            self.in_flight
                .push(device, queue.submit(Some(encoder.finish())));
        }
        Ok(())
    }

    /// Copy some rows of a region to the `results` from byte `to` on. Returns their size.
    fn copy_rows(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        from: Region,
        rows: std::ops::Range<usize>,
        to: u64,
    ) -> u64 {
        let bytes = from.from_token(rows.end).byte() - from.from_token(rows.start).byte();
        if bytes > 0 {
            let from = from.from_token(rows.start).byte();
            encoder.copy_buffer_to_buffer(&self.scratch, from, &self.results, to, bytes);
        }
        bytes
    }

    /// Some rows of the logits of the last pass, of which [`Self::results`] gave lists.
    pub(super) fn logits(
        &mut self,
        shared: &MuseGlimmerGpuShared,
        rows: std::ops::Range<usize>,
    ) -> Result<Vec<f32>, EngineError> {
        let label = Some("muse-logits");
        let descriptor = wgpu::CommandEncoderDescriptor { label };
        let mut encoder = shared.device.create_command_encoder(&descriptor);
        let floats = rows.len() * shared.cfg.n_vocab;
        self.copy_rows(&mut encoder, self.places.logits, rows, 0);
        let submission = shared.queue.submit(Some(encoder.finish()));
        self.in_flight.push(&shared.device, submission);
        let mut parts = read_parts(&shared.device, &self.results, &[floats])?;
        Ok(parts.pop().unwrap_or_default())
    }

    /// Give the hidden states before a layer to the draft model, if it wants them.
    fn encode_features<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        model: &DraftModel,
        layer: usize,
    ) -> Result<(), EngineError> {
        let Some(bindings) = &self.to_draft else {
            return Ok(());
        };
        let (x, floats) = (self.places.x, model.cfg.n_embd);
        for (index, &before) in model.cfg.target_layers.iter().enumerate() {
            if before == layer {
                let copy = gated(x, x, model.features(index).1, floats);
                steps.run(&self.kernels.save, bindings, &copy, floats.div_ceil(256))?;
            }
        }
        Ok(())
    }

    /// Let a draft model guess what follows the last token of each sequence, see
    /// [`DraftModel::encode_guesses`]. [`Self::results`] then gives the output matrix times
    /// the hidden states of all guesses, or lists of the largest of these logits. Returns
    /// whether it is lists.
    pub(super) fn guess(
        &mut self,
        shared: &MuseGlimmerGpuShared,
        model: &mut DraftModel,
        parts: &mut [DraftPart<'_>],
        x: &[f32],
    ) -> Result<bool, EngineError> {
        let (cfg, device, queue) = (&shared.cfg, &shared.device, &shared.queue);
        let matrix = shared.head.as_ref().map(GpuMatrix::matrix);
        let matrix = matrix.ok_or_else(|| gpu_err("the output matrix is not on the GPU"))?;
        let guesses = x.len() / cfg.n_embd - parts.len();
        self.kernels.products.prepare(device, &matrix, guesses);
        let label = Some("muse-draft");
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label });
        let (hidden, from) = model.encode_guesses(&mut encoder, parts, x)?;
        let (h, bytes) = (self.places.h, (guesses * cfg.n_embd * 4) as u64);
        encoder.copy_buffer_to_buffer(hidden, from.byte(), &self.scratch, h.byte(), bytes);
        let mut params = ParamWriter::new(Vec::new(), shared.uniform_stride, 3);
        let mut steps = Steps::new(&mut encoder, &mut params, guesses);
        let bindings = self.head.as_ref().ok_or_else(|| gpu_err("no bindings"))?;
        let products = &self.kernels.products;
        steps.vectors(products, &self.plain, h, cfg.n_embd)?;
        let (logits, lists) = (self.places.logits, self.places.lists);
        steps.multiply(products, (&matrix, bindings), h, logits)?;
        let known = cfg.n_vocab.min(model.cfg.n_vocab);
        let listed = Listed::most(model.cfg.top_k).filter(|_| known % 4 == 0);
        if let Some(listed) = listed {
            let params = listed.params(logits, lists, known);
            let grid = (guesses as u32, 1, 1);
            steps.dispatch(&self.kernels.shortlist, &self.plain, &params, grid)?;
        }
        drop(steps);
        let from = if listed.is_some() { lists } else { logits };
        self.copy_rows(&mut encoder, from, 0..guesses, 0);
        queue.write_buffer(&self.params, 0, &params.data);
        self.in_flight
            .push(device, queue.submit(Some(encoder.finish())));
        Ok(listed.is_some())
    }

    /// What the last pass has left for the processor, so many `floats` for each sequence.
    pub(super) fn results(
        &self,
        shared: &MuseGlimmerGpuShared,
        floats: &[usize],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        read_parts(&shared.device, &self.results, floats)
    }

    fn encode_layer<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        shared: &'a MuseGlimmerGpuShared,
        index: usize,
        parts: &[Sequence<'a>],
    ) -> Result<(), EngineError> {
        let (cfg, kernels, plain, at) = (&shared.cfg, &self.kernels, &self.plain, &self.places);
        let products = &kernels.products;
        let layer = &shared.layers[index];
        let [v, q, k, gate] = layer.attn_at.map(|from| at.attn_in.after(from));
        let mut matrices = layer.matrices().zip(&self.weights[index]);

        let input = norm(at.x, layer.attn_norm, at.h, cfg.n_embd, cfg.rms_eps);
        steps.input(products, Input::Norm, (&kernels.norm, 1), plain, &input, 0)?;
        steps.together(|steps| {
            let mut results = at.attn_in;
            for _ in &layer.attn_in {
                let matrix = matrices.next().expect("a matrix per input");
                let weights = (&matrix.0.matrix(), matrix.1);
                steps.multiply(products, weights, at.h, results)?;
                results = results.after(matrix.0.rows);
            }
            Ok(())
        })?;
        let vectors = [
            (q, layer.q_norm, cfg.n_head),
            (k, layer.k_norm, cfg.n_head_kv),
        ];
        let per_head = |(a, gains, count): (Region, u32, usize)| StepParams {
            vectors: count as u32,
            ..norm(a, gains, a, cfg.head_dim, cfg.rms_eps)
        };
        steps.together(|steps| {
            vectors
                .iter()
                .try_for_each(|&of| steps.run(&kernels.norm, plain, &per_head(of), of.2))
        })?;
        if layer.sliding {
            each(steps, parts, |steps, part| {
                vectors.iter().try_for_each(|&(a, gains, count)| {
                    let rotation = StepParams {
                        b: shared.aux_layout.inv_freq / 4,
                        start: part.start as u32,
                        ..per_head((a.from_token(part.first), gains, count))
                    };
                    let groups = (count * cfg.head_dim).div_ceil(256);
                    steps.run(&kernels.rope, plain, &rotation, groups)
                })
            })?;
        }
        let (kv_dim, int8) = (cfg.kv_dim(), shared.kv_type == KvCacheType::Int8);
        let rows = |part: &Sequence<'_>| muse_glimmer_gpu_kv_rows(cfg, index, part.capacity);
        each(steps, parts, |steps, part| {
            let [k, v] = [k, v].map(|a| a.from_token(part.first));
            let store = StepParams {
                start: part.start as u32,
                span: rows(part) as u32,
                vectors: if int8 { (cfg.head_dim / 4) as u32 } else { 0 },
                ..gated(k, v, k, kv_dim)
            };
            let groups = if int8 {
                cfg.n_head_kv
            } else {
                kv_dim.div_ceil(256)
            };
            steps.run(&kernels.store, &part.caches[index], &store, groups)
        })?;
        let attention = |part: &Sequence<'_>| {
            let [q, out] = [q, at.attn].map(|a| a.from_token(part.first));
            let parts = at.parts.from_token(part.few);
            self.attention(shared, layer.sliding, [q, out, parts], part, rows(part))
        };
        let few = &kernels.attend_few;
        each(steps, parts, |steps, part| {
            let (cache, params) = (&part.caches[index], attention(part));
            if part.tokens <= FEW_TO {
                return few.share(steps, cache, params);
            }
            let batch = gpu_attention::QUERIES / (cfg.n_head / cfg.n_head_kv);
            let grid = (cfg.n_head_kv as u32, part.tokens.div_ceil(batch) as u32, 1);
            steps.dispatch(&kernels.attend, cache, &params, grid)
        })?;
        each(steps, parts, |steps, part| {
            if part.tokens > FEW_TO {
                return Ok(());
            }
            few.merge(steps, &part.caches[index], cfg.n_head, attention(part))
        })?;

        let q_dim = cfg.q_dim();
        let output = gated(at.attn, gate, at.attn, q_dim);
        let gate = (&kernels.sigmoid_gate, q_dim.div_ceil(256));
        steps.input(products, Input::Sigmoid, gate, plain, &output, 0)?;
        let matrix = matrices.next().expect("the output of the attention");
        let weights = (&matrix.0.matrix(), matrix.1);
        steps.multiply(products, weights, at.attn, at.proj)?;
        let residual = |gains| norm(at.proj, gains, at.x, cfg.n_embd, cfg.post_norm_eps);
        steps.run(&kernels.add_norm, plain, &residual(layer.post_attn), 1)?;

        let input = norm(at.x, layer.ffn_norm, at.h, cfg.n_embd, cfg.rms_eps);
        steps.input(products, Input::Norm, (&kernels.norm, 1), plain, &input, 0)?;
        let up = at.ffn_in.after(cfg.n_ff);
        steps.together(|steps| {
            for (_, to) in layer.ffn_in.iter().zip([at.ffn_in, up]) {
                let matrix = matrices.next().expect("a matrix per input");
                let weights = (&matrix.0.matrix(), matrix.1);
                steps.multiply(products, weights, at.h, to)?;
            }
            Ok(())
        })?;
        let gates = gated(at.ffn_in, up, at.ffn_in, cfg.n_ff);
        let gate = (&kernels.silu_gate, cfg.n_ff.div_ceil(256));
        steps.input(products, Input::Silu, gate, plain, &gates, 0)?;
        let matrix = matrices.next().expect("the output of the MLP");
        let weights = (&matrix.0.matrix(), matrix.1);
        steps.multiply(products, weights, at.ffn_in, at.proj)?;
        steps.run(&kernels.add_norm, plain, &residual(layer.post_ffw), 1)
    }

    /// From the queries of a sequence to the results `out`, over caches of `rows` rows.
    fn attention(
        &self,
        shared: &MuseGlimmerGpuShared,
        sliding: bool,
        [q, out, parts]: [Region; 3],
        part: &Sequence<'_>,
        rows: usize,
    ) -> AttendParams {
        let cfg = &shared.cfg;
        let window = if sliding {
            cfg.sliding_window
        } else {
            u32::MAX as usize
        };
        let int8 = shared.kv_type == KvCacheType::Int8;
        AttendParams {
            q: q.at,
            out: out.at,
            keys: 0,
            values: (cfg.kv_dim() / 4) as u32,
            kv_heads: cfg.n_head_kv as u32,
            kv_step: if int8 {
                (cfg.kv_dim() / 2 + 2 * cfg.n_head_kv) as u32
            } else {
                (cfg.kv_dim() / 2) as u32
            },
            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            parts: parts.at,
            span: rows as u32,
            window: window as u32,
            start: part.start as u32,
            tokens: part.tokens as u32,
            q_step: q.step,
            out_step: out.step,
            ..Default::default()
        }
    }

    /// The final norm, the output matrix and the scaling of the logits for the last tokens
    /// of the sequences.
    fn encode_logits<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        shared: &'a MuseGlimmerGpuShared,
        parts: &[Sequence<'a>],
    ) -> Result<(), EngineError> {
        let (cfg, kernels, at) = (&shared.cfg, &self.kernels, &self.places);
        let gains = shared.aux_layout.output_norm;
        let (Some(gains), Some(matrix)) = (gains, shared.head.as_ref().zip(self.head.as_ref()))
        else {
            return Err(gpu_err("the output matrix is not on the GPU"));
        };
        let products = &kernels.products;
        let mut rows = 0;
        steps.together(|steps| {
            for part in parts.iter().filter(|part| part.logits > 0) {
                steps.tokens = part.logits;
                let x = at.x.from_token(part.first + part.tokens - part.logits);
                let last = norm(x, gains, at.h, cfg.n_embd, cfg.rms_eps);
                let normal = (&kernels.norm, 1);
                steps.input(products, Input::Norm, normal, &self.plain, &last, rows)?;
                rows += part.logits;
            }
            Ok(())
        })?;
        steps.tokens = rows;
        let weights = (&matrix.0.matrix(), matrix.1);
        steps.multiply(products, weights, at.h, at.logits)?;
        let bend = StepParams {
            eps: cfg.logit_scale.unwrap_or(1.0),
            cap: cfg.final_logit_softcap.unwrap_or(0.0),
            ..gated(at.logits, at.logits, at.logits, cfg.n_vocab)
        };
        steps.run(&kernels.bend, &self.plain, &bend, cfg.n_vocab.div_ceil(256))?;
        let mut row = 0;
        steps.together(|steps| {
            for part in parts {
                if let Some(listed) = part.listed.filter(|_| part.logits > 0) {
                    let [logits, lists] = [at.logits, at.lists].map(|a| a.from_token(row));
                    let params = listed.params(logits, lists, cfg.n_vocab);
                    let grid = (part.logits as u32, 1, 1);
                    steps.dispatch(&kernels.shortlist, &self.plain, &params, grid)?;
                }
                row += part.logits;
            }
            Ok(())
        })
    }
}

/// Steps for one sequence after the other, which do not wait for each other.
fn each<'a>(
    steps: &mut Steps<'a, '_>,
    parts: &[Sequence<'a>],
    mut step: impl FnMut(&mut Steps<'a, '_>, &Sequence<'a>) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let tokens = steps.tokens;
    let result = steps.together(|steps| {
        parts.iter().try_for_each(|part| {
            steps.tokens = part.tokens;
            step(steps, part)
        })
    });
    steps.tokens = tokens;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_draft::{self, DraftFile};
    use crate::lookahead::Lookahead;
    use crate::sampler::{argmax, sample_token, Rng, SamplingParams};
    use std::time::Instant;

    /// Guesses change how fast the tokens come, not which.
    #[test]
    fn a_draft_model_changes_no_answer() {
        let bytes = crate::fixtures::muse_glimmer_small_gguf_bytes();
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let cfg = MuseGlimmerConfig::from_gguf(&gguf).unwrap();
        let layers = cfg.n_layer;
        let new = || MuseGlimmerGpuRunner::new(Arc::clone(&gguf), cfg.clone(), 128, layers, None);
        let Ok(mut alone) = new() else {
            eprintln!("skipped: no GPU");
            return;
        };
        let mut helped = new().unwrap();
        let shape = [cfg.n_embd, 16, cfg.n_vocab, 96];
        let draft = gpu_draft::tests::random_model(shape, [2, 5], false, GgmlType::F32);
        let draft = DraftFile::new(draft).unwrap();
        MuseGlimmerGpuRunner::load_draft(vec![&mut helped], draft).unwrap();

        let prompt: Vec<u32> = (0..20).map(|i| 6 + i * 13 % 50).collect();
        for need_logits in [false, true] {
            let mut answers = Vec::new();
            for runner in [&mut alone, &mut helped] {
                runner.reset();
                let logits = runner.prefill_batch(&prompt, 0, true).unwrap().unwrap();
                let mut look = Lookahead::new(6, need_logits);
                let mut history = prompt.clone();
                history.push(argmax(&logits));
                let mut rows = Vec::new();
                while history.len() < 100 {
                    look.advance(runner, &history).unwrap();
                    if look.has_logits() {
                        rows.extend(look.logits(runner).iter().map(|v| v.to_bits()));
                    }
                    history.push(look.greedy());
                }
                eprintln!("passes, guesses, right ones: {:?}", look.stats());
                answers.push((history, rows, look.stats().1));
            }
            let [(alone, logits, _), (helped, same, guesses)] = &answers[..] else {
                unreachable!()
            };
            assert_eq!(alone, helped);
            assert!(logits == same, "the logits differ");
            assert!(*guesses > 0, "nothing was guessed");
        }
    }

    /// A random answer is the same whether it is chosen from lists or from all logits, one
    /// token at a time or among guesses.
    #[test]
    fn random_answers_do_not_depend_on_guesses() {
        check_random_answers(64);
    }

    /// The kernels for several tokens are not for every size of the vocabulary. Then there is
    /// one token at a time, with all logits.
    #[test]
    fn random_answers_for_an_odd_number_of_tokens() {
        check_random_answers(66);
    }

    fn check_random_answers(n_vocab: usize) {
        let bytes = crate::fixtures::muse_glimmer_small_gguf_with(n_vocab);
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let cfg = MuseGlimmerConfig::from_gguf(&gguf).unwrap();
        let layers = cfg.n_layer;
        let new = || MuseGlimmerGpuRunner::new(Arc::clone(&gguf), cfg.clone(), 128, layers, None);
        let Ok(mut alone) = new() else {
            eprintln!("skipped: no GPU");
            return;
        };
        let mut helped = new().unwrap();
        let shape = [cfg.n_embd, 16, cfg.n_vocab, 96];
        let draft = gpu_draft::tests::random_model(shape, [2, 5], false, GgmlType::F32);
        let draft = DraftFile::new(draft).unwrap();
        let loaded = MuseGlimmerGpuRunner::load_draft(vec![&mut helped], draft);
        assert_eq!(loaded.is_ok(), n_vocab % 4 == 0);
        let prompt: Vec<u32> = (0..20).map(|i| 6 + i * 13 % 50).collect();
        // Lists are too short for the last one.
        let tastes = [
            (0.7, 0.95, 40),
            (1.5, 0.9, 0),
            (1.0, 1.0, 3),
            (0.1, 1.0, 0),
            (0.1, 0.9999, 0),
        ];
        for (temperature, top_p, top_k) in tastes {
            let params = SamplingParams {
                temperature,
                top_p,
                top_k,
                ..SamplingParams::default()
            };
            let mut rng = Rng::new(17);
            let mut logits = alone.prefill_batch(&prompt, 0, true).unwrap().unwrap();
            let mut want = prompt.clone();
            while want.len() < 100 {
                let token = sample_token(&mut logits, &[], &params, &mut rng).unwrap();
                want.push(token);
                logits = alone.forward_token(token, want.len() - 1).unwrap().to_vec();
            }
            for only in [true, false] {
                let mut rng = Rng::new(17);
                let mut logits = helped.prefill_batch(&prompt, 0, true).unwrap().unwrap();
                let mut look = Lookahead::new(6, true);
                let mut got = prompt.clone();
                got.push(sample_token(&mut logits, &[], &params, &mut rng).unwrap());
                let mut lists = 0;
                while got.len() < 100 {
                    look.expect(Taste::new(&params, &rng), only);
                    look.advance(&mut helped, &got).unwrap();
                    lists += usize::from(!look.has_logits());
                    let listed = look.choose(&mut rng);
                    got.push(listed.unwrap_or_else(|| {
                        let mut logits = look.logits(&helped).to_vec();
                        sample_token(&mut logits, &[], &params, &mut rng).unwrap()
                    }));
                }
                assert_eq!(got, want, "{params:?}, only {only}");
                if !only || n_vocab % 4 != 0 {
                    assert_eq!(lists, 0);
                } else if top_p == 0.9999 {
                    assert!(lists < 79);
                } else {
                    assert_eq!(lists, 79);
                }
                assert!(loaded.is_err() || look.stats().1 > 0, "nothing was guessed");
                helped.reset();
            }
            alone.reset();
        }
        // The same for the most likely tokens.
        let mut history = prompt.clone();
        let logits = alone.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        history.push(argmax(&logits));
        helped.prefill_batch(&prompt, 0, true).unwrap();
        let mut look = Lookahead::new(6, false);
        while history.len() < 100 {
            look.advance(&mut helped, &history).unwrap();
            let pos = history.len() - 1;
            let logits = alone.forward_token(history[pos], pos).unwrap();
            assert_eq!(look.greedy(), argmax(logits), "at {pos}");
            history.push(look.greedy());
        }
    }

    /// The place of a prompt among others follows from how many prompts came before it, not
    /// from what was written meanwhile.
    #[test]
    fn steps_of_an_answer_are_no_prompts() {
        let bytes = crate::fixtures::muse_glimmer_small_gguf_bytes();
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let cfg = MuseGlimmerConfig::from_gguf(&gguf).unwrap();
        let layers = cfg.n_layer;
        let Ok(mut runner) = MuseGlimmerGpuRunner::new(gguf, cfg, 128, layers, None) else {
            eprintln!("skipped: no GPU");
            return;
        };
        let prompt: Vec<u32> = (0..60).map(|i| 6 + i * 13 % 50).collect();
        runner.prefill_batch(&prompt[..40], 0, true).unwrap();
        let first = runner.prompt.0;
        for pos in 40..50 {
            // Only the first token was right.
            let look = runner.speculate(&prompt[pos..pos + 4], Need::Greedy);
            assert_eq!(look.unwrap().greedy.len(), 4);
            runner.rewind(pos + 1).unwrap();
        }
        assert_eq!(runner.prompt.0, first);
        runner.prefill_batch(&prompt[..30], 50, true).unwrap();
        assert_eq!(runner.prompt.0, first + 1);
    }

    /// The answer to a prompt, with the bits of all logits.
    fn answer(runner: &mut MuseGlimmerGpuRunner, prompt: &[u32]) -> (Vec<u32>, Vec<u32>) {
        runner.reset();
        let logits = runner.prefill_batch(prompt, 0, true).unwrap().unwrap();
        let mut look = Lookahead::new(6, true);
        let mut history = prompt.to_vec();
        history.push(argmax(&logits));
        let mut bits: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();
        while history.len() < prompt.len() + 40 {
            look.advance(runner, &history).unwrap();
            bits.extend(look.logits(runner).iter().map(|v| v.to_bits()));
            history.push(look.greedy());
        }
        (history, bits)
    }

    /// Sequences that share their passes get the same answers as alone, to the last bit.
    #[test]
    fn sequences_do_not_change_each_other() {
        const SLOTS: usize = 4;
        let small = crate::fixtures::muse_glimmer_small_gguf_bytes();
        let quantized = crate::fixtures::muse_glimmer_quantized_gguf_bytes();
        for (bytes, ty) in [(small, GgmlType::F32), (quantized, GgmlType::Q8_0)] {
            let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
            for (kv_type, guesses) in [
                (KvCacheType::F16, false),
                (KvCacheType::F16, true),
                (KvCacheType::Int8, true),
            ] {
                let cfg = MuseGlimmerConfig::from_gguf(&gguf).unwrap();
                let shape = [cfg.n_embd, 16, cfg.n_vocab, 96];
                let layers = cfg.n_layer;
                let shared = MuseGlimmerGpuShared::new_with_kv_type(
                    Arc::clone(&gguf),
                    cfg,
                    240,
                    SLOTS,
                    layers,
                    DEFAULT_MUSE_VRAM_BUDGET_MIB,
                    kv_type,
                );
                let Ok(shared) = shared else {
                    eprintln!("skipped: no GPU");
                    return;
                };
                let mut runners = [(); SLOTS].map(|()| shared.create_runner().unwrap());
                if guesses {
                    let draft = gpu_draft::tests::random_model(shape, [2, 5], false, ty);
                    let draft = DraftFile::new(draft).unwrap();
                    let runners = runners.iter_mut().collect();
                    MuseGlimmerGpuRunner::load_draft(runners, draft).unwrap();
                }
                let prompts = [20, 150, 5, 70].map(|length| -> Vec<u32> {
                    (0..length).map(|i| 6 + (i * 13 + length) % 50).collect()
                });
                let alone: Vec<_> = runners
                    .iter_mut()
                    .zip(&prompts)
                    .map(|(runner, prompt)| answer(runner, prompt))
                    .collect();
                assert_eq!(shared.rounds.most.load(Ordering::Relaxed), 1);
                let together: Vec<_> = std::thread::scope(|scope| {
                    let answers: Vec<_> = runners
                        .iter_mut()
                        .zip(&prompts)
                        .map(|(runner, prompt)| scope.spawn(|| answer(runner, prompt)))
                        .collect();
                    answers.into_iter().map(|a| a.join().unwrap()).collect()
                });
                let what = format!("{ty:?}, {kv_type:?}, guesses {guesses}");
                for (slot, (alone, together)) in alone.iter().zip(&together).enumerate() {
                    assert_eq!(alone.0, together.0, "{what}, slot {slot}");
                    assert!(alone.1 == together.1, "{what}, slot {slot}: logits differ");
                }
                let most = shared.rounds.most.load(Ordering::Relaxed);
                assert_eq!(most, SLOTS, "{what}: not all slots shared a pass");
                eprintln!("{what}: {:?}", shared.room());
            }
        }
    }

    #[test]
    fn passes_of_a_few_tokens() {
        for bytes in [
            crate::fixtures::muse_glimmer_small_gguf_bytes(),
            crate::fixtures::muse_glimmer_quantized_gguf_bytes(),
        ] {
            check_passes(GgufFile::from_bytes(bytes).unwrap(), 256, [11, 200]);
        }
    }

    #[test]
    #[ignore = "needs the model, MODEL=path"]
    fn passes_of_a_few_tokens_in_a_real_model() {
        let path = std::env::var("MODEL").unwrap();
        check_passes(GgufFile::open(path).unwrap(), 4096, [301, 2600]);
    }

    #[test]
    #[ignore = "a measurement, needs the models, MODEL=path DRAFT=path"]
    fn guesses_of_a_real_model() {
        let open = |name: &str| GgufFile::open(std::env::var(name).unwrap()).unwrap();
        let gguf = Arc::new(open("MODEL"));
        let cfg = MuseGlimmerConfig::from_gguf(&gguf).unwrap();
        let layers = cfg.n_layer;
        let mut runner = MuseGlimmerGpuRunner::new(gguf, cfg, 2048, layers, None).unwrap();
        let draft = DraftFile::new(open("DRAFT")).unwrap();
        MuseGlimmerGpuRunner::load_draft(vec![&mut runner], draft).unwrap();
        let tokens: Vec<u32> = (0..600).map(|i| 1000 + i * 7919 % 50_000).collect();
        runner.prefill_batch(&tokens, 0, true).unwrap();
        for count in 1..FEW {
            let mut times: Vec<f64> = (0..15)
                .map(|_| {
                    let begin = Instant::now();
                    assert_eq!(runner.guess(1000, count, None).unwrap().len(), count);
                    begin.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            eprintln!("{count} guesses: {:.1} ms", times[7]);
        }
        for count in 1..=FEW {
            let mut times: Vec<f64> = (0..15)
                .map(|_| {
                    runner.rewind(600).unwrap();
                    let begin = Instant::now();
                    let greedy = rounds::Wanted::Greedy;
                    runner.pass(&tokens[..count], 600, count, greedy).unwrap();
                    begin.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            eprintln!("{count} tokens for both models: {:.1} ms", times[7]);
        }
    }

    /// Checks that a token gets the same logits whatever others are in its pass, before
    /// and after the windows are full, and prints how long the passes take.
    fn check_passes(gguf: GgufFile, capacity: usize, starts: [usize; 2]) {
        let gguf = Arc::new(gguf);
        let cfg = MuseGlimmerConfig::from_gguf(&gguf).unwrap();
        let (layers, n_vocab) = (cfg.n_layer, cfg.n_vocab);
        let Ok(mut runner) = MuseGlimmerGpuRunner::new(gguf, cfg, capacity, layers, None) else {
            eprintln!("skipped: no GPU");
            return;
        };
        let words = n_vocab as u32 / 4;
        let tokens = (0..capacity as u32).map(|i| words / 4 + i * 7919 % words);
        let tokens: Vec<u32> = tokens.collect();
        for start in starts {
            runner.reset();
            runner.prefill_batch(&tokens[..start], 0, true).unwrap();
            let mut pass = |tokens: &[u32], after: usize| {
                runner.rewind(start + after).unwrap();
                let wanted = rounds::Wanted::Logits;
                let pass = runner.pass(tokens, start + after, tokens.len(), wanted);
                let (_, found) = pass.unwrap().expect("the kernels fit the model");
                found.floats().unwrap()
            };
            let few = &tokens[start..start + FEW];
            let alone: Vec<Vec<f32>> = (0..FEW).map(|i| pass(&few[i..=i], i)).collect();
            for count in 1..=FEW {
                let together = pass(&few[..count], 0);
                for (token, logits) in together.chunks_exact(n_vocab).enumerate() {
                    let differ = logits.iter().zip(&alone[token]);
                    let differ = differ.filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(differ, 0, "token {token} of {count} from {start} on");
                }
                let mut times: Vec<f64> = (0..15)
                    .map(|_| {
                        let begin = Instant::now();
                        pass(&few[..count], 0);
                        begin.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                times.sort_by(f64::total_cmp);
                eprintln!("{count} tokens at {start}: {:.1} ms", times[7]);
            }
            for count in [16, 32, 64, 128, 256] {
                if start + count > capacity || count > runner.prompt_chunk() {
                    break;
                }
                let mut times: Vec<f64> = (0..5)
                    .map(|_| {
                        runner.rewind(start).unwrap();
                        let begin = Instant::now();
                        let tokens = &tokens[start..start + count];
                        runner.prefill_batch(tokens, start, true).unwrap();
                        begin.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                times.sort_by(f64::total_cmp);
                eprintln!("{count} tokens at {start} of a prompt: {:.1} ms", times[2]);
            }
        }
    }
}
