//! One to many tokens of the Muse-Glimmer model per pass over the layers.
//!
//! A single token needs every weight once, so the GPU spends its time on loading them.
//! Here, all tokens of a pass share that work: those of a prompt, or the last token and
//! guesses of what follows it. All sequences share one set of buffers and take turns.
//!
//! In passes of up to [`FEW`] tokens, the results of a token do not depend on the others,
//! to the last bit. So guesses change nothing but the time.

use super::*;
use crate::gpu_context::InFlight;
use crate::gpu_draft::{DraftCache, DraftModel};
use crate::gpu_gemm;
use crate::gpu_layers::{
    gated, norm, shader, steps_module, Matrix, Products, Region, Regions, SharedAttention,
    StepParams, Steps, FEW_TO,
};
use crate::gpu_layers::{ATTENTION, ATTENTION_I8};

/// Tokens per pass.
pub(super) const TOKENS: usize = 256;
/// Tokens per pass if there is no memory for more, or the window is short.
pub(super) const FEWEST_TOKENS: usize = 64;
/// Most tokens of a pass that gives the logits of all of them.
pub(super) use crate::gpu_layers::FEW;
/// Upper bound for the operations of a layer, and of what follows the last one.
const OPS_PER_LAYER: usize = 24;
const LAST_OPS: usize = 4;
/// Layers per command buffer in passes with few tokens.
const FEW_LAYERS: usize = 4;

/// Matrices that get the same vectors may share a buffer, so their results follow each
/// other for every token.
#[derive(Clone, Copy)]
struct Places {
    x: Region,
    h: Region,
    /// In the order of [`ATTN_INPUTS`].
    attn_in: Region,
    attn: Region,
    proj: Region,
    /// The gates, then what they let through.
    ffn_in: Region,
    /// Of up to [`FEW`] tokens, if the output matrix is on the GPU.
    logits: Region,
    /// For the attention of so many.
    parts: Region,
}

/// Sizes of the vectors for the attention.
fn attn_inputs(cfg: &MuseGlimmerConfig) -> [usize; 4] {
    [cfg.kv_dim(), cfg.q_dim(), cfg.kv_dim(), cfg.q_dim()]
}

/// The regions for passes of `tokens`, and how many bytes they take.
fn places(cfg: &MuseGlimmerConfig, tokens: usize, full_gpu: bool) -> (Places, u64) {
    let mut regions = Regions::default();
    let part_floats = SharedAttention::part_floats(cfg.head_dim, cfg.n_head);
    let places = Places {
        x: regions.add(cfg.n_embd, tokens),
        h: regions.add(cfg.n_embd, tokens),
        attn_in: regions.add(attn_inputs(cfg).iter().sum(), tokens),
        attn: regions.add(cfg.q_dim(), tokens),
        proj: regions.add(cfg.n_embd, tokens),
        ffn_in: regions.add(2 * cfg.n_ff, tokens),
        logits: regions.add(cfg.n_vocab, if full_gpu { FEW } else { 0 }),
        parts: regions.add(part_floats, FEW_TO),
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
    /// The logits, or the hidden states for the layers on the processor.
    results: wgpu::Buffer,
    /// For copies of hidden states to the draft model.
    to_draft: Option<wgpu::BindGroup>,
    in_flight: InFlight,
}

impl MatrixKind {
    fn ggml_type(self) -> GgmlType {
        match self {
            Self::F32 => GgmlType::F32,
            Self::Iq4Xs => GgmlType::IQ4_XS,
            Self::Q5K => GgmlType::Q5_K,
            Self::Q6K => GgmlType::Q6_K,
        }
    }
}

impl GpuMatrix {
    fn matrix(&self) -> Matrix {
        Matrix {
            ty: self.kind.ggml_type(),
            rows: self.rows,
            cols: self.cols,
            row_bytes: self.row_bytes,
            first: 0,
        }
    }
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
            FEW * cfg.n_vocab
        } else {
            tokens * cfg.n_embd
        };
        let results = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("muse-prompt-results"),
            size: (results * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let ops = (shared.gpu_layers * OPS_PER_LAYER + LAST_OPS) as u64;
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
            save: step("save"),
            products: Products::new(layout),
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

    /// Run the tokens with the normalised embeddings `x` from position `start` on
    /// through all layers. [`Self::results`] then gives the logits after the last
    /// `logits` of them, or all hidden states if there are layers on the processor. A
    /// draft model gets to know the tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &mut self,
        shared: &MuseGlimmerGpuShared,
        caches: &[wgpu::BindGroup],
        capacity: usize,
        x: &[f32],
        start: usize,
        logits: usize,
        mut draft: Option<(&mut DraftModel, &mut DraftCache)>,
    ) -> Result<(), EngineError> {
        let (cfg, device, queue) = (&shared.cfg, &shared.device, &shared.queue);
        let tokens = x.len() / cfg.n_embd;
        for matrix in shared.layers.iter().flat_map(GpuLayer::matrices) {
            let products = &mut self.kernels.products;
            products.prepare(device, &matrix.matrix(), tokens);
        }
        if let Some(head) = shared.head.as_ref().filter(|_| logits > 0) {
            let products = &mut self.kernels.products;
            products.prepare(device, &head.matrix(), logits);
        }
        if let Some((model, _)) = draft.as_ref().filter(|_| self.to_draft.is_none()) {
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
        let at = self.places.x.byte();
        queue.write_buffer(&self.scratch, at, bytemuck::cast_slice(x));
        let ops = shared.gpu_layers * OPS_PER_LAYER + LAST_OPS;
        let mut params = ParamWriter::new(Vec::new(), shared.uniform_stride, ops);
        let mut sent = 0;
        // One layer per command buffer, so that a slow GPU stays far from the time limit
        // of the operating system.
        let together = if tokens <= FEW { FEW_LAYERS } else { 1 };
        for first in (0..shared.gpu_layers).step_by(together) {
            let end = (first + together).min(shared.gpu_layers);
            let label = Some("muse-prompt");
            let descriptor = wgpu::CommandEncoderDescriptor { label };
            let mut encoder = device.create_command_encoder(&descriptor);
            let mut steps = Steps {
                pass: encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default()),
                params: &mut params,
                tokens,
            };
            for index in first..end {
                if let Some((model, _)) = &draft {
                    self.encode_features(&mut steps, model, index)?;
                }
                let rows = muse_glimmer_gpu_kv_rows(cfg, index, capacity);
                self.encode_layer(&mut steps, shared, index, &caches[index], start, rows)?;
            }
            let last = end == shared.gpu_layers;
            if last && logits > 0 {
                steps.tokens = logits;
                self.encode_logits(&mut steps, shared, tokens - logits)?;
            }
            drop(steps);
            if let Some((model, cache)) = draft.as_mut().filter(|_| last) {
                model.encode_context(&mut encoder, cache, start, tokens)?;
            }
            let (from, floats) = if shared.full_gpu {
                (self.places.logits, logits * cfg.n_vocab)
            } else {
                (self.places.x, x.len())
            };
            if last && floats > 0 {
                let bytes = (floats * 4) as u64;
                encoder.copy_buffer_to_buffer(&self.scratch, from.byte(), &self.results, 0, bytes);
            }
            queue.write_buffer(&self.params, sent as u64, &params.data[sent..]);
            sent = params.data.len();
            self.in_flight
                .push(device, queue.submit(Some(encoder.finish())));
        }
        Ok(())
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

    /// Let a draft model guess what follows the token at position `start`, from the rows
    /// `x` for that token and the masks. [`Self::results`] then gives the output matrix
    /// times the hidden states of the guesses.
    pub(super) fn guess(
        &mut self,
        shared: &MuseGlimmerGpuShared,
        (model, cache): (&mut DraftModel, &mut DraftCache),
        x: &[f32],
        start: usize,
    ) -> Result<(), EngineError> {
        let (cfg, device, queue) = (&shared.cfg, &shared.device, &shared.queue);
        let matrix = shared.head.as_ref().map(GpuMatrix::matrix);
        let matrix = matrix.ok_or_else(|| gpu_err("the output matrix is not on the GPU"))?;
        let guesses = x.len() / cfg.n_embd - 1;
        self.kernels.products.prepare(device, &matrix, guesses);
        let label = Some("muse-draft");
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label });
        let (hidden, from) = model.encode_guesses(&mut encoder, cache, x, start)?;
        let (h, bytes) = (self.places.h, (guesses * cfg.n_embd * 4) as u64);
        encoder.copy_buffer_to_buffer(hidden, from.byte(), &self.scratch, h.byte(), bytes);
        let mut params = ParamWriter::new(Vec::new(), shared.uniform_stride, 1);
        let mut steps = Steps {
            pass: encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default()),
            params: &mut params,
            tokens: guesses,
        };
        let bindings = self.head.as_ref().ok_or_else(|| gpu_err("no bindings"))?;
        let products = &self.kernels.products;
        steps.multiply(products, (&matrix, bindings), h, self.places.logits)?;
        drop(steps);
        let (from, bytes) = (self.places.logits, (guesses * cfg.n_vocab * 4) as u64);
        encoder.copy_buffer_to_buffer(&self.scratch, from.byte(), &self.results, 0, bytes);
        queue.write_buffer(&self.params, 0, &params.data);
        self.in_flight
            .push(device, queue.submit(Some(encoder.finish())));
        Ok(())
    }

    /// The first `floats` that the last pass has left for the processor.
    pub(super) fn results(
        &self,
        shared: &MuseGlimmerGpuShared,
        floats: usize,
    ) -> Result<Vec<f32>, EngineError> {
        read_floats(&shared.device, &self.results, floats)
    }

    fn encode_layer<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        shared: &'a MuseGlimmerGpuShared,
        index: usize,
        cache: &'a wgpu::BindGroup,
        start: usize,
        rows: usize,
    ) -> Result<(), EngineError> {
        let (cfg, kernels, plain, at) = (&shared.cfg, &self.kernels, &self.plain, &self.places);
        let layer = &shared.layers[index];
        let (heads, kv_heads) = (cfg.n_head, cfg.n_head_kv);
        let mut from = 0;
        let [v, q, k, gate] = attn_inputs(cfg).map(|floats| {
            let region = at.attn_in.after(from);
            from += floats;
            region
        });
        let mut matrices = layer.matrices().zip(&self.weights[index]);

        let input = norm(at.x, layer.attn_norm, at.h, cfg.n_embd, cfg.rms_eps);
        steps.run(&kernels.norm, plain, &input, 1)?;
        let places = [v, q, k, gate];
        for (first, _) in &layer.attn_in {
            let matrix = matrices.next().expect("a matrix per input");
            steps.multiply(
                &kernels.products,
                (&matrix.0.matrix(), matrix.1),
                at.h,
                places[*first],
            )?;
        }
        for (a, gains, count) in [(q, layer.q_norm, heads), (k, layer.k_norm, kv_heads)] {
            let per_head = StepParams {
                vectors: count as u32,
                ..norm(a, gains, a, cfg.head_dim, cfg.rms_eps)
            };
            steps.run(&kernels.norm, plain, &per_head, count)?;
            if layer.sliding {
                let rotation = StepParams {
                    b: shared.aux_layout.inv_freq / 4,
                    start: start as u32,
                    ..per_head
                };
                let groups = (count * cfg.head_dim).div_ceil(256);
                steps.run(&kernels.rope, plain, &rotation, groups)?;
            }
        }
        let kv_dim = cfg.kv_dim();
        if shared.kv_type == KvCacheType::Int8 {
            let store = StepParams {
                start: start as u32,
                span: rows as u32,
                vectors: (cfg.head_dim / 4) as u32,
                ..gated(k, v, k, kv_dim)
            };
            steps.dispatch(
                &kernels.store,
                cache,
                &store,
                (cfg.n_head_kv as u32, steps.tokens as u32, 1),
            )?;
        } else {
            let store = StepParams {
                start: start as u32,
                span: rows as u32,
                ..gated(k, v, k, kv_dim)
            };
            steps.run(&kernels.store, cache, &store, kv_dim.div_ceil(256))?;
        }
        self.encode_attention(
            steps,
            shared,
            cache,
            layer.sliding,
            [q, at.attn],
            start,
            rows,
        )?;

        let q_dim = cfg.q_dim();
        let output = gated(at.attn, gate, at.attn, q_dim);
        steps.run(&kernels.sigmoid_gate, plain, &output, q_dim.div_ceil(256))?;
        let matrix = matrices.next().expect("the output of the attention");
        steps.multiply(
            &kernels.products,
            (&matrix.0.matrix(), matrix.1),
            at.attn,
            at.proj,
        )?;
        let residual = |gains| norm(at.proj, gains, at.x, cfg.n_embd, cfg.post_norm_eps);
        steps.run(&kernels.add_norm, plain, &residual(layer.post_attn), 1)?;

        let input = norm(at.x, layer.ffn_norm, at.h, cfg.n_embd, cfg.rms_eps);
        steps.run(&kernels.norm, plain, &input, 1)?;
        let up = at.ffn_in.after(cfg.n_ff);
        for (_, to) in layer.ffn_in.iter().zip([at.ffn_in, up]) {
            let matrix = matrices.next().expect("a matrix per input");
            steps.multiply(&kernels.products, (&matrix.0.matrix(), matrix.1), at.h, to)?;
        }
        let gates = gated(at.ffn_in, up, at.ffn_in, cfg.n_ff);
        steps.run(&kernels.silu_gate, plain, &gates, cfg.n_ff.div_ceil(256))?;
        let matrix = matrices.next().expect("the output of the MLP");
        steps.multiply(
            &kernels.products,
            (&matrix.0.matrix(), matrix.1),
            at.ffn_in,
            at.proj,
        )?;
        steps.run(&kernels.add_norm, plain, &residual(layer.post_ffw), 1)
    }

    /// From the queries to the results `out`, over caches of `rows` rows.
    #[allow(clippy::too_many_arguments)]
    fn encode_attention<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        shared: &MuseGlimmerGpuShared,
        cache: &'a wgpu::BindGroup,
        sliding: bool,
        [q, out]: [Region; 2],
        start: usize,
        rows: usize,
    ) -> Result<(), EngineError> {
        let (cfg, kernels, tokens) = (&shared.cfg, &self.kernels, steps.tokens);
        let window = if sliding {
            cfg.sliding_window
        } else {
            u32::MAX as usize
        };
        let int8 = shared.kv_type == KvCacheType::Int8;
        let attention = AttendParams {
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
            parts: self.places.parts.at,
            span: rows as u32,
            window: window as u32,
            start: start as u32,
            tokens: tokens as u32,
            q_step: q.step,
            out_step: out.step,
            ..Default::default()
        };
        if tokens > FEW_TO {
            let batch = gpu_attention::QUERIES / (cfg.n_head / cfg.n_head_kv);
            let grid = (cfg.n_head_kv as u32, tokens.div_ceil(batch) as u32, 1);
            return steps.dispatch(&kernels.attend, cache, &attention, grid);
        }
        let few = &kernels.attend_few;
        few.encode(steps, cache, cfg.n_head, attention)
    }

    /// The final norm, the output matrix and the scaling of the logits for the tokens of
    /// the pass from `first` on.
    fn encode_logits<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        shared: &'a MuseGlimmerGpuShared,
        first: usize,
    ) -> Result<(), EngineError> {
        let (cfg, kernels, at) = (&shared.cfg, &self.kernels, &self.places);
        let gains = shared.aux_layout.output_norm;
        let (Some(gains), Some(matrix)) = (gains, shared.head.as_ref().zip(self.head.as_ref()))
        else {
            return Err(gpu_err("the output matrix is not on the GPU"));
        };
        let x = at.x.from_token(first);
        let last = norm(x, gains, at.h, cfg.n_embd, cfg.rms_eps);
        steps.run(&kernels.norm, &self.plain, &last, 1)?;
        steps.multiply(
            &kernels.products,
            (&matrix.0.matrix(), matrix.1),
            at.h,
            at.logits,
        )?;
        let bend = StepParams {
            eps: cfg.logit_scale.unwrap_or(1.0),
            cap: cfg.final_logit_softcap.unwrap_or(0.0),
            ..gated(at.logits, at.logits, at.logits, cfg.n_vocab)
        };
        steps.run(&kernels.bend, &self.plain, &bend, cfg.n_vocab.div_ceil(256))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_draft::{self, DraftFile};
    use crate::lookahead::Lookahead;
    use crate::sampler::argmax;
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
        let shape = [cfg.n_embd, 16, cfg.n_vocab];
        let draft = gpu_draft::tests::random_model(shape, [2, 5], false);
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
                    if look.needs_logits() {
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

    #[test]
    fn passes_of_a_few_tokens() {
        let bytes = crate::fixtures::muse_glimmer_small_gguf_bytes();
        check_passes(GgufFile::from_bytes(bytes).unwrap(), 256, [11, 200]);
    }

    #[test]
    #[ignore = "needs the model, MODEL=path"]
    fn passes_of_a_few_tokens_in_a_real_model() {
        let path = std::env::var("MODEL").unwrap();
        check_passes(GgufFile::open(path).unwrap(), 4096, [301, 2600]);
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
                let pass = runner.pass(tokens, start + after, tokens.len());
                pass.unwrap().expect("the kernels fit the model").1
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
        }
    }
}
