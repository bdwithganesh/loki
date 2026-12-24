//! Prompts of the Muse-Glimmer model: many tokens per pass over the layers.
//!
//! A single token needs every weight once, so the GPU spends its time on loading them.
//! Here, the tokens of a chunk share that work. All sequences share one set of buffers
//! and take turns.

use std::collections::HashMap;

use super::*;
use crate::gpu_context::InFlight;
use crate::gpu_gemm::{self, DenseParams, Division};

/// Tokens per pass.
pub(super) const TOKENS: usize = 256;
/// Tokens per pass if there is no memory for more, or the window is short.
pub(super) const FEWEST_TOKENS: usize = 64;
/// Fewer tokens are as fast one by one.
pub(super) const WORTH_TOKENS: usize = 4;
/// Upper bound for the operations of a layer.
const OPS_PER_LAYER: usize = 24;

/// The products read and write the same buffer.
const MATRIX_BINDINGS: &str = "
@group(0) @binding(1) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> TABLES: array<u32>;
@group(0) @binding(3) var<storage, read> B0: array<vec4<u32>>;
";

/// Parameters of `muse_prompt.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct StepParams {
    a: u32,
    b: u32,
    out: u32,
    n: u32,
    vectors: u32,
    start: u32,
    span: u32,
    eps: f32,
}

/// Where the regions begin, in vec4s. Each holds a vector per token.
#[derive(Clone, Copy)]
struct Regions {
    x: u32,
    h: u32,
    /// In the order of [`ATTN_INPUTS`].
    attn_in: [u32; 4],
    attn: u32,
    proj: u32,
    ffn_gate: u32,
    ffn_up: u32,
}

/// Floats per token of all regions.
fn floats_per_token(cfg: &MuseGlimmerConfig) -> usize {
    3 * cfg.n_embd + 3 * cfg.q_dim() + 2 * cfg.kv_dim() + 2 * cfg.n_ff
}

/// Memory for the prompts of all sequences.
pub(super) fn estimated_bytes(cfg: &MuseGlimmerConfig) -> u64 {
    (TOKENS * floats_per_token(cfg) * 4) as u64
}

struct Kernels {
    matrices: HashMap<(usize, Division), wgpu::ComputePipeline>,
    norm: wgpu::ComputePipeline,
    add_norm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    store: wgpu::ComputePipeline,
    attend: wgpu::ComputePipeline,
    sigmoid_gate: wgpu::ComputePipeline,
    silu_gate: wgpu::ComputePipeline,
}

/// Buffers and kernels for chunks of up to `tokens`.
pub(super) struct PromptPass {
    pub(super) tokens: usize,
    regions: Regions,
    scratch: wgpu::Buffer,
    params: wgpu::Buffer,
    kernels: Kernels,
    plain: wgpu::BindGroup,
    /// Matrices of each layer in [`GpuLayer::matrices`] order.
    weights: Vec<Vec<wgpu::BindGroup>>,
    /// The hidden states for the layers on the processor, if there are any.
    hidden: Option<wgpu::Buffer>,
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

fn division(matrix: &GpuMatrix, rows: usize, tokens: usize) -> Option<Division> {
    // The matrices of a buffer begin at a whole word, and all vectors at a vec4.
    let aligned = rows * matrix.row_bytes % 4 == 0 && rows % 4 == 0 && matrix.cols % 4 == 0;
    let ty = matrix.kind.ggml_type();
    Division::of(ty, (rows, matrix.cols), matrix.row_bytes, tokens).filter(|_| aligned)
}

/// Rows of the matrices that the buffers of a layer consist of, in
/// [`GpuLayer::matrices`] order.
fn parts(cfg: &MuseGlimmerConfig, layer: &GpuLayer) -> Vec<Vec<usize>> {
    let inputs = [cfg.kv_dim(), cfg.q_dim(), cfg.kv_dim(), cfg.q_dim()];
    let mut parts = Vec::new();
    for (first, matrix) in &layer.attn_in {
        let mut rows = 0;
        let own = inputs[*first..].iter().copied().take_while(|own| {
            rows += own;
            rows <= matrix.rows
        });
        parts.push(own.collect());
    }
    parts.push(vec![cfg.n_embd]);
    let fused = layer.ffn_in.len() == 1;
    parts.extend(
        layer
            .ffn_in
            .iter()
            .map(|_| vec![cfg.n_ff; 1 + usize::from(fused)]),
    );
    parts.push(vec![cfg.n_embd]);
    parts
}

impl PromptPass {
    pub(super) fn new(shared: &MuseGlimmerGpuShared, tokens: usize) -> Result<Self, EngineError> {
        let (cfg, device) = (&shared.cfg, &shared.device);
        let group = cfg.n_head / cfg.n_head_kv;
        let limits = device.limits();
        let mut divisions = Vec::new();
        for layer in &shared.layers {
            for (matrix, rows) in layer.matrices().zip(parts(cfg, layer)) {
                for rows in rows {
                    divisions.push((matrix.kind, division(matrix, rows, tokens)));
                }
            }
        }
        // A ring keeps the window of the first token while the last one is stored.
        let fits = tokens <= cfg.ring_margin() + 1
            && gpu_attention::fits(cfg.head_dim, group)
            && cfg.rope_dim == cfg.head_dim
            && divisions.iter().all(|(_, division)| division.is_some())
            && limits.max_compute_workgroup_storage_size >= gpu_gemm::WORKGROUP_BYTES;
        if !fits {
            return Err(gpu_err("the kernels for prompts do not fit the model"));
        }

        let mut at = 0;
        let mut region = |floats: usize| {
            let begin = at;
            at += (tokens * floats / 4) as u32;
            begin
        };
        let (hidden, q_dim, kv_dim) = (cfg.n_embd, cfg.q_dim(), cfg.kv_dim());
        let regions = Regions {
            x: region(hidden),
            h: region(hidden),
            attn_in: [region(kv_dim), region(q_dim), region(kv_dim), region(q_dim)],
            attn: region(q_dim),
            proj: region(hidden),
            ffn_gate: region(cfg.n_ff),
            ffn_up: region(cfg.n_ff),
        };
        let resize = Resize::begin(device, &shared.queue);
        let bytes = (tokens * floats_per_token(cfg) * 4) as u64;
        let scratch = resize.allocate("muse-prompt", bytes, Placement::Vram)?;
        drop(resize);
        let hidden = (!shared.full_gpu).then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("muse-prompt-hidden"),
                size: (tokens * cfg.n_embd * 4) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let ops = (shared.gpu_layers * OPS_PER_LAYER) as u64;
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
        let module = |source: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("muse-prompt"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let mut matrices = HashMap::new();
        for (kind, division) in divisions {
            let division: Division = division.expect("checked above");
            for division in division.variants() {
                matrices.entry((kind.index(), division)).or_insert_with(|| {
                    let weights = gpu_gemm::kind(kind.ggml_type()).expect("has a division");
                    let source = division.source(weights, MATRIX_BINDINGS);
                    let module = module(&source.replace("Y[", "X["));
                    make_pipeline(device, &layout, "muse-prompt-matrix", &module, "dense")
                });
            }
        }
        let attention = gpu_attention::source(
            cfg.head_dim,
            group,
            gpu_attention::QUERIES / group,
            ATTENTION_BINDINGS,
        );
        let steps = module(include_str!("../../shaders/muse_prompt.wgsl"));
        let step = |entry: &str| make_pipeline(device, &layout, entry, &steps, entry);
        let kernels = Kernels {
            matrices,
            norm: step("norm"),
            add_norm: step("add_norm"),
            rope: step("rope"),
            store: step("store"),
            attend: make_pipeline(device, &layout, "attend", &module(&attention), "attend"),
            sigmoid_gate: step("sigmoid_gate"),
            silu_gate: step("silu_gate"),
        };
        let bindings = |weights: &wgpu::Buffer| {
            let (aux, kv) = (&shared.aux, &shared.dummy_kv);
            make_bind_group(
                device,
                &shared.layout,
                "muse-prompt",
                &params,
                &scratch,
                aux,
                weights,
                kv,
            )
        };
        let plain = bindings(&shared.dummy_weight);
        let weights = shared
            .layers
            .iter()
            .map(|layer| layer.matrices().map(|m| bindings(&m.buffer)).collect())
            .collect();
        Ok(Self {
            tokens,
            regions,
            plain,
            weights,
            hidden,
            scratch,
            params,
            kernels,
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
            make_bind_group(
                &shared.device,
                &shared.layout,
                "muse-prompt-kv",
                &self.params,
                &self.scratch,
                &shared.aux,
                &shared.dummy_weight,
                kv,
            )
        };
        kv_layers.iter().map(bindings).collect()
    }

    /// Run the tokens with the normalised embeddings `x` from position `start` on
    /// through all layers. `finish` adds what follows the last one, given the buffer
    /// and the place in it of the last hidden state.
    pub(super) fn run(
        &mut self,
        shared: &MuseGlimmerGpuShared,
        caches: &[wgpu::BindGroup],
        capacity: usize,
        x: &[f32],
        start: usize,
        finish: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer, u64) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let (cfg, device, queue) = (&shared.cfg, &shared.device, &shared.queue);
        let tokens = x.len() / cfg.n_embd;
        let at = u64::from(self.regions.x) * 16;
        queue.write_buffer(&self.scratch, at, bytemuck::cast_slice(x));
        let ops = shared.gpu_layers * OPS_PER_LAYER;
        let mut params = ParamWriter::new(Vec::new(), shared.uniform_stride, ops);
        let mut sent = 0;
        let mut finish = Some(finish);
        for (index, layer) in shared.layers.iter().enumerate() {
            let label = Some("muse-prompt");
            let descriptor = wgpu::CommandEncoderDescriptor { label };
            let mut encoder = device.create_command_encoder(&descriptor);
            let mut steps = Steps {
                pass: encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default()),
                params: &mut params,
                tokens,
            };
            let rows = muse_glimmer_gpu_kv_rows(cfg, index, capacity);
            self.encode_layer(
                &mut steps,
                shared,
                layer,
                index,
                &caches[index],
                start,
                rows,
            )?;
            drop(steps);
            if index + 1 == shared.gpu_layers {
                let last = at + ((tokens - 1) * cfg.n_embd * 4) as u64;
                if let Some(finish) = finish.take() {
                    finish(&mut encoder, &self.scratch, last)?;
                }
                if let Some(hidden) = &self.hidden {
                    let bytes = std::mem::size_of_val(x) as u64;
                    encoder.copy_buffer_to_buffer(&self.scratch, at, hidden, 0, bytes);
                }
            }
            queue.write_buffer(&self.params, sent as u64, &params.data[sent..]);
            sent = params.data.len();
            // One layer per command buffer, so that a slow GPU stays far from the time
            // limit of the operating system.
            self.in_flight
                .push(device, queue.submit(Some(encoder.finish())));
        }
        Ok(())
    }

    /// The hidden states `[token][n_embd]` of the `tokens` that ran last.
    pub(super) fn read_hidden(
        &self,
        shared: &MuseGlimmerGpuShared,
        tokens: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let hidden = self.hidden.as_ref();
        let hidden = hidden.ok_or_else(|| gpu_err("all layers are on the GPU"))?;
        map_readback_f32(&shared.device, hidden, tokens * shared.cfg.n_embd)
    }

    fn encode_layer<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        shared: &'a MuseGlimmerGpuShared,
        layer: &'a GpuLayer,
        index: usize,
        cache: &'a wgpu::BindGroup,
        start: usize,
        rows: usize,
    ) -> Result<(), EngineError> {
        let (cfg, kernels, plain, at) = (&shared.cfg, &self.kernels, &self.plain, &self.regions);
        let quads = |floats: usize| (floats / 4) as u32;
        let (heads, kv_heads, head) = (cfg.n_head, cfg.n_head_kv, quads(cfg.head_dim));
        let [v, q, k, gate] = at.attn_in;
        let norm = |a: u32, gains: u32, out: u32, eps: f32| StepParams {
            a,
            b: gains / 4,
            out,
            n: quads(cfg.n_embd),
            vectors: 1,
            eps,
            ..Default::default()
        };
        let mut matrices = layer
            .matrices()
            .zip(&self.weights[index])
            .zip(parts(cfg, layer));

        let input = norm(at.x, layer.attn_norm, at.h, cfg.rms_eps);
        steps.run(&kernels.norm, plain, &input, 1)?;
        for (first, _) in &layer.attn_in {
            let matrix = matrices.next().expect("a matrix per input");
            steps.multiply(kernels, matrix, at.h, &at.attn_in[*first..])?;
        }
        for (a, gains, count) in [(q, layer.q_norm, heads), (k, layer.k_norm, kv_heads)] {
            let per_head = StepParams {
                n: head,
                vectors: count as u32,
                ..norm(a, gains, a, cfg.rms_eps)
            };
            steps.run(&kernels.norm, plain, &per_head, count)?;
            if layer.sliding {
                let rotation = StepParams {
                    b: shared.aux_layout.inv_freq / 4,
                    start: start as u32,
                    ..per_head
                };
                let vec4s = count * head as usize;
                steps.run(&kernels.rope, plain, &rotation, vec4s.div_ceil(64))?;
            }
        }
        let rows_of_cache = StepParams {
            a: k,
            b: v,
            n: quads(cfg.kv_dim()),
            start: start as u32,
            span: rows as u32,
            ..Default::default()
        };
        let groups = (rows_of_cache.n as usize).div_ceil(64);
        steps.run(&kernels.store, cache, &rows_of_cache, groups)?;
        let attention = AttendParams {
            q,
            out: at.attn,
            keys: 0,
            values: quads(cfg.kv_dim()),
            kv_heads: kv_heads as u32,
            kv_step: 2 * quads(cfg.kv_dim()),
            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            parts: 0,
            span: rows as u32,
            window: if layer.sliding {
                cfg.sliding_window as u32
            } else {
                u32::MAX
            },
            start: start as u32,
            tokens: steps.tokens as u32,
        };
        let batch = gpu_attention::QUERIES / (heads / kv_heads);
        let grid = (kv_heads as u32, steps.tokens.div_ceil(batch) as u32, 1);
        steps.dispatch(&kernels.attend, cache, &attention, grid)?;

        let gated = |a: u32, b: u32, out: u32, floats: usize| StepParams {
            a,
            b,
            out,
            n: quads(floats),
            ..Default::default()
        };
        let q_dim = cfg.q_dim();
        let output = gated(at.attn, gate, at.attn, q_dim);
        steps.run(&kernels.sigmoid_gate, plain, &output, q_dim.div_ceil(256))?;
        let matrix = matrices.next().expect("the output of the attention");
        steps.multiply(kernels, matrix, at.attn, &[at.proj])?;
        let residual = norm(at.proj, layer.post_attn, at.x, cfg.post_norm_eps);
        steps.run(&kernels.add_norm, plain, &residual, 1)?;

        let input = norm(at.x, layer.ffn_norm, at.h, cfg.rms_eps);
        steps.run(&kernels.norm, plain, &input, 1)?;
        let outputs = [at.ffn_gate, at.ffn_up];
        for first in 0..layer.ffn_in.len() {
            let matrix = matrices.next().expect("a matrix per input");
            steps.multiply(kernels, matrix, at.h, &outputs[first..])?;
        }
        let gates = gated(at.ffn_gate, at.ffn_up, at.ffn_gate, cfg.n_ff);
        steps.run(&kernels.silu_gate, plain, &gates, cfg.n_ff.div_ceil(256))?;
        let matrix = matrices.next().expect("the output of the MLP");
        steps.multiply(kernels, matrix, at.ffn_gate, &[at.proj])?;
        let residual = norm(at.proj, layer.post_ffw, at.x, cfg.post_norm_eps);
        steps.run(&kernels.add_norm, plain, &residual, 1)
    }
}

/// Records the operations of a layer.
struct Steps<'a, 'p> {
    pass: wgpu::ComputePass<'a>,
    params: &'p mut ParamWriter,
    tokens: usize,
}

impl<'a> Steps<'a, '_> {
    fn dispatch<T: Pod>(
        &mut self,
        kernel: &'a wgpu::ComputePipeline,
        bindings: &'a wgpu::BindGroup,
        params: &T,
        (x, y, z): (u32, u32, u32),
    ) -> Result<(), EngineError> {
        let params = self.params.push(params)?;
        self.pass.set_pipeline(kernel);
        self.pass.set_bind_group(0, bindings, &[params]);
        self.pass.dispatch_workgroups(x, y, z);
        Ok(())
    }

    /// A kernel of `muse_prompt.wgsl` with `groups` workgroups per token.
    fn run(
        &mut self,
        kernel: &'a wgpu::ComputePipeline,
        bindings: &'a wgpu::BindGroup,
        params: &StepParams,
        groups: usize,
    ) -> Result<(), EngineError> {
        let grid = (groups as u32, self.tokens as u32, 1);
        self.dispatch(kernel, bindings, params, grid)
    }

    /// The matrices in a buffer, given by their rows, times the vectors at `from`.
    fn multiply(
        &mut self,
        kernels: &'a Kernels,
        ((matrix, bindings), parts): ((&GpuMatrix, &'a wgpu::BindGroup), Vec<usize>),
        from: u32,
        to: &[u32],
    ) -> Result<(), EngineError> {
        let mut first = 0;
        for (rows, to) in parts.into_iter().zip(to) {
            let division =
                division(matrix, rows, self.tokens).expect("checked when the kernels were made");
            let params = DenseParams {
                rows: rows as u32,
                cols: matrix.cols as u32,
                weights: (first * matrix.row_bytes / 4) as u32,
                x: from * 4,
                y: to * 4,
                x_step: matrix.cols as u32,
                y_step: rows as u32,
                tokens: self.tokens as u32,
                head_words: 0,
                padding: [0; 3],
            };
            let kernel = &kernels.matrices[&(matrix.kind.index(), division)];
            let grid = division.grid(self.tokens, rows, 1);
            self.dispatch(kernel, bindings, &params, grid)?;
            first += rows;
        }
        Ok(())
    }
}
