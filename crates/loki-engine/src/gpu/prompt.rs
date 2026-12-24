//! Long prompts of the standard models on the GPU.
//!
//! The tokens of a prompt go through the layers together, hundreds at a time. That
//! way 16 of them share each weight, once it is loaded and decoded, and the attention
//! reads each key and value once for up to 16 queries.

use std::num::NonZeroU64;

use bytemuck::Pod;

use super::{
    div_ceil, push_batch_params, BatchState, Compiler, CopyLastParams, EmbedParams, GpuShared,
    KvParams, MatvecParams, NormParams, Pipeline, ResNormParams, RopeBatchParams, NO_BIAS, WG,
};
use crate::config::KvCacheType;
use crate::gpu_attention::{self, AttendParams, QUERIES};
use crate::gpu_context::{InFlight, Placement, Resize};
use crate::gpu_gemm::{self, Groups};
use crate::EngineError;

/// Most tokens that go through the layers together.
pub(super) const MOST_TOKENS: usize = 512;
/// Chunks worth a try when there is no memory for more.
const FEWEST_TOKENS: usize = 128;
/// Prompts of fewer tokens are left to the kernels for short batches.
pub(super) const WORTH_TOKENS: usize = 24;
/// Products after which a command buffer ends: a few milliseconds on a fast GPU, and
/// on a slow one still far from the time limit of the operating system.
const PRODUCTS_PER_SUBMIT: u64 = 1 << 34;

pub(super) struct PromptPipelines {
    /// For each kind of weights, for few and for many rows.
    matrix: Vec<[Pipeline; 2]>,
    gate: Pipeline,
    attend: Pipeline,
    /// Tokens per workgroup of `attend`.
    batch: usize,
}

/// Workgroups for a number of tokens.
#[derive(Clone, Copy)]
enum Grid {
    /// That many for each token, in a row.
    PerToken(u32),
    /// The columns of the grid; the rows are the tokens.
    TokenRows(u32),
    /// Rows of a matrix; the columns are blocks of tokens.
    Matrix(usize, Groups),
    /// Key/value heads, and tokens per workgroup.
    Attention(u32, usize),
    Fixed(u32),
}

impl Grid {
    fn of(self, tokens: usize) -> (u32, u32) {
        let rows = tokens as u32;
        match self {
            Self::PerToken(each) => (each * rows, 1),
            Self::TokenRows(columns) => (columns, rows),
            Self::Matrix(rows, groups) => {
                let (tokens, rows, _) = groups.grid(tokens, rows, 1);
                (tokens, rows)
            }
            Self::Attention(heads, batch) => (heads, div_ceil(tokens, batch)),
            Self::Fixed(columns) => (columns, 1),
        }
    }
}

#[derive(Clone, Copy)]
enum Kernel {
    Embed,
    /// With the index of the kind of weights.
    Matrix(usize, Groups),
    Gate,
    Norm,
    ResNorm,
    Rope,
    Store,
    Attend,
    CopyLast,
}

struct Op {
    kernel: Kernel,
    /// Index into [`LongPrompt::bindings`].
    bindings: usize,
    params: u32,
    grid: Grid,
}

/// What the third and later bindings of an operation are.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bindings {
    Plain,
    Embed,
    CopyLast,
    Weight(usize),
}

/// What the first layer on the GPU starts from.
#[derive(Clone, Copy)]
pub(super) enum Input<'a> {
    Tokens(&'a [u32]),
    /// Results of the layers on the CPU: `[token][n_embd]`.
    Hidden(&'a [f32]),
}

impl Input<'_> {
    pub(super) fn tokens(self, n_embd: usize) -> usize {
        match self {
            Self::Tokens(tokens) => tokens.len(),
            Self::Hidden(states) => states.len() / n_embd,
        }
    }

    /// The first `tokens` ones.
    fn first(self, tokens: usize, n_embd: usize) -> Self {
        match self {
            Self::Tokens(all) => Self::Tokens(&all[..tokens]),
            Self::Hidden(all) => Self::Hidden(&all[..tokens * n_embd]),
        }
    }
}

/// Buffers and operations for the prompt tokens of one pass over all layers.
pub(super) struct LongPrompt {
    pub(super) tokens: usize,
    scratch: wgpu::Buffer,
    /// Where the hidden states are in `scratch`, in bytes.
    hidden: u64,
    state: wgpu::Buffer,
    token_ids: wgpu::Buffer,
    /// Operations of the layers. The first ones include the embedding.
    layers: Vec<Vec<Op>>,
    copy_last: Op,
    bindings: Vec<wgpu::BindGroup>,
    /// Products per token and layer.
    products: u64,
    in_flight: InFlight,
}

/// Where the parts of the scratch buffer begin, in floats.
struct Layout {
    x: u32,
    norm: u32,
    q: u32,
    k: u32,
    v: u32,
    attn: u32,
    /// Result of the attention or of the feed-forward part, to be added to `x`.
    delta: u32,
    gate: u32,
    up: u32,
}

impl GpuShared {
    /// Tokens that go through the layers together if there is memory for them.
    /// `None` if the kernels do not fit the model.
    pub(super) fn long_prompt_tokens(&self) -> Option<usize> {
        let cfg = &self.cfg;
        let limits = self.device.limits();
        let matrix = |rows: usize, cols: usize| rows % 4 == 0 && cols % 64 == 0;
        let (e, ff, o_dim) = (cfg.n_embd, cfg.n_ff, cfg.o_dim());
        let fits = !cfg.is_moe()
            && self.paged.is_none()
            && self.kv_type == KvCacheType::F16
            && cfg.key_len == cfg.value_len
            && cfg.n_head % cfg.n_head_kv == 0
            && gpu_attention::fits(cfg.key_len, cfg.gqa_group())
            && matrix(cfg.q_dim(), e)
            && matrix(cfg.kv_dim(), e)
            && matrix(e, o_dim)
            && matrix(ff, e)
            && matrix(e, ff)
            && self.k_layer_words % 2 == 0
            && self.v_layer_words % 2 == 0
            && limits.max_compute_workgroup_storage_size >= gpu_gemm::WORKGROUP_BYTES;
        fits.then_some(MOST_TOKENS)
    }

    /// Smallest and largest chunk to try to get memory for.
    pub(super) fn long_prompt_range(&self) -> Option<(usize, usize)> {
        Some((FEWEST_TOKENS, self.long_prompt_tokens()?))
    }

    fn prompt_pipelines(&self) -> PromptPipelines {
        let cfg = &self.cfg;
        let matrices = |kind: &str, groups: Groups| {
            gpu_gemm::with_products(
                &[("matrix", kind, "vector")],
                groups,
                include_str!("../shaders/prompt_matrix.wgsl"),
            )
        };
        let kinds = &self.kinds.matvec;
        let batch = QUERIES / cfg.gqa_group();
        let attention = gpu_attention::source(
            cfg.key_len,
            cfg.gqa_group(),
            batch,
            super::ATTENTION_BINDINGS,
        );
        std::thread::scope(|scope| {
            let compiler = Compiler {
                scope,
                device: &self.device,
                layout: &self._batch_layout,
            };
            let pipeline = |source: &str, entry: &str| {
                compiler.entry(&format!("loki-prompt-{entry}"), source, entry)
            };
            PromptPipelines {
                matrix: kinds
                    .iter()
                    .map(|[kind]| {
                        Groups::ALL.map(|groups| pipeline(&matrices(kind, groups), "matrix"))
                    })
                    .collect(),
                gate: pipeline(&matrices(kinds[0][0], Groups::Small), "gate"),
                attend: pipeline(&attention, "attend"),
                batch,
            }
        })
    }

    /// Buffers for chunks of `tokens` of a sequence with the cache `kv`. The last
    /// hidden state of a chunk goes to `act`, the scratch buffer for single tokens.
    pub(super) fn long_prompt(
        &self,
        kv: &wgpu::Buffer,
        act: &wgpu::Buffer,
        tokens: usize,
    ) -> Result<LongPrompt, EngineError> {
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let (q_dim, kv_dim, o_dim, ff) = (cfg.q_dim(), cfg.kv_dim(), cfg.o_dim(), cfg.n_ff);
        let batch = self
            .prompt_pipelines
            .get_or_init(|| self.prompt_pipelines())
            .batch;

        let mut floats = 0u32;
        let mut part = |each: usize| {
            let at = floats;
            floats += (tokens * each) as u32;
            at
        };
        let layout = Layout {
            x: part(e),
            norm: part(e),
            q: part(q_dim),
            k: part(kv_dim),
            v: part(kv_dim),
            attn: part(o_dim),
            delta: part(e),
            gate: part(ff),
            up: part(ff),
        };
        let resize = Resize::begin(&self.device, &self.queue);
        let scratch = resize.allocate(
            "loki-prompt-scratch",
            u64::from(floats) * 4,
            Placement::Vram,
        )?;
        let token_ids =
            resize.allocate("loki-prompt-tokens", tokens as u64 * 4, Placement::Vram)?;
        drop(resize);
        let state = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-prompt-state"),
            size: std::mem::size_of::<BatchState>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let align = self.device.limits().min_uniform_buffer_offset_alignment as usize;
        let mut plan = Plan {
            tokens,
            params: Vec::new(),
            stride: align.max(64),
            keys: Vec::new(),
        };
        let mut layers = Vec::with_capacity(self.num_layers);
        for layer in 0..self.num_layers {
            let mut ops = Vec::new();
            if layer == 0 {
                self.plan_embedding(&layout, &mut plan, &mut ops);
            }
            self.plan_layer(layer, &layout, batch, &mut plan, &mut ops);
            layers.push(ops);
        }
        let copy_last = plan.op(
            Kernel::CopyLast,
            Bindings::CopyLast,
            Grid::Fixed(div_ceil(e, WG)),
            CopyLastParams {
                n: e as u32,
                src_off: layout.norm,
                dst_off: self.act_layout.norm,
                _p0: 0,
                _p1: 0,
                _p2: 0,
                _p3: 0,
                _p4: 0,
            },
        );
        let params = resize_uniform(&self.device, &self.queue, &plan.params);
        let bindings = plan
            .keys
            .iter()
            .map(|&key| {
                let (first, weight, other) = match key {
                    Bindings::Plain => (&scratch, &self.dummy_weight, &self.dummy_weight),
                    Bindings::Embed => (&scratch, &*self.weights[self.embed_idx], &token_ids),
                    Bindings::CopyLast => (act, &scratch, &self.dummy_weight),
                    Bindings::Weight(index) => {
                        (&scratch, &*self.weights[index], &self.dummy_weight)
                    }
                };
                let params = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &params,
                    offset: 0,
                    size: NonZeroU64::new(64),
                });
                let entries = [
                    first.as_entire_binding(),
                    self.aux.as_entire_binding(),
                    params,
                    state.as_entire_binding(),
                    weight.as_entire_binding(),
                    kv.as_entire_binding(),
                    other.as_entire_binding(),
                ];
                let entries: Vec<wgpu::BindGroupEntry<'_>> = (0..)
                    .zip(entries)
                    .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
                    .collect();
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("loki-prompt"),
                    layout: &self._batch_bgl,
                    entries: &entries,
                })
            })
            .collect();
        Ok(LongPrompt {
            tokens,
            scratch,
            hidden: u64::from(layout.x) * 4,
            state,
            token_ids,
            layers,
            copy_last,
            bindings,
            products: (e * (q_dim + 2 * kv_dim + o_dim + 3 * ff)) as u64,
            in_flight: InFlight::default(),
        })
    }

    fn plan_embedding(&self, layout: &Layout, plan: &mut Plan, ops: &mut Vec<Op>) {
        let e = self.cfg.n_embd;
        if self.first_layer == 0 {
            ops.push(plan.op(
                Kernel::Embed,
                Bindings::Embed,
                Grid::TokenRows(self.embed_grid()),
                EmbedParams {
                    n_embd: e as u32,
                    out_off: layout.x,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                    _p4: 0,
                    _p5: 0,
                },
            ));
        }
        let weights = self.layer_aux[0].attn_norm;
        ops.push(plan.norm(1, e, layout.x, layout.norm, weights, self.cfg.rms_eps));
    }

    fn plan_layer(
        &self,
        layer: usize,
        layout: &Layout,
        batch: usize,
        plan: &mut Plan,
        ops: &mut Vec<Op>,
    ) {
        let cfg = &self.cfg;
        let aux = &self.layer_aux[layer];
        let e = cfg.n_embd;
        let (q_dim, kv_dim, o_dim, ff) = (cfg.q_dim(), cfg.kv_dim(), cfg.o_dim(), cfg.n_ff);
        // Its index and the one of its pipeline.
        let weight = |name: &str| {
            let layer = self.first_layer + layer;
            let index = self.weight_index[&format!("blk.{layer}.{name}.weight")];
            (index, self.kinds.of_matrix(index))
        };
        let residual = |plan: &mut Plan, weight_off: u32| {
            plan.op(
                Kernel::ResNorm,
                Bindings::Plain,
                Grid::PerToken(1),
                ResNormParams {
                    n: e as u32,
                    x_off: layout.x,
                    delta_off: layout.delta,
                    norm_off: layout.norm,
                    weight_off,
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                },
            )
        };

        let (norm, q, k, v) = (layout.norm, layout.q, layout.k, layout.v);
        ops.push(plan.matrix(weight("attn_q"), [q_dim, e], norm, q, aux.q_bias));
        ops.push(plan.matrix(weight("attn_k"), [kv_dim, e], norm, k, aux.k_bias));
        ops.push(plan.matrix(weight("attn_v"), [kv_dim, e], norm, v, aux.v_bias));
        for (at, heads, weights) in [(q, cfg.n_head, aux.q_norm), (k, cfg.n_head_kv, aux.k_norm)] {
            if let Some(weights) = weights {
                ops.push(plan.norm(heads, cfg.key_len, at, at, weights, cfg.rms_eps));
            }
        }
        let rotations = (cfg.n_head + cfg.n_head_kv) * (cfg.rope_dim / 2);
        ops.push(plan.op(
            Kernel::Rope,
            Bindings::Plain,
            Grid::TokenRows(div_ceil(rotations, WG)),
            RopeBatchParams {
                q_off: q,
                k_off: k,
                n_head: cfg.n_head as u32,
                n_head_kv: cfg.n_head_kv as u32,
                head_dim: cfg.key_len as u32,
                rope_dim: cfg.rope_dim as u32,
                freq_off: self.rope_freq_off,
                attn_factor: self.rope_attn_factor,
                q_stride: q_dim as u32,
                k_stride: kv_dim as u32,
                _p0: 0,
                _p1: 0,
            },
        ));
        let (k_base, v_base) = (self.k_data_base(layer), self.v_data_base(layer));
        ops.push(plan.op(
            Kernel::Store,
            Bindings::Plain,
            Grid::TokenRows(div_ceil(kv_dim / 2, WG)),
            KvParams {
                k_in: k,
                v_in: v,
                k_base,
                v_base,
                k_dim: kv_dim as u32 / 2,
                v_dim: kv_dim as u32 / 2,
                _p0: 0,
                _p1: 0,
            },
        ));
        ops.push(plan.op(
            Kernel::Attend,
            Bindings::Plain,
            Grid::Attention(cfg.n_head_kv as u32, batch),
            AttendParams {
                q: q / 4,
                out: layout.attn / 4,
                keys: k_base / 2,
                values: v_base / 2,
                kv_heads: cfg.n_head_kv as u32,
                kv_step: kv_dim as u32 / 4,
                scale: 1.0 / (cfg.key_len as f32).sqrt(),
                parts: 0,
                span: 0,
                window: 0,
                start: 0,
                tokens: 0,
            },
        ));
        let (attn, delta) = (layout.attn, layout.delta);
        ops.push(plan.matrix(weight("attn_output"), [e, o_dim], attn, delta, aux.o_bias));
        ops.push(residual(plan, aux.ffn_norm));

        ops.push(plan.matrix(weight("ffn_gate"), [ff, e], norm, layout.gate, None));
        ops.push(plan.matrix(weight("ffn_up"), [ff, e], norm, layout.up, None));
        ops.push(plan.op(
            Kernel::Gate,
            Bindings::Plain,
            Grid::TokenRows(div_ceil(ff, WG)),
            matrix_params([ff, e], layout.up, layout.gate, None),
        ));
        ops.push(plan.matrix(weight("ffn_down"), [e, ff], layout.gate, delta, None));
        let next = self.layer_aux.get(layer + 1);
        ops.push(residual(
            plan,
            next.map_or(self.output_norm, |aux| aux.attn_norm),
        ));
    }

    fn prompt_pipeline(&self, kernel: Kernel) -> &wgpu::ComputePipeline {
        let own = self
            .prompt_pipelines
            .get_or_init(|| self.prompt_pipelines());
        let shared = &self.batch_pipelines;
        match kernel {
            Kernel::Embed => &shared.embed,
            Kernel::Matrix(kind, groups) => &own.matrix[kind][groups as usize],
            Kernel::Gate => &own.gate,
            Kernel::Norm => &shared.rmsnorm,
            Kernel::ResNorm => &shared.resnorm,
            Kernel::Rope => &shared.rope,
            Kernel::Store => &shared.kv,
            Kernel::Attend => &own.attend,
            Kernel::CopyLast => &shared.copy_last,
        }
    }
}

fn matrix_params([rows, cols]: [usize; 2], from: u32, to: u32, bias: Option<u32>) -> MatvecParams {
    MatvecParams {
        rows: rows as u32,
        cols: cols as u32,
        in_off: from,
        out_off: to,
        bias_off: bias.unwrap_or(NO_BIAS),
        _p0: 0,
        _p1: 0,
        _p2: 0,
    }
}

fn resize_uniform(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("loki-prompt-params"),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytes);
    buffer
}

/// Parameters and bindings of the operations planned so far.
struct Plan {
    /// Tokens of a full chunk.
    tokens: usize,
    params: Vec<u8>,
    stride: usize,
    keys: Vec<Bindings>,
}

impl Plan {
    fn op<T: Pod>(&mut self, kernel: Kernel, key: Bindings, grid: Grid, params: T) -> Op {
        let bindings = self.keys.iter().position(|&other| other == key);
        Op {
            kernel,
            bindings: bindings.unwrap_or_else(|| {
                self.keys.push(key);
                self.keys.len() - 1
            }),
            params: push_batch_params(&mut self.params, self.stride, &params),
            grid,
        }
    }

    fn matrix(
        &mut self,
        (weight, kernel): (usize, usize),
        shape: [usize; 2],
        from: u32,
        to: u32,
        bias: Option<u32>,
    ) -> Op {
        let [rows, _] = shape;
        let groups = Groups::of(rows, self.tokens);
        self.op(
            Kernel::Matrix(kernel, groups),
            Bindings::Weight(weight),
            Grid::Matrix(rows, groups),
            matrix_params(shape, from, to, bias),
        )
    }

    /// Normalise `vectors` of `n` values per token.
    fn norm(&mut self, vectors: usize, n: usize, from: u32, to: u32, weights: u32, eps: f32) -> Op {
        self.op(
            Kernel::Norm,
            Bindings::Plain,
            Grid::PerToken(vectors as u32),
            NormParams {
                n: n as u32,
                in_off: from,
                out_off: to,
                weight_off: weights,
                eps,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            },
        )
    }
}

impl LongPrompt {
    /// Run up to [`Self::tokens`] tokens of `input` from position `start` on through all
    /// layers and return how many. `finish` adds what follows the last layer, if
    /// `need_last_logits` is set and there are no further tokens.
    pub(super) fn run(
        &mut self,
        shared: &GpuShared,
        input: Input,
        start: usize,
        kv_off: u32,
        finish: impl FnOnce(&mut wgpu::CommandEncoder),
        need_last_logits: bool,
    ) -> usize {
        let n_embd = shared.cfg.n_embd;
        let all = input.tokens(n_embd);
        let tokens = all.min(self.tokens);
        let state = BatchState {
            start_pos: start as u32,
            tokens: tokens as u32,
            kv_off,
            _p1: 0,
        };
        let queue = &shared.queue;
        queue.write_buffer(&self.state, 0, bytemuck::bytes_of(&state));
        match input.first(tokens, n_embd) {
            Input::Tokens(ids) => {
                queue.write_buffer(&self.token_ids, 0, bytemuck::cast_slice(ids));
            }
            Input::Hidden(states) => {
                queue.write_buffer(&self.scratch, self.hidden, bytemuck::cast_slice(states));
            }
        }
        let new_encoder = || {
            let label = Some("loki-prompt");
            let descriptor = wgpu::CommandEncoderDescriptor { label };
            shared.device.create_command_encoder(&descriptor)
        };
        let mut in_flight = std::mem::take(&mut self.in_flight);
        let mut encoder = new_encoder();
        let mut products = 0;
        for ops in &self.layers {
            for op in ops {
                self.encode(&mut encoder, shared, op, tokens);
            }
            products += self.products * tokens as u64;
            if products >= PRODUCTS_PER_SUBMIT {
                products = 0;
                let full = std::mem::replace(&mut encoder, new_encoder());
                let submission = queue.submit(Some(full.finish()));
                in_flight.push(&shared.device, submission);
            }
        }
        if need_last_logits && tokens == all {
            self.encode(&mut encoder, shared, &self.copy_last, tokens);
            finish(&mut encoder);
        }
        in_flight.push(&shared.device, queue.submit(Some(encoder.finish())));
        self.in_flight = in_flight;
        tokens
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        shared: &GpuShared,
        op: &Op,
        tokens: usize,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(shared.prompt_pipeline(op.kernel));
        pass.set_bind_group(0, &self.bindings[op.bindings], &[op.params]);
        let (columns, rows) = op.grid.of(tokens);
        pass.dispatch_workgroups(columns, rows, 1);
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::Arc;

    use loki_gguf::{GgmlType, GgufBuilder, GgufFile, Value};

    use super::*;
    use crate::config::{GpuWeightFormat, ModelConfig, MoeFastPath};

    pub(in crate::gpu) const VOCAB: usize = 66;

    #[derive(Clone, Copy)]
    pub(in crate::gpu) struct Shape {
        pub(in crate::gpu) arch: &'static str,
        pub(in crate::gpu) embd: usize,
        pub(in crate::gpu) heads: usize,
        pub(in crate::gpu) kv_heads: usize,
        pub(in crate::gpu) head: usize,
        pub(in crate::gpu) ff: usize,
    }

    /// A model of two layers. `types` are the formats of the queries and keys, the
    /// values, the other matrices of the layers, and the embedding and the head.
    pub(in crate::gpu) fn model(shape: Shape, types: [GgmlType; 4]) -> Arc<GgufFile> {
        let Shape {
            arch,
            embd,
            head,
            ff,
            ..
        } = shape;
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String(arch.into()));
        for (key, value) in [
            ("embedding_length", embd),
            ("block_count", 2),
            ("attention.head_count", shape.heads),
            ("attention.head_count_kv", shape.kv_heads),
            ("attention.key_length", head),
            ("attention.value_length", head),
            ("feed_forward_length", ff),
            ("context_length", 2048),
            ("rope.dimension_count", head),
        ] {
            b.add_metadata(format!("{arch}.{key}"), Value::U32(value as u32));
        }
        let mut seed = 0;
        let mut add = |name: &str, dims: &[usize], mean: f32, spread: f32| {
            seed += 1;
            let count = dims.iter().product();
            let values: Vec<f32> = crate::gpu_stream::tests::noise(seed, count)
                .iter()
                .map(|v| mean + spread * v)
                .collect();
            let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
            let ty = match name.rsplit('.').nth(1) {
                _ if dims.len() == 1 => GgmlType::F32,
                Some("attn_q" | "attn_k") => types[0],
                Some("attn_v") => types[1],
                Some("token_embd" | "output") => types[3],
                _ => types[2],
            };
            b.add_f32_tensor(name, &dims, ty, &values).unwrap();
        };
        add("token_embd.weight", &[embd, VOCAB], 0.0, 0.5);
        add("output.weight", &[embd, VOCAB], 0.0, 0.1);
        add("output_norm.weight", &[embd], 1.0, 0.2);
        let (q_dim, kv_dim) = (shape.heads * head, shape.kv_heads * head);
        for layer in 0..2 {
            let mut add = |name: &str, dims: &[usize], mean: f32, spread: f32| {
                add(&format!("blk.{layer}.{name}"), dims, mean, spread);
            };
            add("attn_norm.weight", &[embd], 1.0, 0.2);
            add("ffn_norm.weight", &[embd], 1.0, 0.2);
            for (name, rows) in [("attn_q", q_dim), ("attn_k", kv_dim), ("attn_v", kv_dim)] {
                add(&format!("{name}.weight"), &[embd, rows], 0.0, 0.1);
                if arch == "qwen2" {
                    add(&format!("{name}.bias"), &[rows], 0.0, 0.1);
                }
            }
            if arch == "qwen3" {
                add("attn_q_norm.weight", &[head], 1.0, 0.2);
                add("attn_k_norm.weight", &[head], 1.0, 0.2);
            }
            add("attn_output.weight", &[q_dim, embd], 0.0, 0.1);
            add("ffn_gate.weight", &[embd, ff], 0.0, 0.1);
            add("ffn_up.weight", &[embd, ff], 0.0, 0.1);
            add("ffn_down.weight", &[ff, embd], 0.0, 0.1);
        }
        Arc::new(GgufFile::from_bytes(b.build().unwrap()).unwrap())
    }

    /// The hidden states of the layers on the CPU take the same way.
    #[test]
    fn long_prompts_continue_from_hidden_states() {
        if crate::gpu_headless::open().is_none() {
            eprintln!("no GPU, skipped");
            return;
        }
        let shape = Shape {
            arch: "qwen3",
            embd: 128,
            heads: 4,
            kv_heads: 2,
            head: 64,
            ff: 192,
        };
        let gguf = model(shape, [GgmlType::Q8_0; 4]);
        let cfg = ModelConfig::from_gguf(&gguf).unwrap();
        let shared = GpuShared::new(
            &gguf,
            cfg,
            1024,
            GpuWeightFormat::Auto,
            1,
            KvCacheType::F16,
            2,
            None,
            1,
            0,
            None,
            MoeFastPath::Off,
        );
        let shared = Arc::new(shared.unwrap());
        let mut single = shared.create_runner(0).unwrap();
        let mut long = shared.create_runner(1).unwrap();
        assert_eq!(single.first_layer(), 1);
        let hidden: Vec<f32> = (0..620 * 128)
            .map(|i| ((i * 7919) % 1009) as f32 / 504.5 - 1.0)
            .collect();
        for (from, to) in [(0, 600), (600, 603), (603, 620)] {
            let part = &hidden[from * 128..to * 128];
            let got = long.prefill_from_hidden(part, from, true).unwrap();
            let mut wanted = Vec::new();
            for (i, hidden) in part.chunks(128).enumerate() {
                let logits = single.forward_from_hidden(hidden, from + i, true).unwrap();
                wanted = logits.unwrap().to_vec();
            }
            let size = wanted.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for (got, wanted) in got.unwrap().iter().zip(&wanted) {
                assert!((got - wanted).abs() <= 2e-3 * size, "{got} {wanted}");
            }
            assert_eq!(long.position(), to);
        }
        assert!(long
            .prefill_from_hidden(&hidden[..128], 619, false)
            .is_err());
        assert!(long
            .prefill_from_hidden(&hidden[..100], 620, false)
            .is_err());
    }

    /// Prompts of several chunks, a second one after them and further tokens give the
    /// same as token after token, in the second of two sequences.
    #[test]
    fn long_prompts_match_single_tokens() {
        if crate::gpu_headless::open().is_none() {
            eprintln!("no GPU, skipped");
            return;
        }
        let shape = |arch, embd, [heads, kv_heads, head]: [usize; 3], weights| {
            let shape = Shape {
                arch,
                embd,
                heads,
                kv_heads,
                head,
                ff: 192,
            };
            (shape, weights)
        };
        for (shape, weights) in [
            shape("qwen3", 128, [4, 2, 64], GpuWeightFormat::F16),
            shape("qwen2", 448, [7, 1, 64], GpuWeightFormat::Q8_0),
            shape("llama", 192, [6, 2, 32], GpuWeightFormat::F32),
            shape("llama", 128, [1, 1, 128], GpuWeightFormat::F16),
            shape("llama", 256, [8, 2, 128], GpuWeightFormat::Q8_0),
        ] {
            let gguf = model(shape, [GgmlType::F32; 4]);
            let cfg = ModelConfig::from_gguf(&gguf).unwrap();
            let what = format!("{}, {} heads", shape.arch, shape.heads);
            let shared = GpuShared::new(
                &gguf,
                cfg,
                1024,
                weights,
                2,
                KvCacheType::F16,
                2,
                None,
                1,
                0,
                None,
                MoeFastPath::Off,
            );
            let shared = Arc::new(shared.unwrap());
            assert_eq!(shared.long_prompt_tokens(), Some(MOST_TOKENS), "{what}");
            let tokens: Vec<u32> = (0..700u32)
                .map(|i| (i * i / 7 + i) % VOCAB as u32)
                .collect();
            let mut single = shared.create_runner(0).unwrap();
            let mut long = shared.create_runner(1).unwrap();
            let check = |got: &[f32], want: &[f32], pos: usize| {
                let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                for (got, want) in got.iter().zip(want) {
                    let difference = (got - want).abs();
                    assert!(
                        difference <= 2e-3 * size,
                        "{what}, position {pos}: {got} instead of {want}"
                    );
                }
            };
            let mut wanted = Vec::new();
            for (pos, &token) in tokens.iter().enumerate() {
                wanted.push(single.forward_token(token, pos).unwrap().to_vec());
            }
            for (from, to) in [(0, 600), (600, 633)] {
                let logits = long.prefill_tokens(&tokens[from..to], from, true).unwrap();
                assert!(matches!(
                    long.long_prompt,
                    crate::gpu_stream::OnDemand::Ready(_)
                ));
                check(&logits.unwrap(), &wanted[to - 1], to - 1);
            }
            for pos in 633..640 {
                let logits = long.forward_token(tokens[pos], pos).unwrap();
                check(logits, &wanted[pos], pos);
            }
        }
    }
}
