//! What passes of one to many tokens over the layers of a dense model are made of: the
//! kernels of `shaders/layer_steps.wgsl` and those for matrices, one set of bindings for
//! all of them, and the parameters of the steps.

use std::collections::HashMap;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use loki_gguf::GgmlType;

use crate::gpu_attention::{self, AttendParams};
use crate::gpu_gemm::{self, DenseParams, Division, FEW_TOKENS};
use crate::EngineError;

/// Most tokens of a pass whose results do not depend on the others, to the last bit.
pub(crate) const FEW: usize = FEW_TOKENS;
/// Up to so many tokens, the kernels for a few are faster than the ones for many.
pub(crate) const FEW_TO: usize = 2 * FEW;
/// Most parts of the positions of a token in [`SharedAttention`].
const SPLITS: usize = 64;
/// Size of the binding for the parameters of a step.
pub(crate) const UNIFORM_BYTES: u64 = 128;

/// The products read and write the same buffer.
const MATRIX_BINDINGS: &str = "
@group(0) @binding(1) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> TABLES: array<u32>;
@group(0) @binding(3) var<storage, read> B0: array<vec4<u32>>;
";

/// The attention kernels for a whole pass.
pub(crate) const ATTENTION: gpu_attention::Bindings = gpu_attention::Bindings {
    source: "
@group(0) @binding(0) var<uniform> p: AttendParams;
@group(0) @binding(1) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> kv: array<vec2<u32>>;

fn first_position() -> u32 { return p.start; }
fn token_count() -> u32 { return p.tokens; }
fn kv_offset() -> u32 { return 0u; }
",
    ring: true,
    splits: gpu_attention::SPLITS,
    int8: false,
};

/// The same with packed int8 caches (`shaders/attention_i8.wgsl`): K/V rows hold
/// four signed bytes per word followed by `n_kv_head` f32 K scales and
/// `n_kv_head` f32 V scales; `AttendParams::kv_step` counts words per row, and
/// `keys`/`values` count words from the row start.
pub(crate) const ATTENTION_I8: gpu_attention::Bindings = gpu_attention::Bindings {
    source: "
@group(0) @binding(0) var<uniform> p: AttendParams;
@group(0) @binding(1) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> kv: array<u32>;

fn first_position() -> u32 { return p.start; }
fn token_count() -> u32 { return p.tokens; }
fn kv_offset() -> u32 { return 0u; }
",
    ring: true,
    splits: gpu_attention::SPLITS,
    int8: true,
};

const SHARED_ATTENTION: gpu_attention::Bindings = gpu_attention::Bindings {
    splits: SPLITS,
    ..ATTENTION
};

const SHARED_ATTENTION_I8: gpu_attention::Bindings = gpu_attention::Bindings {
    splits: SPLITS,
    ..ATTENTION_I8
};

fn error(message: impl Into<String>) -> EngineError {
    EngineError::Inference(format!("gpu: {}", message.into()))
}

/// Parameters, scratch memory, constants, weights and caches of positions.
pub(crate) fn bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding, ty, has_dynamic_offset, min_binding_size| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size,
        },
        count: None,
    };
    let storage = |binding, read_only| {
        let ty = wgpu::BufferBindingType::Storage { read_only };
        entry(binding, ty, false, None)
    };
    let uniform = wgpu::BufferBindingType::Uniform;
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("loki-layers"),
        entries: &[
            entry(0, uniform, true, NonZeroU64::new(UNIFORM_BYTES)),
            storage(1, false),
            storage(2, true),
            storage(3, true),
            storage(4, false),
        ],
    })
}

/// Buffers in the order of [`bind_group_layout`].
pub(crate) fn bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    [uniform, act, aux, weight, kv]: [&wgpu::Buffer; 5],
) -> wgpu::BindGroup {
    let params = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: uniform,
        offset: 0,
        size: NonZeroU64::new(UNIFORM_BYTES),
    });
    let storage = [act, aux, weight, kv].map(|buffer| buffer.as_entire_binding());
    let entries: Vec<_> = (0..)
        .zip(std::iter::once(params).chain(storage))
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

pub(crate) fn shader(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

pub(crate) fn make_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: entry,
        compilation_options: Default::default(),
    })
}

/// The kernels of `layer_steps.wgsl`.
pub(crate) fn steps_module(device: &wgpu::Device) -> wgpu::ShaderModule {
    let source = include_str!("shaders/layer_steps.wgsl");
    shader(device, "loki-layer-steps", source)
}

/// Attention of a few tokens, whose results do not depend on each other.
pub(crate) struct SharedAttention {
    /// For one token per workgroup, and for as many as it can take.
    share: [(usize, wgpu::ComputePipeline); 2],
    merge: wgpu::ComputePipeline,
}

impl SharedAttention {
    /// For heads of a size, `group` of them per key/value head.
    pub(crate) fn new(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        head: usize,
        group: usize,
    ) -> Self {
        Self::new_with_kv_type(device, layout, head, group, false)
    }

    /// Like [`Self::new`], with packed int8 caches if `int8` is set.
    pub(crate) fn new_with_kv_type(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        head: usize,
        group: usize,
        int8: bool,
    ) -> Self {
        let bindings = if int8 {
            SHARED_ATTENTION_I8
        } else {
            SHARED_ATTENTION
        };
        let kernel = |batch: usize, entry: &str| {
            let source = gpu_attention::source(head, group, batch, bindings);
            let module = shader(device, "loki-attention", &source);
            make_pipeline(device, layout, entry, &module, entry)
        };
        let most = gpu_attention::QUERIES / group;
        Self {
            share: [1, most].map(|batch| (batch, kernel(batch, "share"))),
            merge: kernel(1, "merge"),
        }
    }

    /// Floats of a token for the parts of its positions.
    pub(crate) fn part_floats(head: usize, heads: usize) -> usize {
        SPLITS * heads * (head + 4)
    }

    /// Up to [`FEW_TO`] tokens with `heads` queries. Their keys and values are in the
    /// cache already.
    pub(crate) fn encode<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        cache: &'a wgpu::BindGroup,
        heads: usize,
        params: AttendParams,
    ) -> Result<(), EngineError> {
        let part = gpu_attention::shared_part(params.span as usize, SPLITS) as u32;
        let params = AttendParams { part, ..params };
        let first_seen = (params.start + 1).saturating_sub(params.window);
        let last = params.start + params.tokens - 1;
        let parts = last / part + 1 - first_seen / part;
        let [one, most] = &self.share;
        let (batch, share) = if params.tokens == 1 { one } else { most };
        let grid = (
            params.kv_heads,
            parts,
            params.tokens.div_ceil(*batch as u32),
        );
        steps.dispatch(share, cache, &params, grid)?;
        steps.dispatch(
            &self.merge,
            cache,
            &params,
            (heads as u32, params.tokens, 1),
        )
    }
}

/// The parameters of all steps of a pass, for one buffer.
pub(crate) struct ParamWriter {
    pub(crate) data: Vec<u8>,
    stride: usize,
    used: usize,
    slots: usize,
}

impl ParamWriter {
    pub(crate) fn new(data: Vec<u8>, stride: u64, slots: usize) -> Self {
        Self {
            data,
            stride: stride as usize,
            used: 0,
            slots,
        }
    }

    pub(crate) fn push<T: Pod>(&mut self, value: &T) -> Result<u32, EngineError> {
        if self.used >= self.slots {
            return Err(error(format!(
                "no room for the parameters of more than {} steps",
                self.slots
            )));
        }
        let offset = self.used * self.stride;
        self.used += 1;
        let bytes = bytemuck::bytes_of(value);
        let end = offset + bytes.len();
        if self.data.len() < end {
            self.data.resize(end, 0);
        }
        self.data[offset..end].copy_from_slice(bytes);
        u32::try_from(offset).map_err(|_| error("the offset of a parameter exceeds u32"))
    }
}

/// Parameters of `layer_steps.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct StepParams {
    pub(crate) a: u32,
    pub(crate) b: u32,
    pub(crate) out: u32,
    pub(crate) n: u32,
    pub(crate) vectors: u32,
    pub(crate) start: u32,
    pub(crate) span: u32,
    pub(crate) eps: f32,
    pub(crate) a_step: u32,
    pub(crate) b_step: u32,
    pub(crate) out_step: u32,
    pub(crate) cap: f32,
}

/// Floats of every token in the scratch buffer. Offsets count vec4s.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Region {
    pub(crate) at: u32,
    /// Distance between those of two tokens.
    pub(crate) step: u32,
}

impl Region {
    /// What begins after so many floats of every token.
    pub(crate) fn after(self, floats: usize) -> Self {
        Self {
            at: self.at + (floats / 4) as u32,
            ..self
        }
    }

    /// The same without the first tokens.
    pub(crate) fn from_token(self, token: usize) -> Self {
        Self {
            at: self.at + token as u32 * self.step,
            ..self
        }
    }

    pub(crate) fn byte(self) -> u64 {
        u64::from(self.at) * 16
    }
}

/// Hands out the regions of a scratch buffer one after the other.
#[derive(Default)]
pub(crate) struct Regions {
    /// In vec4s.
    end: usize,
}

impl Regions {
    /// `floats` for each of `tokens`.
    pub(crate) fn add(&mut self, floats: usize, tokens: usize) -> Region {
        let (at, step) = (self.end, floats.div_ceil(4));
        self.end += step * tokens;
        Region {
            at: at as u32,
            step: step as u32,
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.end as u64 * 16
    }
}

/// `out = normalised a * gains` for one vector of `floats` per token.
pub(crate) fn norm(a: Region, gains: u32, out: Region, floats: usize, eps: f32) -> StepParams {
    StepParams {
        b: gains / 4,
        b_step: 0,
        vectors: 1,
        eps,
        ..gated(a, a, out, floats)
    }
}

/// `a` and `b` of `floats` per token give `out`.
pub(crate) fn gated(a: Region, b: Region, out: Region, floats: usize) -> StepParams {
    StepParams {
        a: a.at,
        b: b.at,
        out: out.at,
        n: (floats / 4) as u32,
        a_step: a.step,
        b_step: b.step,
        out_step: out.step,
        ..Default::default()
    }
}

/// A matrix in a buffer of weights.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Matrix {
    pub(crate) ty: GgmlType,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_bytes: usize,
    /// First row in the buffer.
    pub(crate) first: usize,
}

impl Matrix {
    /// Some of its rows.
    pub(crate) fn part(self, first: usize, rows: usize) -> Self {
        Self {
            rows,
            first: self.first + first,
            ..self
        }
    }

    /// How to multiply it with so many tokens, if there is a kernel.
    pub(crate) fn division(&self, tokens: usize) -> Option<Division> {
        let (shape, bytes) = ((self.rows, self.cols), self.row_bytes);
        // All vectors begin at a vec4.
        let aligned = self.rows % 4 == 0
            && self.cols % 4 == 0
            && self.first * self.row_bytes % gpu_gemm::UNIT_BYTES == 0;
        if tokens <= FEW_TO {
            Division::few(self.ty, shape, bytes, tokens.min(FEW)).filter(|_| aligned)
        } else {
            Division::of(self.ty, shape, bytes, tokens).filter(|_| aligned)
        }
    }
}

/// Kernels that multiply matrices, made when they are needed first.
pub(crate) struct Products {
    layout: wgpu::PipelineLayout,
    kernels: HashMap<(GgmlType, Division), wgpu::ComputePipeline>,
}

impl Products {
    pub(crate) fn new(layout: wgpu::PipelineLayout) -> Self {
        Self {
            layout,
            kernels: HashMap::new(),
        }
    }

    /// Make the kernel for a matrix times so many tokens, unless it exists.
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, matrix: &Matrix, tokens: usize) {
        let division = matrix.division(tokens).expect("checked before the pass");
        let layout = &self.layout;
        let make = || {
            let weights = gpu_gemm::kind(matrix.ty).expect("has a division");
            let source = division.source(weights, MATRIX_BINDINGS);
            let module = shader(device, "loki-layer-matrix", &source.replace("Y[", "X["));
            make_pipeline(device, layout, "loki-layer-matrix", &module, "dense")
        };
        let key = (matrix.ty, division);
        self.kernels.entry(key).or_insert_with(make);
    }
}

/// Records the steps of a pass for `tokens`.
pub(crate) struct Steps<'a, 'p> {
    pub(crate) pass: wgpu::ComputePass<'a>,
    pub(crate) params: &'p mut ParamWriter,
    pub(crate) tokens: usize,
}

impl<'a> Steps<'a, '_> {
    pub(crate) fn dispatch<T: Pod>(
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

    /// A kernel of `layer_steps.wgsl` with `groups` workgroups per token.
    pub(crate) fn run(
        &mut self,
        kernel: &'a wgpu::ComputePipeline,
        bindings: &'a wgpu::BindGroup,
        params: &StepParams,
        groups: usize,
    ) -> Result<(), EngineError> {
        let grid = (groups as u32, self.tokens as u32, 1);
        self.dispatch(kernel, bindings, params, grid)
    }

    /// A matrix times the vectors at `from`. Its weights are in `bindings`.
    pub(crate) fn multiply(
        &mut self,
        products: &'a Products,
        (matrix, bindings): (&Matrix, &'a wgpu::BindGroup),
        from: Region,
        to: Region,
    ) -> Result<(), EngineError> {
        let division = matrix.division(self.tokens);
        let kernel = division.and_then(|division| {
            let kernel = products.kernels.get(&(matrix.ty, division))?;
            Some((division, kernel))
        });
        let (division, kernel) = kernel.ok_or_else(|| error("a matrix without a kernel"))?;
        let params = DenseParams {
            rows: matrix.rows as u32,
            cols: matrix.cols as u32,
            weights: (matrix.first * matrix.row_bytes / 4) as u32,
            x: from.at * 4,
            y: to.at * 4,
            x_step: from.step * 4,
            y_step: to.step * 4,
            tokens: self.tokens as u32,
            head_words: 0,
            padding: [0; 3],
        };
        let grid = division.grid(self.tokens, matrix.rows, 1);
        self.dispatch(kernel, bindings, &params, grid)
    }
}

/// Copies the first `floats` of a buffer that the GPU has filled.
pub(crate) fn read_floats(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    floats: usize,
) -> Result<Vec<f32>, EngineError> {
    let slice = buffer.slice(0..(floats * 4) as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| error("the callback of a copy was dropped"))?
        .map_err(|err| error(format!("reading results failed: {err}")))?;
    let out = bytemuck::cast_slice::<u8, f32>(&slice.get_mapped_range()).to_vec();
    buffer.unmap();
    Ok(out)
}
