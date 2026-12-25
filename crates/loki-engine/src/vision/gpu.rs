//! The blocks of an image encoder on the GPU, where nearly all of its time goes.
//!
//! The weights stay in the mapped file and go to the GPU block by block for every image: the
//! language model needs the video memory, and sending them takes a tenth of a second. What
//! comes before and after the blocks is little work and stays on the processor.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use half::slice::HalfFloatSliceExt;
use loki_gguf::quant::dequantize_row;
use loki_gguf::{GgmlType, GgufFile};
use rayon::prelude::*;

use super::{inference, Activation, Block, Heads, Linear, Norm, Qkv, Reach, Rotary};
use crate::gpu_errors::ErrorScope;
use crate::gpu_gemm::{self, DenseParams, Groups};
use crate::EngineError;

/// Instead of an offset, for a vector that is not there.
const NONE: u32 = u32::MAX;
/// The kernels of `gemm.wgsl` take the columns in units of this size.
const COLUMNS: usize = 64;
/// Floating point operations after which the GPU gets its work, and that one dispatch of the
/// attention may have. Windows resets a GPU after two seconds, and slow ones do a trillion of
/// them in that time.
const SUBMIT: f64 = 4e10;
const DISPATCH: f64 = 2e10;
/// Uniform buffers take offsets that are multiples of this on every GPU.
const PARAMS: usize = 256;

const DENSE_BINDINGS: &str = "
@group(0) @binding(1) var<storage, read> B0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
var<private> TABLES: array<u32, 2>;
";

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kernel {
    Dense(&'static str, Groups),
    Normalize,
    Add,
    Activate {
        gated: bool,
        tanh: bool,
    },
    Split,
    /// For heads of so many vec4s.
    Attend(usize),
}

impl Kernel {
    fn source(self) -> (String, &'static str) {
        let rows = |gated: bool, tanh: bool| {
            let shader = include_str!("../shaders/vision_rows.wgsl");
            format!("const GATED: bool = {gated};\nconst TANH: bool = {tanh};\n{shader}")
        };
        match self {
            Self::Dense(kind, groups) => (gpu_gemm::dense(kind, groups, DENSE_BINDINGS), "dense"),
            Self::Normalize => (rows(false, false), "normalize"),
            Self::Add => (rows(false, false), "add"),
            Self::Activate { gated, tanh } => (rows(gated, tanh), "activate"),
            Self::Split => (include_str!("../shaders/vision_heads.wgsl").into(), "split"),
            Self::Attend(size) => {
                let shader = include_str!("../shaders/vision_attention.wgsl");
                (format!("const HD4: u32 = {size}u;\n{shader}"), "attend")
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RowsParams {
    width: u32,
    x_step: u32,
    y_step: u32,
    weight: u32,
    bias: u32,
    center: u32,
    eps: f32,
    limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HeadsParams {
    patches: u32,
    queries: u32,
    kv: u32,
    dim: u32,
    step: u32,
    bias: u32,
    query_norm: u32,
    key_norm: u32,
    eps: f32,
    groups: u32,
    pairs: u32,
    order: u32,
    angles: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttendParams {
    patches: u32,
    queries: u32,
    kv: u32,
    first: u32,
    sinks: u32,
    order: u32,
    ranges: u32,
    scale: f32,
    step: u32,
}

/// The buffers with a row for every patch.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Rows {
    /// The state of the patches.
    State,
    /// What a block reads from it and adds to it.
    Change,
    /// Results of the matrices with many rows, and of the attention.
    Wide,
    /// Queries, keys and values by head, or gates.
    Heads,
}

/// `size` bytes of a buffer for every use, or all of it.
fn entry(binding: u32, buffer: &wgpu::Buffer, size: Option<u64>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: size.and_then(NonZeroU64::new),
        }),
    }
}

struct Step {
    kernel: Kernel,
    from: Rows,
    to: Rows,
    params: [u8; PARAMS],
    grid: (u32, u32, u32),
    /// Floating point operations.
    work: f64,
}

/// Something in the weight buffer of a block.
struct Item<'a> {
    at: usize,
    bytes: usize,
    source: Source<'a>,
}

enum Source<'a> {
    Values(&'a [f32]),
    Matrix(Matrix<'a>),
}

#[derive(Clone, Copy)]
struct Matrix<'a> {
    name: &'a str,
    ty: GgmlType,
    kind: &'static str,
    rows: usize,
    cols: usize,
    /// Columns with those that are added.
    padded: usize,
    /// Bytes of a row on the GPU.
    row_bytes: usize,
}

impl<'a> Matrix<'a> {
    fn of(gguf: &GgufFile, linear: &'a Linear) -> Result<Self, EngineError> {
        let info = gguf
            .tensor(&linear.weight)
            .ok_or_else(|| inference(format!("vision: missing tensor '{}'", linear.weight)))?;
        let (rows, cols) = (linear.rows, linear.cols);
        let padded = cols.next_multiple_of(COLUMNS);
        let (kind, row_bytes) = match info.ty {
            GgmlType::F32 => ("f32", padded * 4),
            ty @ GgmlType::Q8_0 if padded == cols => {
                ("q8_0", cols / ty.block_size() * ty.type_size())
            }
            _ => ("f16", padded * 2),
        };
        Ok(Self {
            name: &linear.weight,
            ty: info.ty,
            kind,
            rows,
            cols,
            padded,
            row_bytes,
        })
    }

    /// Write the rows from `first` on to `to`, which may be memory that is slow to read.
    fn write(&self, bytes: &[u8], first: usize, to: &mut [u8]) -> Result<(), EngineError> {
        let row = bytes.len() / self.rows;
        let source = bytes[first * row..].chunks_exact(row);
        let copied = row.min(self.row_bytes);
        let same = matches!(
            (self.ty, self.kind),
            (GgmlType::F16, "f16") | (GgmlType::F32, "f32") | (GgmlType::Q8_0, "q8_0")
        );
        let mut values = vec![0f32; if same { 0 } else { self.cols }];
        let mut halves = vec![half::f16::ZERO; if same { 0 } else { self.padded }];
        for (to, from) in to.chunks_exact_mut(self.row_bytes).zip(source) {
            if same {
                to[..copied].copy_from_slice(&from[..copied]);
                to[copied..].fill(0);
                continue;
            }
            dequantize_row(self.ty, from, &mut values)?;
            halves[..self.cols].convert_from_f32_slice(&values);
            if halves.iter().any(|value| !value.is_finite()) {
                return Err(inference(format!(
                    "vision: '{}' has weights that half precision cannot hold",
                    self.name
                )));
            }
            to.copy_from_slice(bytemuck::cast_slice(halves.reinterpret_cast()));
        }
        Ok(())
    }
}

/// The weights of a block, one after the other.
#[derive(Default)]
struct Weights<'a> {
    items: Vec<Item<'a>>,
    bytes: usize,
}

impl<'a> Weights<'a> {
    fn push(&mut self, bytes: usize, source: Source<'a>) -> usize {
        let at = self.bytes;
        self.items.push(Item { at, bytes, source });
        self.bytes = (at + bytes).next_multiple_of(gpu_gemm::UNIT_BYTES);
        at
    }

    /// Where the values begin, counted in units of `size` values.
    fn values(&mut self, values: Option<&'a [f32]>, size: usize) -> u32 {
        let Some(values) = values else { return NONE };
        (self.push(values.len() * 4, Source::Values(values)) / 4 / size) as u32
    }

    fn write(&self, gguf: &GgufFile, mut to: &mut [u8]) -> Result<(), EngineError> {
        const PART: usize = 1 << 20;
        let mut parts: Vec<(&mut [u8], &Source, &[u8], usize)> = Vec::new();
        let mut written = 0;
        for item in &self.items {
            let (part, rest) =
                std::mem::take(&mut to)[item.at - written..].split_at_mut(item.bytes);
            (to, written) = (rest, item.at + item.bytes);
            match &item.source {
                Source::Values(values) => {
                    parts.push((part, &item.source, bytemuck::cast_slice(values), 0));
                }
                Source::Matrix(matrix) => {
                    let bytes = gguf.tensor_bytes(matrix.name)?;
                    let rows = (PART / matrix.row_bytes).max(1);
                    for (i, part) in part.chunks_mut(rows * matrix.row_bytes).enumerate() {
                        parts.push((part, &item.source, bytes, i * rows));
                    }
                }
            }
        }
        parts
            .into_par_iter()
            .try_for_each(|(to, source, bytes, first)| match source {
                Source::Values(_) => {
                    to.copy_from_slice(bytes);
                    Ok(())
                }
                Source::Matrix(matrix) => matrix.write(bytes, first, to),
            })
    }
}

fn params(values: impl Pod) -> [u8; PARAMS] {
    let mut bytes = [0; PARAMS];
    let values = bytemuck::bytes_of(&values);
    bytes[..values.len()].copy_from_slice(values);
    bytes
}

/// Widths of the rows in [`Rows`], in values, and what else is the same for all blocks.
struct Shape {
    patches: usize,
    hidden: usize,
    heads: Heads,
    groups: usize,
    pairs: usize,
}

impl Shape {
    fn queries(&self) -> usize {
        self.heads.queries * self.heads.dim
    }

    fn kv(&self) -> usize {
        self.heads.kv * self.heads.dim
    }

    fn change(&self) -> usize {
        self.hidden.next_multiple_of(COLUMNS)
    }

    /// Where the parts of the tables begin: the angles, then for every pattern of attention
    /// the patch at every place and the range that it sees.
    fn pattern(&self, index: usize) -> (u32, u32) {
        let order = self.patches * (2 * self.groups * self.pairs + 3 * index);
        (order as u32, (order + self.patches) as u32)
    }
}

/// Collects the steps of a block with its weights.
struct Planner<'a> {
    gguf: &'a GgufFile,
    shape: &'a Shape,
    weights: Weights<'a>,
    steps: Vec<Step>,
}

impl<'a> Planner<'a> {
    /// Multiply with the rows of `from`, `x_step` values apart. The results go to the
    /// columns from `column` on of `to`.
    fn dense(
        &mut self,
        linear: &'a Linear,
        (from, x_step): (Rows, usize),
        (to, y_step, column): (Rows, usize, usize),
    ) -> Result<(), EngineError> {
        let matrix = Matrix::of(self.gguf, linear)?;
        if matrix.rows % 4 != 0 || matrix.padded > x_step || column % 4 != 0 {
            return Err(inference(format!(
                "vision: the shape of '{}' does not fit the GPU kernels",
                linear.weight
            )));
        }
        let bytes = matrix.rows * matrix.row_bytes;
        let at = self.weights.push(bytes, Source::Matrix(matrix));
        let patches = self.shape.patches;
        let groups = Groups::of(matrix.rows, patches);
        self.steps.push(Step {
            kernel: Kernel::Dense(matrix.kind, groups),
            from,
            to,
            params: params(DenseParams {
                rows: matrix.rows as u32,
                cols: matrix.padded as u32,
                weights: (at / 4) as u32,
                x: 0,
                y: column as u32,
                x_step: x_step as u32,
                y_step: y_step as u32,
                tokens: patches as u32,
                head_words: 0,
                padding: [0; 3],
            }),
            grid: groups.grid(patches, matrix.rows, 1),
            work: 2.0 * (patches * matrix.rows * matrix.padded) as f64,
        });
        Ok(())
    }

    fn rows(&mut self, kernel: Kernel, from: Rows, to: Rows, values: RowsParams) {
        self.steps.push(Step {
            kernel,
            from,
            to,
            params: params(values),
            grid: (self.shape.patches as u32, 1, 1),
            work: 0.0,
        });
    }

    fn normalize(&mut self, norm: &'a Norm) {
        let values = RowsParams {
            width: (self.shape.hidden / 4) as u32,
            x_step: (self.shape.hidden / 4) as u32,
            y_step: (self.shape.change() / 4) as u32,
            weight: self.weights.values(Some(&norm.weight), 4),
            bias: self.weights.values(norm.bias.as_deref(), 4),
            center: u32::from(norm.center),
            eps: norm.eps,
            limit: 0.0,
        };
        self.rows(Kernel::Normalize, Rows::State, Rows::Change, values);
    }

    /// Add what the last matrix gave to the state.
    fn add(&mut self, linear: &'a Linear) {
        let values = RowsParams {
            width: (self.shape.hidden / 4) as u32,
            x_step: (self.shape.change() / 4) as u32,
            y_step: (self.shape.hidden / 4) as u32,
            weight: NONE,
            bias: self.weights.values(linear.bias.as_deref(), 4),
            center: 0,
            eps: 0.0,
            limit: 0.0,
        };
        self.rows(Kernel::Add, Rows::Change, Rows::State, values);
    }

    fn block(&mut self, block: &'a Block, pattern: usize, seen: usize) -> Result<(), EngineError> {
        let shape = self.shape;
        let (patches, heads) = (shape.patches, shape.heads);
        let change = (Rows::Change, shape.change());
        self.normalize(&block.ln1);

        let step = shape.queries() + 2 * shape.kv();
        let bias = match &block.qkv {
            Qkv::Fused(all) => {
                self.dense(all, change, (Rows::Wide, step, 0))?;
                self.weights.values(all.bias.as_deref(), 1)
            }
            Qkv::Split(parts) => {
                let mut column = 0;
                for part in parts {
                    self.dense(part, change, (Rows::Wide, step, column))?;
                    column += part.rows;
                }
                // One after the other, they are the bias of the whole row.
                let biases = parts.each_ref().map(|part| part.bias.as_deref());
                if biases.iter().any(|b| b.is_some() != biases[0].is_some()) {
                    return Err(inference("vision: only some of q, k and v have a bias"));
                }
                let biases = biases.map(|bias| self.weights.values(bias, 1));
                biases[0]
            }
        };
        let mut norm = |norm: Option<&'a Norm>| match norm {
            Some(norm) if norm.center || norm.weight.len() != heads.dim => {
                Err(inference("vision: this norm of heads has no GPU kernel"))
            }
            norm => Ok(self.weights.values(norm.map(|norm| &norm.weight[..]), 1)),
        };
        let query_norm = norm(block.qk_norm.as_ref().map(|(q, _)| q))?;
        let key_norm = norm(block.qk_norm.as_ref().map(|(_, k)| k))?;
        let (order, ranges) = shape.pattern(pattern);
        self.steps.push(Step {
            kernel: Kernel::Split,
            from: Rows::Wide,
            to: Rows::Heads,
            params: params(HeadsParams {
                patches: patches as u32,
                queries: heads.queries as u32,
                kv: heads.kv as u32,
                dim: heads.dim as u32,
                step: step as u32,
                bias,
                query_norm,
                key_norm,
                eps: block.qk_norm.as_ref().map_or(0.0, |(q, _)| q.eps),
                groups: shape.groups as u32,
                pairs: shape.pairs as u32,
                order,
                angles: 0,
            }),
            grid: ((heads.queries + 2 * heads.kv) as u32, patches as u32, 1),
            work: 0.0,
        });

        let sinks = self.weights.values(block.sinks.as_deref(), 1);
        let attended = block.out.cols.next_multiple_of(COLUMNS);
        let per_query = 4.0 * (seen * shape.queries()) as f64;
        let most = ((DISPATCH / per_query) as usize / 16).max(1) * 16;
        for first in (0..patches).step_by(most) {
            let places = most.min(patches - first);
            self.steps.push(Step {
                kernel: Kernel::Attend(heads.dim / 4),
                from: Rows::Heads,
                to: Rows::Wide,
                params: params(AttendParams {
                    patches: patches as u32,
                    queries: heads.queries as u32,
                    kv: heads.kv as u32,
                    first: first as u32,
                    sinks,
                    order,
                    ranges,
                    scale: 1.0 / (heads.dim as f32).sqrt(),
                    step: (attended / 4) as u32,
                }),
                grid: (heads.queries as u32, places.div_ceil(16) as u32, 1),
                work: per_query * places as f64,
            });
        }
        self.dense(&block.out, (Rows::Wide, attended), (change.0, change.1, 0))?;
        self.add(&block.out);

        self.normalize(&block.ln2);
        let ffn = &block.ffn;
        let inner = ffn.up.rows.next_multiple_of(COLUMNS);
        self.dense(&ffn.up, change, (Rows::Wide, inner, 0))?;
        if let Some(gate) = &ffn.gate {
            self.dense(gate, change, (Rows::Heads, inner, 0))?;
        }
        let gate_bias = ffn.gate.as_ref().and_then(|gate| gate.bias.as_deref());
        let values = RowsParams {
            width: (ffn.up.rows / 4) as u32,
            x_step: (inner / 4) as u32,
            y_step: (inner / 4) as u32,
            weight: self.weights.values(gate_bias, 4),
            bias: self.weights.values(ffn.up.bias.as_deref(), 4),
            center: 0,
            eps: 0.0,
            // Shaders need not know infinity.
            limit: ffn.clamp.min(1e30),
        };
        let kernel = Kernel::Activate {
            gated: ffn.gate.is_some(),
            tanh: ffn.activation == Activation::GeluTanh,
        };
        self.rows(kernel, Rows::Heads, Rows::Wide, values);
        self.dense(&ffn.down, (Rows::Wide, inner), (change.0, change.1, 0))?;
        self.add(&ffn.down);
        Ok(())
    }

    /// Values of a row of [`Rows::Wide`] and [`Rows::Heads`] that the block needs.
    fn widths(shape: &Shape, block: &Block) -> (usize, usize) {
        let inner = block.ffn.up.rows.next_multiple_of(COLUMNS);
        let split = shape.queries() + 2 * shape.kv();
        let attended = shape.queries().next_multiple_of(COLUMNS);
        let gate = if block.ffn.gate.is_some() { inner } else { 0 };
        (inner.max(split).max(attended), split.max(gate))
    }
}

/// Video memory that `patches` patches take, 0 if there are no kernels for the encoder.
pub(super) fn bytes(gguf: &GgufFile, blocks: &[Block], heads: Heads, patches: usize) -> u64 {
    /// For the device itself.
    const DEVICE: usize = 80 << 20;
    let Some(block) = blocks.first() else {
        return 0;
    };
    let shape = &Shape {
        patches,
        hidden: block.ln1.weight.len(),
        heads,
        groups: 0,
        pairs: 0,
    };
    let mut planner = Planner {
        gguf,
        shape,
        weights: Weights::default(),
        steps: Vec::new(),
    };
    if planner.block(block, 0, patches).is_err() {
        return 0;
    }
    let (wide, by_head) = Planner::widths(shape, block);
    let row = 4 * (shape.hidden + shape.change() + wide + by_head);
    (DEVICE + planner.weights.bytes + patches * row) as u64
}

pub(super) struct GpuEncoder {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    bindings: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    /// Also lets one image at a time in.
    pipelines: Mutex<HashMap<Kernel, wgpu::ComputePipeline>>,
}

impl GpuEncoder {
    /// On a device of its own: its errors are not those of the language model.
    pub(super) fn open() -> Result<Self, EngineError> {
        let (_, device, queue) = crate::gpu::create_gpu_device().map_err(inference)?;
        if device.limits().max_compute_workgroup_storage_size < 16384 {
            return Err(inference("the GPU has too little workgroup memory"));
        }
        let entry = |binding: u32, ty, has_dynamic_offset| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let bindings = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-vision"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform, true),
                entry(1, storage(true), false),
                entry(2, storage(false), false),
                entry(3, storage(false), false),
                entry(4, storage(true), false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-vision"),
            bind_group_layouts: &[&bindings],
            push_constant_ranges: &[],
        });
        Ok(Self {
            device,
            queue,
            bindings,
            layout,
            pipelines: Mutex::default(),
        })
    }

    fn pipeline(&self, kernel: Kernel) -> wgpu::ComputePipeline {
        let (source, entry_point) = kernel.source();
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry_point),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&self.layout),
                module: &module,
                entry_point,
                compilation_options: wgpu::PipelineCompilationOptions {
                    // Every kernel writes its workgroup memory before it reads it.
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
            })
    }

    /// Send the state `x` of the patches through all blocks. `patterns` has the attention
    /// pattern of every block, `reaches` what these mean, `None` for all patches.
    pub(super) fn run(
        &self,
        gguf: &GgufFile,
        blocks: &[Block],
        x: &mut [f32],
        heads: Heads,
        rotary: &Rotary,
        (patterns, reaches): (&[usize], &[Option<&Reach>]),
    ) -> Result<(), EngineError> {
        // Nobody else uses the device, so its errors need no turn.
        let scope = ErrorScope::alone(&self.device);
        let result = self.run_unscoped(gguf, blocks, x, heads, rotary, (patterns, reaches));
        // Only now does wgpu free the buffers that were dropped. The language model has filled
        // the video memory and gets slow if they stay.
        let _ = self.device.poll(wgpu::Maintain::Wait);
        scope
            .finish()
            .map_err(|error| inference(format!("the GPU driver refused: {error}")))?;
        let state = result?;
        if state.iter().any(|value| !value.is_finite()) {
            return Err(inference("the GPU returned values that are not numbers"));
        }
        x.copy_from_slice(&state);
        Ok(())
    }

    fn run_unscoped(
        &self,
        gguf: &GgufFile,
        blocks: &[Block],
        x: &[f32],
        heads: Heads,
        rotary: &Rotary,
        (patterns, reaches): (&[usize], &[Option<&Reach>]),
    ) -> Result<Vec<f32>, EngineError> {
        use wgpu::BufferUsages as Usage;
        let Some(first) = blocks.first() else {
            return Ok(x.to_vec());
        };
        let hidden = first.ln1.weight.len();
        let shape = &Shape {
            patches: x.len() / hidden,
            hidden,
            heads,
            groups: rotary.groups,
            pairs: rotary.pairs,
        };
        let patches = shape.patches;
        if hidden % 4 != 0 || heads.dim % 4 != 0 || heads.dim > 128 {
            return Err(inference("vision: this encoder has no GPU kernels"));
        }

        let mut tables: Vec<u32> = Vec::new();
        tables.extend(rotary.cos.iter().chain(&rotary.sin).map(|v| v.to_bits()));
        let mut seen = Vec::new();
        for reach in reaches {
            match reach {
                None => {
                    tables.extend(0..patches as u32);
                    tables.extend((0..patches).flat_map(|_| [0, patches as u32]));
                    seen.push(patches);
                }
                Some(reach) => {
                    tables.extend(reach.order.iter().map(|&patch| patch as u32));
                    let ranges = reach.ranges.iter();
                    tables.extend(ranges.flat_map(|r| [r.start as u32, r.end as u32]));
                    seen.push(reach.ranges.iter().map(|r| r.len()).max().unwrap_or(0));
                }
            }
        }

        let mut plans = Vec::with_capacity(blocks.len());
        let (mut wide, mut by_head) = (0, 0);
        for (block, &pattern) in blocks.iter().zip(patterns) {
            let mut planner = Planner {
                gguf,
                shape,
                weights: Weights::default(),
                steps: Vec::new(),
            };
            planner.block(block, pattern, seen[pattern])?;
            let widths = Planner::widths(shape, block);
            (wide, by_head) = (wide.max(widths.0), by_head.max(widths.1));
            plans.push((planner.weights, planner.steps));
        }

        let limits = self.device.limits();
        let largest = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let buffer = |label: &str, bytes: usize, usage: Usage| {
            if bytes as u64 > largest {
                return Err(inference(format!(
                    "vision: a buffer of {bytes} bytes exceeds the limit of the GPU"
                )));
            }
            Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes as u64,
                usage,
                mapped_at_creation: false,
            }))
        };
        let row = |width: usize| patches * width * 4;
        let state = buffer(
            "loki-vision-state",
            row(hidden),
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        )?;
        let change = buffer("loki-vision-change", row(shape.change()), Usage::STORAGE)?;
        let wide = buffer("loki-vision-wide", row(wide), Usage::STORAGE)?;
        let by_head = buffer("loki-vision-heads", row(by_head), Usage::STORAGE)?;
        let weight_bytes = plans.iter().map(|(weights, _)| weights.bytes).max();
        let weights = buffer(
            "loki-vision-weights",
            weight_bytes.unwrap_or(0),
            Usage::STORAGE | Usage::COPY_DST,
        )?;
        let table = buffer(
            "loki-vision-tables",
            tables.len() * 4,
            Usage::STORAGE | Usage::COPY_DST,
        )?;
        let all_params: Vec<u8> = plans
            .iter()
            .flat_map(|(_, steps)| steps)
            .flat_map(|step| step.params)
            .collect();
        let uniform = buffer(
            "loki-vision-params",
            all_params.len(),
            Usage::UNIFORM | Usage::COPY_DST,
        )?;
        let readback = buffer(
            "loki-vision-result",
            row(hidden),
            Usage::MAP_READ | Usage::COPY_DST,
        )?;
        self.queue.write_buffer(&state, 0, bytemuck::cast_slice(x));
        self.queue
            .write_buffer(&table, 0, bytemuck::cast_slice(&tables));
        self.queue.write_buffer(&uniform, 0, &all_params);

        let rows = |rows: Rows| match rows {
            Rows::State => &state,
            Rows::Change => &change,
            Rows::Wide => &wide,
            Rows::Heads => &by_head,
        };
        let mut groups: HashMap<(Rows, Rows), wgpu::BindGroup> = HashMap::new();
        let mut pipelines = self
            .pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for step in plans.iter().flat_map(|(_, steps)| steps) {
            pipelines
                .entry(step.kernel)
                .or_insert_with(|| self.pipeline(step.kernel));
            groups.entry((step.from, step.to)).or_insert_with(|| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("loki-vision"),
                    layout: &self.bindings,
                    entries: &[
                        entry(0, &uniform, Some(64)),
                        entry(1, &weights, None),
                        entry(2, rows(step.from), None),
                        entry(3, rows(step.to), None),
                        entry(4, &table, None),
                    ],
                })
            });
        }

        let mut queue = Submissions::new(self);
        let mut at = 0u32;
        for (block, steps) in &plans {
            if let Some(size) = NonZeroU64::new(block.bytes as u64) {
                let mut view = self
                    .queue
                    .write_buffer_with(&weights, 0, size)
                    .ok_or_else(|| inference("vision: no memory for sending the weights"))?;
                block.write(gguf, &mut view)?;
            }
            for step in steps {
                let encoder = queue.encoder();
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipelines[&step.kernel]);
                pass.set_bind_group(0, &groups[&(step.from, step.to)], &[at]);
                pass.dispatch_workgroups(step.grid.0, step.grid.1, step.grid.2);
                drop(pass);
                at += PARAMS as u32;
                queue.did(step.work);
            }
            // The weights of the next block replace these.
            queue.submit();
        }
        let encoder = queue.encoder();
        encoder.copy_buffer_to_buffer(&state, 0, &readback, 0, row(hidden) as u64);
        queue.submit();
        drop(pipelines);
        let bytes = crate::gpu_headless::read_mapped_buffer(&self.device, &readback, row(hidden))
            .map_err(inference)?;
        let values = bytes.chunks_exact(4);
        Ok(values
            .map(|v| f32::from_ne_bytes([v[0], v[1], v[2], v[3]]))
            .collect())
    }
}

/// Gives the GPU its work in parts, with one of them waiting at most.
struct Submissions<'a> {
    gpu: &'a GpuEncoder,
    encoder: Option<wgpu::CommandEncoder>,
    work: f64,
    last: Option<wgpu::SubmissionIndex>,
}

impl<'a> Submissions<'a> {
    fn new(gpu: &'a GpuEncoder) -> Self {
        Self {
            gpu,
            encoder: None,
            work: 0.0,
            last: None,
        }
    }

    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.encoder.get_or_insert_with(|| {
            self.gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-vision"),
                })
        })
    }

    fn did(&mut self, work: f64) {
        self.work += work;
        if self.work >= SUBMIT {
            self.submit();
        }
    }

    fn submit(&mut self) {
        let Some(encoder) = self.encoder.take() else {
            return;
        };
        self.work = 0.0;
        let submission = self.gpu.queue.submit(Some(encoder.finish()));
        if let Some(earlier) = self.last.replace(submission) {
            let wait = wgpu::Maintain::WaitForSubmissionIndex(earlier);
            let _ = self.gpu.device.poll(wait);
        }
    }
}
