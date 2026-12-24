//! Attention of MiniMax-M3 on the GPU.
//!
//! Every query head group shares one key/value head, and a query sees at most
//! [`MinimaxM3Config::indexer_top_k`] blocks of positions. One kernel therefore
//! does scores, softmax and values at once in workgroup memory, whatever the length
//! of the context.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use loki_gguf::GgufFile;

use super::{
    attend_params, gpu_err, Bindings, DenseGpu, Dispatch, Planner, Regions, PARAMS_STRIDE,
};
use crate::gpu_context::{Placement, Resize};
use crate::keeps::Rows;
use crate::minimaxm3::config::MinimaxM3Config;
use crate::minimaxm3::ops::rope_inv_freq;
use crate::EngineError;

/// Room for the scores of blocks. Queries that need more take turns.
pub(super) const SCORE_FLOATS: usize = 4 << 20;
/// Most dispatches of [`DenseGpu::plan_attention`].
pub(super) const MAX_DISPATCHES: usize = 128;
/// Positions that the kernels handle at once, and query heads.
const SPAN: usize = 64;
const MAX_GROUP: usize = 16;
/// Largest head, in floats.
const MAX_HEAD: usize = 128;

const SHADER: &str = include_str!("../../shaders/minimaxm3_attn.wgsl");

/// Parameters of the kernels; see the shader. Offsets count vec4s.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    start: u32,
    tokens: u32,
    x: u32,
    y: u32,
    len: u32,
    heads: u32,
    norm: u32,
    eps: f32,
    rotation: u32,
    half: u32,
    lists: u32,
    scores: u32,
    first: u32,
    queries: u32,
    blocks: u32,
    scale: f32,
}

/// Indices of the pipelines in [`DenseGpu::pipelines`].
pub(super) struct AttentionKernels {
    layout: wgpu::BindGroupLayout,
    norm_rope: usize,
    /// Of the keys, the values and the keys of the indexer.
    store: [usize; 3],
    block_scores: usize,
    block_select: usize,
    attend: usize,
}

fn vec4s(floats: usize) -> u32 {
    (floats / 4) as u32
}

/// Weights of the norms of the attention inputs: for every layer those of the
/// queries, the keys, and the queries and keys of the indexer.
pub(super) fn norm_weights(
    gguf: &GgufFile,
    cfg: &MinimaxM3Config,
) -> Result<Vec<f32>, EngineError> {
    let mut weights = Vec::new();
    for layer in 0..cfg.n_layer {
        for (name, len) in [
            ("attn_q_norm", cfg.head_dim),
            ("attn_k_norm", cfg.head_dim),
            ("indexer.q_norm", cfg.indexer_head_dim),
            ("indexer.k_norm", cfg.indexer_head_dim),
        ] {
            let values = gguf.tensor_f32(&format!("blk.{layer}.{name}.weight"))?;
            if values.len() != len {
                return Err(gpu_err(format!("unexpected length of {name}")));
            }
            weights.extend(values);
        }
    }
    Ok(weights)
}

/// Whether the kernels handle the shapes of the model.
fn supported(cfg: &MinimaxM3Config) -> bool {
    let head = |dim: usize| dim % 4 == 0 && (4..=MAX_HEAD).contains(&dim);
    let group = cfg.n_head / cfg.n_head_kv.max(1);
    let block = cfg.indexer_block_size;
    head(cfg.head_dim)
        && head(cfg.indexer_head_dim)
        && cfg.value_dim == cfg.head_dim
        && cfg.rope_dim % 8 == 0
        && cfg.rope_dim <= cfg.head_dim.min(cfg.indexer_head_dim)
        && cfg.indexer_heads == cfg.n_head_kv
        && group * cfg.n_head_kv == cfg.n_head
        && (1..=MAX_GROUP).contains(&group)
        && block > 0
        && (block < SPAN || block % SPAN == 0)
        && cfg.indexer_top_k > cfg.indexer_local_blocks
}

impl AttentionKernels {
    /// Adds the pipelines, unless the shapes do not fit the kernels.
    pub(super) fn new(
        device: &wgpu::Device,
        cfg: &MinimaxM3Config,
        pipelines: &mut Vec<wgpu::ComputePipeline>,
    ) -> Option<Self> {
        if !supported(cfg) {
            return None;
        }
        let (hd4, id4) = (cfg.head_dim / 4, cfg.indexer_head_dim / 4);
        let group = cfg.n_head / cfg.n_head_kv;
        let quads = group.div_ceil(4);
        let constants = [
            ("HD4", hd4),
            ("ID4", id4),
            ("GROUP", group),
            ("KV", cfg.n_head_kv),
            ("BLOCK", cfg.indexer_block_size),
            ("SPAN", cfg.indexer_block_size.min(SPAN)),
            ("TOP", cfg.indexer_top_k),
            ("LOCAL", cfg.indexer_local_blocks),
            ("QUERY_VEC4S", (quads * 4 * hd4).max(16 * id4)),
            ("VALUE_PARTS", (64 / hd4).min(quads)),
        ];
        let mut source: String = constants
            .iter()
            .map(|(name, value)| format!("const {name}: u32 = {value}u;\n"))
            .collect();
        source.push_str(SHADER);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-minimaxm3-attention"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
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
            label: Some("loki-minimaxm3-attention"),
            entries: &[0, 1, 2, 3, 4, 5].map(entry),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-minimaxm3-attention"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let mut pipeline = |entry: &str| {
            pipelines.push(
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: entry,
                    compilation_options: Default::default(),
                }),
            );
            pipelines.len() - 1
        };
        Some(Self {
            norm_rope: pipeline("norm_rope"),
            store: ["store_k", "store_v", "store_i"].map(&mut pipeline),
            block_scores: pipeline("block_scores"),
            block_select: pipeline("block_select"),
            attend: pipeline("attend"),
            layout,
        })
    }
}

impl Planner<'_> {
    /// Norms and rotations of the projections of `layer`.
    pub(super) fn rotate(
        &mut self,
        out: &mut Vec<Dispatch>,
        kernels: &AttentionKernels,
        layer: usize,
    ) {
        let (cfg, at) = (&self.gpu.cfg, self.regions);
        let (dim, idx) = (cfg.head_dim, cfg.indexer_head_dim);
        let [q, k, _, idx_q, idx_k] = at.projections;
        // After the norms of the layers, see `norm_weights`.
        let mut norm = (2 * cfg.n_layer + 1) * cfg.n_embd + layer * 2 * (dim + idx);
        for (x, len, heads) in [
            (q, dim, cfg.n_head),
            (k, dim, cfg.n_head_kv),
            (idx_q, idx, cfg.indexer_heads),
            (idx_k, idx, 1),
        ] {
            let params = Params {
                x: vec4s(x),
                len: vec4s(len),
                heads: heads as u32,
                norm: vec4s(norm),
                eps: cfg.rms_eps,
                rotation: vec4s(at.rotation),
                half: vec4s(cfg.rope_dim / 2),
                ..Params::default()
            };
            norm += len;
            out.push(Dispatch {
                pipeline: kernels.norm_rope,
                bindings: Bindings::Cache,
                params: self.params(bytemuck::cast_slice(&[params])),
                groups: (heads as u32, self.tokens as u32, 1),
            });
        }
    }
}

impl DenseGpu {
    /// Whether the attention runs on the GPU.
    pub(crate) fn attends(&self) -> bool {
        self.attention.is_some()
    }

    /// Dispatches that append the rotated projections of `tokens` tokens from
    /// `start` to a cache and run the attention.
    pub(super) fn plan_attention(
        &self,
        kernels: &AttentionKernels,
        at: &Regions,
        start: usize,
        tokens: usize,
    ) -> Vec<Dispatch> {
        let cfg = &self.cfg;
        let mut table = Vec::with_capacity(tokens * cfg.rope_dim);
        let inv_freq = rope_inv_freq(cfg.rope_theta, cfg.rope_dim);
        for position in start..start + tokens {
            let angles = inv_freq.iter().map(|&freq| position as f32 * freq);
            table.extend(angles.clone().map(f32::sin));
            table.extend(angles.map(f32::cos));
        }
        let to = at.rotation as u64 * 4;
        self.queue
            .write_buffer(&self.scratch, to, bytemuck::cast_slice(&table));

        let first_params = attend_params(cfg);
        let mut bytes: Vec<u8> = Vec::new();
        let mut out = Vec::new();
        let mut push = |pipeline: usize, params: Params, groups: (u32, u32, u32)| {
            let offset = bytes.len();
            bytes.extend_from_slice(bytemuck::bytes_of(&params));
            bytes.resize(offset + PARAMS_STRIDE, 0);
            out.push(Dispatch {
                pipeline,
                bindings: Bindings::Cache,
                params: (first_params + offset) as u32,
                groups,
            });
        };
        let common = Params {
            start: start as u32,
            tokens: tokens as u32,
            lists: vec4s(at.lists),
            scores: vec4s(at.block_scores),
            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            ..Params::default()
        };
        let [q, k, v, idx_q, idx_k] = at.projections.map(vec4s);
        for (pipeline, x) in kernels.store.into_iter().zip([k, v, idx_k]) {
            push(pipeline, Params { x, ..common }, (tokens as u32, 1, 1));
        }
        let blocks = (start + tokens - 1) / cfg.indexer_block_size + 1;
        if blocks > cfg.indexer_top_k {
            let queries = tokens * cfg.n_head_kv;
            let batch = (SCORE_FLOATS / blocks / 16 * 16).max(16);
            for first in (0..queries).step_by(batch) {
                let count = batch.min(queries - first) as u32;
                let params = Params {
                    x: idx_q,
                    first: first as u32,
                    queries: count,
                    blocks: blocks as u32,
                    ..common
                };
                let groups = (count.div_ceil(16), blocks as u32, 1);
                push(kernels.block_scores, params, groups);
                push(kernels.block_select, params, (count, 1, 1));
            }
        }
        let params = Params {
            x: q,
            y: vec4s(at.attention),
            ..common
        };
        let groups = (tokens as u32, cfg.n_head_kv as u32, 1);
        push(kernels.attend, params, groups);
        debug_assert!(out.len() <= MAX_DISPATCHES);
        self.queue
            .write_buffer(&self.params, first_params as u64, &bytes);
        out
    }

    /// Where a cache of `bytes` goes that replaces one with `old` bytes of VRAM.
    fn placement(&self, bytes: u64, old: u64) -> Placement {
        let used = self.used.load(Ordering::Relaxed).saturating_sub(old);
        if used.saturating_add(bytes) <= self.budget {
            Placement::Vram
        } else {
            Placement::Host
        }
    }
}

/// Keys, values and indexer keys of a sequence, for every layer.
#[derive(Debug)]
pub(crate) struct GpuCache {
    layers: Vec<[wgpu::Buffer; 3]>,
    bindings: Vec<wgpu::BindGroup>,
    /// VRAM in use, which counts towards the budget.
    vram: u64,
    used: Arc<AtomicU64>,
}

/// Bytes per position of the three buffers of a layer.
fn row_bytes(cfg: &MinimaxM3Config) -> [u64; 3] {
    let half = (cfg.n_head_kv * cfg.head_dim * 2) as u64;
    [half, half, cfg.indexer_head_dim as u64 * 4]
}

const LABELS: [&str; 3] = [
    "loki-minimaxm3-keys",
    "loki-minimaxm3-values",
    "loki-minimaxm3-indexer-keys",
];

impl GpuCache {
    /// A cache for `capacity` positions.
    pub(crate) fn new(gpu: &DenseGpu, capacity: usize) -> Result<Self, EngineError> {
        let rows = row_bytes(&gpu.cfg);
        let bytes = rows.iter().sum::<u64>() * (capacity * gpu.cfg.n_layer) as u64;
        let resize = Resize::begin(&gpu.device, &gpu.queue);
        let make = |placement: Placement| -> Result<Vec<[wgpu::Buffer; 3]>, EngineError> {
            let buffer = |part: usize| {
                resize.allocate(LABELS[part], rows[part] * capacity as u64, placement)
            };
            (0..gpu.cfg.n_layer)
                .map(|_| Ok([buffer(0)?, buffer(1)?, buffer(2)?]))
                .collect()
        };
        let mut placement = gpu.placement(bytes, 0);
        let layers = match make(placement) {
            Err(_) if placement == Placement::Vram => {
                placement = Placement::Host;
                make(placement)?
            }
            made => made?,
        };
        let mut cache = Self {
            layers,
            bindings: Vec::new(),
            vram: 0,
            used: Arc::clone(&gpu.used),
        };
        cache.count(if placement == Placement::Vram {
            bytes
        } else {
            0
        });
        cache.bind(gpu);
        Ok(cache)
    }

    fn count(&mut self, vram: u64) {
        self.used.fetch_add(vram, Ordering::Relaxed);
        self.used.fetch_sub(self.vram, Ordering::Relaxed);
        self.vram = vram;
    }

    pub(super) fn bindings(&self, layer: usize) -> &wgpu::BindGroup {
        &self.bindings[layer]
    }

    /// What belongs to positions, for copies of the conversation.
    pub(crate) fn rows(&self, cfg: &MinimaxM3Config) -> Vec<Rows<'_>> {
        self.layers
            .iter()
            .flat_map(|layer| {
                let rows = layer.iter().zip(row_bytes(cfg));
                rows.map(|(buffer, bytes)| Rows::new(buffer, bytes))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Make room for `capacity` positions and keep the first `pos`.
    pub(crate) fn resize(
        &mut self,
        gpu: &DenseGpu,
        capacity: usize,
        pos: usize,
    ) -> Result<(), EngineError> {
        // A pass must not use the buffers meanwhile.
        let _plan = gpu.plan.lock().unwrap_or_else(|p| p.into_inner());
        let rows = row_bytes(&gpu.cfg);
        let bytes = rows.iter().sum::<u64>() * (capacity * gpu.cfg.n_layer) as u64;
        let placement = gpu.placement(bytes, self.vram);
        let resize = Resize::begin(&gpu.device, &gpu.queue);
        let mut result = Ok(());
        for layer in &mut self.layers {
            for ((buffer, label), row) in layer.iter_mut().zip(LABELS).zip(rows) {
                let (size, keep) = (row * capacity as u64, row * pos as u64);
                result = result.and_then(|()| resize.replace(buffer, label, size, keep, placement));
            }
            resize.release_replaced();
        }
        self.count(if placement == Placement::Vram {
            bytes
        } else {
            0
        });
        self.bind(gpu);
        result
    }

    fn bind(&mut self, gpu: &DenseGpu) {
        let Some(kernels) = &gpu.attention else {
            return;
        };
        let bind = |[k, v, idx]: &[wgpu::Buffer; 3]| {
            let params = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &gpu.params,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
            });
            let buffers = [k, v, idx, &gpu.scratch, &gpu.norms];
            let resources = buffers.map(|buffer| buffer.as_entire_binding());
            let entries: Vec<_> = std::iter::once(params)
                .chain(resources)
                .enumerate()
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource,
                })
                .collect();
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("loki-minimaxm3-cache"),
                layout: &kernels.layout,
                entries: &entries,
            })
        };
        self.bindings = self.layers.iter().map(bind).collect();
    }
}

impl Drop for GpuCache {
    fn drop(&mut self) {
        self.count(0);
    }
}
